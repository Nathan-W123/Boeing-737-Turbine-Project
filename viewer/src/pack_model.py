"""Turn the CAD model into the two small files that the live page loads: engine.bin and engine.json.

Reads ../../cad/engine_737_class.step, meshes each shape, simplifies it and packs it.
Needs: pip install cadquery-ocp numpy fast-simplification
"""
import collections, json, pathlib, sys
import numpy as np, fast_simplification as fs
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.Quantity import Quantity_Color
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence, TDF_Tool
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool

here = pathlib.Path(__file__).resolve().parent
STEP = here.parents[1] / 'cad' / 'engine_737_class.step'
OUT = here.parent

# Which shaft each part turns with. Everything else stands still.
CORE = {'Turbine disk', 'Cooled turbine blade', 'Front cooling plate', 'Rear blade retainer', 'Front shaft', 'Rear stub shaft',
        'Flange bolt with nut', 'Compressor spool', 'Compressor blades'}
FAN = {'Low-pressure shaft', 'Spinner', 'Fan disk', 'Booster drum', 'Low-pressure turbine rotor', 'Fan blade', 'Booster blades',
       'Low-pressure turbine blades'}
KEEP_FULL = {'Fan case', 'Core exhaust nozzle', 'Exhaust cone', 'Low-pressure turbine case', 'Combustor case',
             'Splitter and booster case', 'Spinner', 'Compressor case', 'Fan disk'}


# ---- read the shapes, their colours and where each copy sits
def read(path):
    doc = TDocStd_Document(TCollection_ExtendedString('x'))
    reader = STEPCAFControl_Reader(); reader.SetNameMode(True); reader.SetColorMode(True)
    reader.ReadFile(str(path)); reader.Transfer(doc)
    st, ct = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()), XCAFDoc_DocumentTool.ColorTool_s(doc.Main())

    def name(l):
        a = TDataStd_Name()
        return a.Get().ToExtString() if l.FindAttribute(TDataStd_Name.GetID_s(), a) else ''

    def entry(l):
        s = TCollection_AsciiString(); TDF_Tool.Entry_s(l, s)
        return s.ToCString()

    def matrix(loc):
        t = loc.Transformation()
        return np.array([[t.Value(i, j) for j in range(1, 5)] for i in range(1, 4)] + [[0, 0, 0, 1.]])

    def colour(l):
        c = Quantity_Color(); get = getattr(ct, 'GetColor_s', None) or ct.GetColor
        for kind in (XCAFDoc_ColorType.XCAFDoc_ColorSurf, XCAFDoc_ColorType.XCAFDoc_ColorGen):
            if get(l, kind, c):
                return c.Red(), c.Green(), c.Blue()
        return .5, .5, .5

    shapes, places = {}, collections.defaultdict(list)

    def walk(l, m):
        if st.IsAssembly_s(l):
            q = TDF_LabelSequence(); st.GetComponents_s(l, q)
            for i in range(1, q.Length() + 1):
                ref = TDF_Label(); st.GetReferredShape_s(q.Value(i), ref)
                walk(ref, m @ matrix(st.GetLocation_s(q.Value(i))))
        else:
            shapes.setdefault(entry(l), l); places[entry(l)].append(m)

    q = TDF_LabelSequence(); st.GetFreeShapes(q)
    for i in range(1, q.Length() + 1):
        walk(q.Value(i), np.eye(4))
    return [(name(l), colour(l), st.GetShape_s(l), places[e]) for e, l in shapes.items()], doc


def mesh(shape, gap, angle):
    BRepTools.Clean_s(shape); BRepMesh_IncrementalMesh(shape, gap, False, angle, False)
    points, faces, n, ex = [], [], 0, TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        face, loc = TopoDS.Face_s(ex.Current()), TopLoc_Location()
        t = BRep_Tool.Triangulation_s(face, loc)
        if t is not None:
            tr = loc.Transformation()
            p = np.array([[c.X(), c.Y(), c.Z()] for c in (t.Node(i).Transformed(tr) for i in range(1, t.NbNodes() + 1))])
            f = np.array([t.Triangle(i).Get() for i in range(1, t.NbTriangles() + 1)]) - 1
            points.append(p); faces.append((f[:, ::-1] if face.Orientation() == TopAbs_REVERSED else f) + n); n += len(p)
        ex.Next()
    return merge(np.vstack(points), np.vstack(faces))


def merge(v, f, tol=2e-3):
    _, first, back = np.unique(np.round(v / tol).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    f = back.ravel()[f]
    return v[first], f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]


# ---- make each shape light enough for a phone
def budget(name, n, copies):
    if name == 'Cooled turbine blade': return 1100
    if 'blades' in name or 'vanes' in name and copies > 1: return min(n, 1500 if 'Fan' in name else 1150)
    if name == 'Nozzle vane segment': return 900
    if name == 'Fan blade': return 1400
    if copies > 8: return min(n, 300 if 'olt' in name else 500)
    if name == 'Turbine disk': return 9000
    if name in KEEP_FULL: return n
    return min(n, max(700, int(n * .33)))


def simplify(v, f, goal):
    for _ in range(3):
        if len(f) > goal * 1.03:
            v, f = fs.simplify(np.asarray(v, np.float32), np.asarray(f, np.int32), target_count=int(goal), agg=6)
    return np.asarray(v, float), np.asarray(f)


def normals(v, f, angle=38):
    """Smooth across gentle bends and keep edges sharper than `angle` degrees crisp."""
    p = v[f]; fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); area = np.linalg.norm(fn, axis=1); ok = area > 1e-9
    f, fn, area = f[ok], fn[ok], area[ok]; unit = fn / area[:, None]; limit = np.cos(np.radians(angle))
    around = [[] for _ in range(len(v))]
    for t, corners in enumerate(f):
        for c in corners: around[c].append(t)
    pts, nor, idx, seen = [], [], np.zeros_like(f), {}
    for t in range(len(f)):
        for j in range(3):
            i = f[t, j]; near = np.array(around[i]); m = fn[near[unit[near] @ unit[t] >= limit]].sum(0); m /= np.linalg.norm(m) + 1e-30
            k = (i, *np.round(m * 40).astype(int))
            if k not in seen: seen[k] = len(pts); pts.append(v[i]); nor.append(m)
            idx[t, j] = seen[k]
    return np.array(pts), np.array(nor), idx


# ---- pack: 16-bit positions, 8-bit normals, and one 3x4 matrix for each copy
def main():
    shapes, _doc = read(STEP); buf, out, drawn = bytearray(), [], 0

    def put(a):
        while len(buf) % 4: buf.append(0)
        start = len(buf); buf.extend(a.tobytes())
        return start

    for name, colour, shape, places in shapes:
        v, f = mesh(shape, .35, .35); goal = budget(name, len(f), len(places)); v, f = simplify(v, f, goal)
        if len(f) > goal * 1.25:   # some shapes will not simplify far, so start those from a coarser mesh
            v2, f2 = simplify(*mesh(shape, 1.2, .75), goal)
            if len(f2) < len(f): v, f = v2, f2
        v, n, f = normals(v, f); low = v.min(0); scale = (v.max(0) - low).max() / 65535 or 1
        pos, nor = np.zeros((len(v), 4), np.uint16), np.zeros((len(v), 4), np.int8)
        pos[:, :3] = np.round((v - low) / scale); nor[:, :3] = np.round(n * 127); big = len(v) > 65535
        at = np.array([np.round(m[:3].ravel(), 5) for m in places], np.float32)
        out.append(dict(name=name, group='hp' if name in CORE else 'lp' if name in FAN else 'still', color=[round(c, 4) for c in colour],
                        lo=[round(float(x), 4) for x in low], scale=float(scale), nv=len(v), ni=f.size, big=big, pos=put(pos), nor=put(nor),
                        idx=put(f.astype(np.uint32 if big else np.uint16).ravel()), at=put(at.ravel()), count=len(places)))
        drawn += len(f) * len(places); print(f'{name:30} {len(f):6} triangles x {len(places)}', flush=True)
    (OUT / 'engine.json').write_text(json.dumps(out, separators=(',', ':'))); (OUT / 'engine.bin').write_bytes(buf)
    print(f'{drawn:,} triangles drawn, {len(buf) / 1e6:.1f} MB')


if __name__ == '__main__':
    sys.exit(main())
