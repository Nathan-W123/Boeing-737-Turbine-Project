"""fe5.py STEP --ep EP --part PART : solve one blade (spin and gas as unit loads), save the solution, and read peaks place by place.
--bc slide : the fir-tree flanks press on a rigid disk and may slide (springs square to the flank only); --bc fixed : flanks held outright"""
import os
for k in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys,json,math,time,argparse,numpy as np,gmsh
from skfem import *; from skfem.helpers import sym_grad,trace,ddot,dot
import pyamg; from scipy.sparse.linalg import cg
sys.path.insert(0,'/home/claude/cad-9c50'); from skin import Blade
E_,nu,rho=95e3,.28,8700e-12; mu,la=E_/2/(1+nu),E_*nu/(1+nu)/(1-2*nu)
TREE=[((.5,.15),(.625,.215)),((.41,.47),(.525,.53)),((.3,.77),(.41,.825))]
ROOT=None
def rootshape(f):
    global ROOT; from root2e import outline; d=json.load(open(f)); P,R=[tuple(p) for p in d['P']],d['R']; seg=outline(P,R); fl=[(q[1],q[2]) for q in seg if q[0]=='l' and q[2][0]>q[1][0]+.2 and q[2][1]<q[1][1]-.05]; arc=[]
    for q in seg:
        if q[0]!='a': continue
        i=q[4]; A,B,C=map(np.array,(P[i-1],P[i],P[i+1]))
        if (B-A)[0]*(C-B)[1]-(B-A)[1]*(C-B)[0]>0: O=np.array(q[3]); arc.append((O,math.dist(q[1],q[3]),np.array(q[1])-O,np.array(q[2])-O,i))
    ROOT=(fl,arc); return ROOT
def onarc(G,arc):
    out=[]; x,z=np.abs(G[0]),G[2]
    for O,r,d1,d2,i in arc:
        tot=math.acos(np.clip(d1@d2/r/r,-1,1)); gx,gz=x-O[0],z-O[1]; h=np.hypot(gx,gz); c1=np.arccos(np.clip((gx*d1[0]+gz*d1[1])/h/r,-1,1))/tot; c2=np.arccos(np.clip((gx*d2[0]+gz*d2[1])/h/r,-1,1))/tot; out.append((i,(abs(h-r)<.07)&(c1+c2<1.03)&(c1>.12)&(c2>.12)))
    return out
def flanks(J):
    if ROOT: return ROOT[0]
    R=J['root']; n0,rr,hh=R['neck_width'],R['r_neck'],R['height']; return [((p*n0,rr-hh*b),(c*n0,rr-hh*d)) for (p,b),(c,d) in TREE]
def mesh(a,J):
    rh=J['r_hub']; gmsh.initialize(); gmsh.option.setNumber('General.Terminal',0); gmsh.option.setNumber('General.NumThreads',1); gmsh.model.occ.importShapes(a.step); gmsh.model.occ.synchronize()
    holes,slot,foot,neck,slot2=[],[],[],[],[]
    for _,t in gmsh.model.getEntities(2):
        x0,y0,z0,x1,y1,z1=gmsh.model.getBoundingBox(2,t); dg=max(x1-x0,y1-y0,z1-z0); A=gmsh.model.occ.getMass(2,t); ty=gmsh.model.getType(2,t)
        if z1<rh-13 and ty=='Cylinder' and ROOT: neck.append(t)
        elif z0>rh+.5 and dg<22 and A<85 and ty not in('Cylinder','Plane'): (slot if z0<rh+a.outer*(J['r_tip']-rh) else slot2).append(t)
        elif z0>rh-1.6 and z1<rh+a.foot and ty!='Plane': foot.append(t)
        elif z0>rh+.5 and dg<6 and A<14: holes.append(t)
    F=gmsh.model.mesh.field; o=[]; b=F.add('Box')
    for k,v in dict(VIn=a.h,VOut=a.hroot,XMin=-60,XMax=60,YMin=-60,YMax=60,ZMin=rh-14,ZMax=1e3,Thickness=4).items(): F.setNumber(b,k,v)
    o.append(b)
    for grp,hs,dm in((holes,a.hhole,2.4),(slot,a.hslot,2.2),(foot,a.hfoot,3.),(neck,a.hneck,2.6),(slot2,a.hslot*2.,2.2)):
        if grp and hs:
            d=F.add('Distance'); F.setNumbers(d,'SurfacesList',grp); F.setNumber(d,'Sampling',40); t=F.add('Threshold')
            for k,v in dict(InField=d,SizeMin=hs,SizeMax=a.h,DistMin=.15,DistMax=dm).items(): F.setNumber(t,k,v)
            o.append(t)
    m=F.add('Min'); F.setNumbers(m,'FieldsList',o); F.setAsBackgroundMesh(m)
    for k,v in {'Mesh.MeshSizeExtendFromBoundary':0,'Mesh.MeshSizeFromPoints':0,'Mesh.MeshSizeFromCurvature':8,'Mesh.MeshSizeMin':min(q for q in(a.hhole if holes else None,a.hslot if slot else None,a.hfoot,a.hneck,.45) if q),'Mesh.MeshSizeMax':a.hroot,'Mesh.Algorithm3D':1,'Mesh.Optimize':1}.items(): gmsh.option.setNumber(k,v)
    gmsh.model.mesh.generate(3); nt,xyz,_=gmsh.model.mesh.getNodes(); et,_,en=gmsh.model.mesh.getElements(3); T=np.array(en[list(et).index(4)]).reshape(-1,4); gmsh.finalize()
    mp=np.zeros(int(nt.max())+1,int); mp[nt.astype(int)]=np.arange(len(nt)); X=xyz.reshape(-1,3).T; T=mp[T.astype(int)].T; u_=np.unique(T); re=np.full(X.shape[1],-1); re[u_]=np.arange(len(u_))
    print('surfaces: holes',len(holes),'slots',len(slot),'foot',len(foot),'neck',len(neck),'tets',T.shape[1],file=sys.stderr,flush=True); return MeshTet(np.ascontiguousarray(X[:,u_]),np.ascontiguousarray(re[T]))
def on(FL,lo,hi):
    def f(x):
        o=np.zeros(x.shape[1:],bool)
        for (p,b),(c,d) in FL:
            t=(abs(x[0])-p)/(c-p); zz=b+(d-b)*t; o|=(t>lo)&(t<hi)&(abs(x[2]-zz)<(.02 if ROOT else .1))
        return o
    return f
def solve(a,J):
    t0=time.time(); m=mesh(a,J); w=a.rpm*2*math.pi/60; FL=flanks(J); EL=ElementVector(ElementTetP2()); b0=Basis(m,EL,intorder=2,elements=np.array([0])); NN=b0.N; nd,ed_=b0.nodal_dofs,b0.edge_dofs; em=m.p[:,m.edges].mean(1); X=np.zeros((3,NN)); c=np.zeros(NN,int)
    for k in range(3): X[:,nd[k]]=m.p; X[:,ed_[k]]=em; c[nd[k]]=k; c[ed_[k]]=k
    P4=m.p[:,m.t]; V=np.abs(np.linalg.det((P4[:,1:]-P4[:,:1]).transpose(2,0,1)))/6; zm=P4[2].mean(0); L=J['loads']; Ft,Fa=L['gas_force_tangential_N_per_mm'],L['gas_force_axial_N_per_mm']; z0,z1=J['r_hub'],J['r_tip']
    ed=np.linspace(z0+1.5,z1,24); vol,_=np.histogram(zm,ed,weights=V); Az=vol/np.diff(ed); zc=(ed[1:]+ed[:-1])/2; on_=lambda z:((z>z0)&(z<z1))/np.interp(z,zc,Az); K=None; fs=np.zeros(NN); fg=np.zeros(NN)
    kf=BilinearForm(lambda u,v,_:2*mu*ddot(sym_grad(u),sym_grad(v))+la*trace(sym_grad(u))*trace(sym_grad(v))); f1=LinearForm(lambda v,q:rho*w*w*(q.x[2]*v[2]+q.x[0]*v[0])); f2=LinearForm(lambda v,q:on_(q.x[2])*(Ft*v[0]+Fa*v[1]))
    for ch in np.array_split(np.arange(m.t.shape[1]),max(1,m.t.shape[1]//16000)):
        b=Basis(m,EL,intorder=2,elements=ch); k_=kf.assemble(b).tocsr(); K=k_ if K is None else K+k_; fs+=f1.assemble(b); fg+=f2.assemble(b); del b,k_
    x,y,z=X; N=np.zeros((NN,6))
    for k in range(3): N[c==k,k]=1
    N[c==0,3]=-y[c==0]; N[c==1,3]=x[c==1]; N[c==1,4]=-z[c==1]; N[c==2,4]=y[c==2]; N[c==0,5]=z[c==0]; N[c==2,5]=-x[c==2]; U={}; I=np.arange(NN)
    if a.bc=='fixed':
        F=m.facets_satisfying(on(FL,.12,.88),boundaries_only=True); D=FacetBasis(m,EL,facets=F).get_dofs(F); A,_,_,I=condense(K,fs,D=D)
    else:
        F=m.facets_satisfying(on(FL,.0,1.),boundaries_only=True); fb=FacetBasis(m,ElementVector(ElementTetP2()),facets=F,intorder=4); kn,kt=a.kn,a.kn*2e-4
        A=K; KN=[float(q) for q in a.springs.split(',')] if a.springs else [kn]*3; FA=[]
        for i in range(3):
            Fi=m.facets_satisfying(on([FL[i]],-.01,1.01),boundaries_only=True); fi=FacetBasis(m,ElementVector(ElementTetP2()),facets=Fi,intorder=4); k_=KN[i]; A=A+BilinearForm(lambda u,v,q:k_*dot(u,q.n)*dot(v,q.n)+40.*dot(u,v)).assemble(fi); FA.append(round(float(fi.dx.sum()),1))
        A=A.tocsr(); print('flank areas',FA,file=sys.stderr,flush=True)
    A=A.tocsr(); A.sum_duplicates(); K=None; import gc; gc.collect()
    ml=pyamg.smoothed_aggregation_solver(A,B=N[I],max_coarse=300); M=ml.aspreconditioner()
    for n,f in(('spin',fs),('gas',fg)):
        s,info=cg(A,f[I],M=M,rtol=1e-6,maxiter=1500); u=np.zeros(NN); u[I]=s; U[n]=u; assert info==0,(n,info)
    area=float(FacetBasis(m,ElementVector(ElementTetP2()),facets=F).dx.sum()); info=dict(step=a.step,bc=a.bc,tets=int(m.t.shape[1]),h=[a.h,a.hroot,a.hfoot,a.hhole,a.hslot],mass_g=round(float(V.sum()*rho*1e6),2),pull_kN=round(float(rho*w*w*(zm*V).sum()/1e3),2),flank_area_mm2=round(area,1),seconds=round(time.time()-t0))
    np.savez(a.save+'.npz',p=m.p,t=m.t,spin=U['spin'].astype(np.float32),gas=U['gas'].astype(np.float32),info=json.dumps(info)); return info
def vm(S): h=np.einsum('iikl->kl',S)/3; d=S-h*np.eye(3)[:,:,None,None]; return np.sqrt(1.5*np.einsum('ijkl,ijkl->kl',d,d))
def where(B,G):
    rh,sp=B.b['r_hub'],B.b['r_tip']-B.b['r_hub']; X=G.reshape(3,-1); v=(X[2]-rh)/sp; Uu=np.linspace(-.05,1.05,133); u=np.empty(X.shape[1]); h=np.empty(X.shape[1]); vb=np.round(np.clip(v,0,1),2)
    for q in np.unique(vb):
        k=np.where(vb==q)[0]; C=np.array([B.sec(q,t) for t in Uu]); D=np.hypot(X[0,k][:,None]-C[:,0],X[1,k][:,None]-C[:,1]); j=D.argmin(1); u[k]=Uu[j]; h[k]=(X[0,k]-C[j,0])*C[j,3]-(X[1,k]-C[j,1])*C[j,2]
    s=G.shape[1:]; return u.reshape(s),h.reshape(s),v.reshape(s)
def read(sol,part,J,foot,mouths=None):
    d=np.load(sol); m=MeshTet(d['p'],d['t']); B=Blade(part); rh=B.b['r_hub']; sp=B.b['r_tip']-rh; bf=m.boundary_facets(); fb=FacetBasis(m,ElementVector(ElementTetP2()),facets=bf,intorder=2); G=np.asarray(fb.global_coordinates()); S={}
    for n in('spin','gas'): e=np.asarray(sym_grad(fb.interpolate(d[n].astype(float)))); S[n]=2*mu*e+la*np.einsum('iikl->kl',e)*np.eye(3)[:,:,None,None]
    u,h,v=where(B,G); z=G[2]-rh; vq=np.clip(np.round(v,2),0,1); uq=np.clip(u,0.0004,1); tq=B.b['t_hub']+(B.b['t_tip']-B.b['t_hub'])*vq; q=np.sqrt(uq); hf=5*tq*(.2969*q-.126*q*q-.3516*q**4+.2843*q**6-.1036*q**8)+B.b['t_edge']/2*q*q
    nz=np.asarray(fb.normals); pt=B.b.get('plat_t',4.); rr=B.b['r_rim']; hh=B.b['root_h']; nw=B.b['neck_w']; inside=(np.abs(h)<hf-.3)&(z>-pt)&(z<sp-3.2); FL=flanks(J); near=np.zeros(z.shape,bool); neck=np.zeros(z.shape,bool)
    for (p,b),(c,dd) in FL:
        ln=math.hypot(c-p,dd-b); tx,tz=(c-p)/ln,(dd-b)/ln; s=(np.abs(G[0])-p)*tx+(G[2]-b)*tz; e=np.abs((np.abs(G[0])-p)*tz-(G[2]-b)*tx); near|=(s>-.15)&(s<ln+.15)&(e<.15); neck|=(np.hypot(np.abs(G[0])-p,G[2]-b)<1.0)&~((s>.27)&(e<.15))
    low=G[2]<rr+1.2; ARC=onarc(G,ROOT[1]) if ROOT else []; ins_root=(np.abs(G[0])<nw*.12+.12)&low&(G[2]>rr-hh+.4); lane=(~inside)&(~low)&(z<=-pt); shell=None
    if ROOT: neck=np.zeros(z.shape,bool)
    for _,q_ in ARC: neck|=q_&(np.abs(nz[1])<.4)
    P={'airfoil skin above the fillet':(z>foot)&(z<sp-3.4)&~inside,'foot fillet':(z>-.25)&(z<=foot)&~inside&(np.abs(h)<hf+foot+.6),'passage walls in the airfoil':inside&(z>2),'passage walls at the platform':inside&(z<=2),'platform':(z>-pt-.4)&(z<=.3)&~inside&(np.abs(h)>=hf+foot+.6),
       'shank':(G[2]>rr+1.2)&(z<=-pt),'root contact flanks':near&low,'root neck rounds':neck&low&~ins_root,**{f'root round {i}':q_&(np.abs(nz[1])<.4) for i,q_ in ARC},'root passage walls':ins_root,'rest of the root':low&~near&~neck&~ins_root}
    out=json.loads(str(d['info']))
    H=json.load(open(mouths)) if mouths else []; R3=G.reshape(3,-1); hs={}
    for q_ in H:
        e_,i_=np.array(q_['mouth']),np.array(q_['in_']); dv=(e_-i_)/np.linalg.norm(e_-i_); rv=R3-e_[:,None]; t=dv@rv; ra=np.linalg.norm(rv-dv[:,None]*t,axis=0); hs[q_['name']]=((ra<q_['r']*1.08)&(t<q_['r']*4)&(t>-np.linalg.norm(e_-i_)*1.05)).reshape(z.shape)
    anyh=np.zeros(z.shape,bool)
    for q_ in hs.values(): anyh|=q_
    for c,g in(('spin',0.),('spin_gas',1.)):
        T=S['spin']+g*S['gas']; W=vm(T); r={}
        for n,k in P.items():
            k=k&~anyh
            if not k.any(): continue
            wm=np.where(k,W,0); i=np.unravel_index(int(wm.argmax()),wm.shape); r[n]=dict(peak=round(float(wm[i])),p995=round(float(np.quantile(W[k],.995))),at=[round(float(G[j][i]),2) for j in range(3)],u=round(float(u[i]),2),z=round(float(z[i]),2),side='back' if h[i]>0 else 'hollow')
        for n,k in hs.items():
            if k.any(): r[n]=dict(peak=round(float(W[k].max())))
        out[c]=r
    return out
if __name__=='__main__':
    q=argparse.ArgumentParser(); q.add_argument('step'); q.add_argument('--ep',required=True); q.add_argument('--part',required=True); q.add_argument('--save',required=True); q.add_argument('--bc',default='slide'); q.add_argument('--mouths'); q.add_argument('--root'); q.add_argument('--springs'); q.add_argument('--hneck',type=float,default=.5); q.add_argument('--outer',type=float,default=.62); q.add_argument('--readonly',action='store_true')
    for n,v in dict(h=1.7,hroot=2.,hfoot=.5,hhole=.4,hslot=.3,rpm=15183.,foot=2.2,kn=1e6).items(): q.add_argument('--'+n,type=float,default=v)
    a=q.parse_args(); J=json.load(open(a.ep))['hpt']
    if a.root: rootshape(a.root)
    if not a.readonly: solve(a,J)
    r=read(a.save+'.npz',a.part,J,a.foot,a.mouths); json.dump(r,open(a.save+'.json','w'),indent=1); print({k:r[k] for k in r if k not in('spin','spin_gas')})
    for n in r['spin_gas']: s,g=r['spin'][n],r['spin_gas'][n]; print(f"{n:36s} spin {s['peak']:5d}  with gas {g['peak']:5d}"+(f"  (99.5% {g['p995']})  at z {g['z']} u {g['u']} {g['side']} {g['at']}" if 'at' in g else ''))
