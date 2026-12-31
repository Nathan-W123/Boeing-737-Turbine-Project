// Live view of the engine: loads the packed CAD meshes, spins both shafts and draws the air and gas streams.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const $ = (id) => document.getElementById(id);
const FAN_RPM = 5175, CORE_RPM = 14460, THRUST = 27380, SLOWER = 800;   // take-off figures from the sizing model
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const state = { lever: 1, fan: 0, core: 0, heat: 0, cut: 1, cutTo: 1, air: 1, airTo: 1, names: false, clip: new URLSearchParams(location.search).has('clip') };

// Without 3D graphics there is nothing to show, so say so instead of loading forever.
if (!document.createElement('canvas').getContext('webgl2')) {
  document.body.classList.add('flat'); $('load').textContent = 'This browser has 3D graphics turned off. Try Chrome, Edge or Safari on another device.';
  throw new Error('WebGL 2 is not available');
}

// ---- stage
const renderer = new THREE.WebGLRenderer({ canvas: $('stage'), antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05; renderer.localClippingEnabled = true;
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(30, 1, .05, 60);
{
  const c = document.createElement('canvas'); c.width = 16; c.height = 512; const g = c.getContext('2d'), f = g.createLinearGradient(0, 0, 0, 512);
  f.addColorStop(0, '#24323b'); f.addColorStop(.55, '#4b5f6b'); f.addColorStop(1, '#1f2b33'); g.fillStyle = f; g.fillRect(0, 0, 16, 512);
  scene.background = new THREE.CanvasTexture(c); scene.background.colorSpace = THREE.SRGBColorSpace;
}
const pm = new THREE.PMREMGenerator(renderer); scene.environment = pm.fromScene(new RoomEnvironment(), .03).texture; scene.environmentIntensity = .62;
const key = new THREE.DirectionalLight('#fff3e2', 1.9); key.position.set(4, 6, 3); const rim = new THREE.DirectionalLight('#9fd0ff', 1.5); rim.position.set(-5, 2, -4); scene.add(key, rim);
const fire = new THREE.PointLight('#ff7a2a', 0, .55, 1.8); fire.position.set(.36, .06, -.29); scene.add(fire);
const controls = new OrbitControls(camera, renderer.domElement); controls.enableDamping = true; controls.minDistance = 1.2; controls.maxDistance = 11; controls.enablePan = false; controls.autoRotate = !calm; controls.autoRotateSpeed = .35;
controls.addEventListener('start', () => { controls.autoRotate = false; });

// The CAD axis is Y with Z up. Turned here so that the air runs left to right.
const root = new THREE.Group(); root.rotation.x = -Math.PI / 2; root.scale.setScalar(.001); root.position.z = -.45; scene.add(root);
const groups = { still: new THREE.Group(), lp: new THREE.Group(), hp: new THREE.Group() }; Object.values(groups).forEach((g) => root.add(g));
// Two planes make the cut. The first slides in and takes the near half away; raise the second one's number to keep a lower lip.
const OUT = 1.02, planes = [new THREE.Plane(new THREE.Vector3(-1, 0, 0), OUT), new THREE.Plane(new THREE.Vector3(0, -1, 0), -2)];
const glowing = [];
const GLOW = { 'Combustor liner': [1, .24, .03, .85], 'Nozzle vane segment': [1, .34, .08, 1.0], 'Cooled turbine blade': [1, .25, .05, .75], 'Shroud segment': [1, .22, .04, .5], 'Outer transition duct': [1, .16, .03, .4], 'Inner transition duct': [1, .16, .03, .4], 'Low-pressure turbine vanes': [1, .13, .02, .22], 'Low-pressure turbine blades': [1, .13, .02, .2] };

async function load() {
  const [list, bin] = await Promise.all([fetch('engine.json').then((r) => { if (!r.ok) throw r; return r.json(); }), fetch('engine.bin').then(async (r) => {
    if (!r.ok) throw r; const all = +r.headers.get('content-length'), rd = r.body.getReader(), parts = []; let n = 0;
    for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; if (all) $('bar').style.transform = `scaleX(${Math.min(1, n / all)})`; }
    const b = new Uint8Array(n); let o = 0; for (const p of parts) { b.set(p, o); o += p.length; } return b.buffer;
  })]);
  for (const s of list) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.InterleavedBufferAttribute(new THREE.InterleavedBuffer(new Uint16Array(bin, s.pos, s.nv * 4), 4), 3, 0));
    g.setAttribute('normal', new THREE.InterleavedBufferAttribute(new THREE.InterleavedBuffer(new Int8Array(bin, s.nor, s.nv * 4), 4), 3, 0, true));
    g.setIndex(new THREE.BufferAttribute(s.big ? new Uint32Array(bin, s.idx, s.ni) : new Uint16Array(bin, s.idx, s.ni), 1));
    const still = s.group === 'still', c = new THREE.Color(...s.color), pipe = /pipe|wiring|lead|line|manifold|tubes|duct$/i.test(s.name);
    const m = new THREE.MeshStandardMaterial({ color: c.multiplyScalar(1.15), metalness: pipe ? .35 : .78, roughness: /blade|Spinner/.test(s.name) ? .3 : .46, side: still ? THREE.DoubleSide : THREE.FrontSide });
    if (still) {   // cut faces are painted red, as on museum cutaway engines: where a wall is open, its inside shows
      m.clippingPlanes = planes; m.clipIntersection = true;
      m.onBeforeCompile = (q) => { q.fragmentShader = q.fragmentShader.replace('#include <dithering_fragment>', '#include <dithering_fragment>\n if (!gl_FrontFacing) gl_FragColor = vec4(.70, .19, .14, 1.);'); };
    }
    if (GLOW[s.name]) { const [r, gg, b, k] = GLOW[s.name]; m.emissive.setRGB(r, gg, b); m.emissiveIntensity = 0; glowing.push([m, k]); }
    const mesh = new THREE.InstancedMesh(g, m, s.count), at = new Float32Array(bin, s.at, s.count * 12), M = new THREE.Matrix4(), Q = new THREE.Matrix4().makeTranslation(...s.lo).multiply(new THREE.Matrix4().makeScale(s.scale, s.scale, s.scale));
    for (let i = 0; i < s.count; i++) { const a = at.subarray(i * 12, i * 12 + 12); M.set(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], 0, 0, 0, 1).multiply(Q); mesh.setMatrixAt(i, M); }
    mesh.frustumCulled = false; groups[s.group].add(mesh);
  }
}

// ---- air and gas. Each stop: distance along the engine, inner and outer radius (mm), colour, brightness, speed
const CORE = [[-2500, 20, 560, '#8fc4e6', 0, .8], [-1900, 40, 520, '#8fc4e6', .5, 1], [-1420, 215, 470, '#8fc4e6', .8, 1.2], [-1260, 262, 440, '#9ccbe8', .9, 1.1], [-1180, 318, 425, '#a9d0e6', .9, 1], [-960, 330, 413, '#b9d5e0', .9, 1], [-900, 315, 395, '#c3d8dc', .9, 1], [-800, 232, 322, '#ccd9d4', .9, 1.05], [-677, 240, 299, '#d8d8c4', .9, 1], [-526, 239, 271, '#e4d3ae', .9, .9], [-357, 226, 246, '#efc890', .9, .8], [-290, 246, 262, '#f3bd7c', .9, .55], [-240, 285, 360, '#ff9a3c', 1.2, .5], [-150, 282, 366, '#ff7a1e', 1.6, .7], [-72, 288, 336, '#ff7a22', 1.5, 1.3], [0, 291, 334, '#ff7426', 1.35, 1.9], [40, 292, 346, '#ff6d28', 1.2, 1.7], [120, 330, 388, '#fb6a2c', 1.05, 1.5], [275, 370, 448, '#f36a30', 1.05, 1.5], [432, 398, 533, '#ec6a36', 1, 1.5], [560, 385, 535, '#e66a3c', .95, 1.6], [860, 250, 480, '#dd6c44', .85, 1.9], [1300, 60, 460, '#c06a50', .45, 1.9], [2000, 10, 470, '#8f6c68', 0, 1.8]];
const BYPASS = [[-2500, 420, 980, '#8fc4e6', 0, .8], [-1900, 440, 800, '#8fc4e6', .5, 1], [-1420, 440, 768, '#8fc4e6', .8, 1.2], [-1200, 450, 768, '#93c9ea', .85, 1.35], [-900, 478, 768, '#98cdee', .85, 1.4], [-760, 484, 768, '#98cdee', .8, 1.6], [0, 500, 770, '#90c6ea', .55, 1.7], [500, 600, 790, '#8abfe4', .35, 1.7], [1300, 610, 830, '#84b6da', .15, 1.6], [2000, 610, 860, '#84b6da', 0, 1.5]];
const NS = 1700, path = (P) => P.map(([y, a, b, c, k, v]) => ({ y, a, b, c: new THREE.Color(c), k, v })), PC = path(CORE), PB = path(BYPASS);
const seed = (() => { let s = 7; return () => (s = (s * 16807) % 2147483647) / 2147483647; })();
const bits = Array.from({ length: NS }, (_, i) => ({ p: i % 5 < 2 ? PC : PB, y: -2500 + 4500 * seed(), u: Math.sqrt(seed()), th: seed() * Math.PI * 2, j: .75 + seed() * .5 }));
const streak = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 5, 1), new THREE.MeshBasicMaterial({ transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false }), NS);
streak.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(NS * 3), 3); streak.frustumCulled = false; root.add(streak);
const tmp = new THREE.Object3D(), col = new THREE.Color(), up = new THREE.Vector3(0, 1, 0), dir = new THREE.Vector3();
function at(p, y) { let i = 0; while (i < p.length - 2 && y > p[i + 1].y) i++; return [p[i], p[i + 1], clamp((y - p[i].y) / (p[i + 1].y - p[i].y))]; }
function air(dt) {
  const go = .12 + .88 * state.fan, show = state.air * clamp(state.fan * 4);
  streak.visible = show > .01; if (!streak.visible) return;
  for (let i = 0; i < NS; i++) {
    const b = bits[i]; let [s, e, t] = at(b.p, b.y); const v = (s.v + (e.v - s.v) * t) * b.j; b.y += v * go * 620 * dt; if (b.y > 2000) { b.y -= 4500; b.th = seed() * Math.PI * 2; } [s, e, t] = at(b.p, b.y);
    const a = s.a + (e.a - s.a) * t, o = s.b + (e.b - s.b) * t, r = a + (o - a) * (.06 + .88 * b.u), slope = ((e.a - s.a) + (e.b - e.a - s.b + s.a) * b.u) / (e.y - s.y), k = (s.k + (e.k - s.k) * t) * show, hot = b.p === PC;
    const ca = Math.sin(b.th), sa = Math.cos(b.th); tmp.position.set(r * ca, b.y, r * sa); dir.set(slope * ca, 1, slope * sa).normalize(); tmp.quaternion.setFromUnitVectors(up, dir); const w = hot ? 1.5 : 2.1; tmp.scale.set(w, (26 + 60 * go) * v, w); tmp.updateMatrix(); streak.setMatrixAt(i, tmp.matrix);
    const warm = b.y > -330 && hot ? .25 + .75 * state.heat : 1; col.copy(s.c).lerp(e.c, t).multiplyScalar(k * warm * .62); streak.setColorAt(i, col);
  }
  streak.instanceMatrix.needsUpdate = true; streak.instanceColor.needsUpdate = true;
}

// ---- names pinned to the engine
const NAMES = [['Fan', -1330, 640], ['Booster', -1060, 372], ['Compressor', -560, 262], ['Burner', -165, 372], ['High-pressure turbine', 0, 330], ['Low-pressure turbine', 320, 470], ['Exhaust', 690, 500]].map(([n, y, r]) => { const el = document.createElement('div'); el.className = 'name'; el.innerHTML = `<span>${n}</span>`; $('names').append(el); return { el, p: new THREE.Vector3(r * .5, y, r * .866) }; });
const pv = new THREE.Vector3();
function names() { const on = state.names && state.cut > .6; $('names').style.opacity = on ? 1 : 0; if (!on) return; const w = innerWidth, h = innerHeight; let i = 0; const tall = w < 900 ? [30, 80, 62, 82, 107, 118, 56] : [56, 84, 56, 92, 56, 116, 56]; for (const n of NAMES) { pv.copy(n.p); root.localToWorld(pv).project(camera); n.el.style.transform = `translate(${((pv.x + 1) / 2 * w).toFixed(1)}px,${((1 - pv.y) / 2 * h).toFixed(1)}px)`; n.el.style.setProperty('--h', `${tall[i++]}px`); } }

// ---- running
const fmt = (n) => Math.round(n).toLocaleString('en-US');
function speeds(l) { const idle = .15; return l < idle ? [l / idle * .2, l / idle * .6] : [.2 + .8 * (l - idle) / (1 - idle), .6 + .4 * (l - idle) / (1 - idle)]; }
function step(dt) {
  const [f, c] = speeds(state.lever), e = (k) => 1 - Math.exp(-dt * k); state.fan += (f - state.fan) * e(1.1); state.core += (c - state.core) * e(1.5); state.heat += (smooth(.1, 1, state.lever) - state.heat) * e(1.6); state.cut += (state.cutTo - state.cut) * e(4); state.air += (state.airTo - state.air) * e(4); pose(dt);
}
function pose(dt, turn = 1) {
  groups.lp.rotation.y += state.fan * FAN_RPM / SLOWER / 60 * Math.PI * 2 * dt * turn; groups.hp.rotation.y += state.core * CORE_RPM / SLOWER / 60 * Math.PI * 2 * dt * turn;
  planes[0].constant = OUT * (1 - state.cut) + .001; for (const [m, k] of glowing) m.emissiveIntensity = k * state.heat; fire.intensity = 1.2 * state.heat * state.cut; air(dt);
}
let shown = 0;
function read(now) { if (now - shown < 90) return; shown = now; $('thrust').textContent = fmt(Math.round(THRUST * state.fan ** 2 / 10) * 10); $('fan').textContent = fmt(FAN_RPM * state.fan / 5) === '0' ? '0' : fmt(Math.round(FAN_RPM * state.fan / 5) * 5); $('core').textContent = fmt(Math.round(CORE_RPM * state.core / 10) * 10); }
function size() { const w = innerWidth, h = innerHeight; renderer.setSize(w, h, false); camera.aspect = w / h; camera.fov = w / h < 1 ? 56 : 30; camera.updateProjectionMatrix(); }
function look(az, el, d, ty = 0) { controls.target.set(0, ty, 0); camera.position.set(d * Math.cos(el) * Math.cos(az), ty + d * Math.sin(el), d * Math.cos(el) * Math.sin(az)); camera.lookAt(controls.target); }
addEventListener('resize', size); size(); look(.32, .3, innerWidth < innerHeight ? 7.9 : 6.1);

const press = (id, get, set) => { const b = $(id), paint = () => b.setAttribute('aria-pressed', get()); b.addEventListener('click', () => { set(!get()); paint(); }); paint(); };
press('cut', () => state.cutTo > .5, (v) => { state.cutTo = +v; }); press('air', () => state.airTo > .5, (v) => { state.airTo = +v; }); press('label', () => state.names, (v) => { state.names = v; if (v && state.cutTo < .5) $('cut').click(); });
const lever = $('lever'), word = (v) => (v < .02 ? 'Off' : Math.abs(v - .15) < .03 ? 'Idle' : v > .985 ? 'Take-off' : `${Math.round(v * 100)}%`);
const setLever = () => { state.lever = lever.value / 100; lever.style.setProperty('--v', state.lever); lever.setAttribute('aria-valuetext', word(state.lever)); }; lever.addEventListener('input', setLever); setLever();

const clock = { t: 0 };
load().then(() => {
  document.body.classList.add('ready'); if (state.clip) { document.body.classList.add('clip'); return; }
  renderer.setAnimationLoop((now) => { const dt = Math.min(.05, (now - clock.t) / 1000 || 0); clock.t = now; step(dt); controls.update(); renderer.render(scene, camera); names(); read(now); });
}).catch(() => { $('load').textContent = 'The engine could not load. Reload the page to try again.'; });
// used only to film the clip for the README
window.film = (o, dt, turn = 1) => {
  Object.assign(state, o.state); state.names = o.names > 0; if (o.lever !== undefined) { lever.value = o.lever * 100; setLever(); }
  look(o.az, o.el, o.d, o.ty || 0); camera.setViewOffset(innerWidth, innerHeight, innerWidth * (o.shift || 0), 0, innerWidth, innerHeight);
  pose(dt, turn); renderer.render(scene, camera); names(); $('names').style.opacity = o.names; shown = -1e9; read(0); return new Promise((r) => requestAnimationFrame(() => r()));
};
