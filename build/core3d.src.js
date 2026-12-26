// A concrete core sample, cut open, with silica (SiO2) nanoparticles drifting into the cut faces.
// Built for the hero of Md Elias Hossen's site. Bundled with esbuild into core3d.js.
import {
  ACESFilmicToneMapping, CanvasTexture, Color, CylinderGeometry, DirectionalLight, DoubleSide,
  Group, MeshBasicMaterial, HemisphereLight, InstancedMesh, Matrix4, Mesh, MeshPhysicalMaterial, MeshStandardMaterial,
  PCFShadowMap, PerspectiveCamera, PlaneGeometry, PMREMGenerator, Quaternion, Scene,
  ShadowMaterial, SphereGeometry, SRGBColorSpace, Vector3, WebGLRenderer,
} from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

const R = 1, H = 2.3, WEDGE = Math.PI / 2, AIM = 0.42;          // core radius, height, opening, where the opening faces
const T0 = AIM + WEDGE / 2, T1 = AIM - WEDGE / 2;                 // the two cut faces (radial angles)
const PLINTH = '#d29408', GLOW = '#5fe3ff';

function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }

// Paint a polished concrete section: paste, stone, pores, and silica nanoparticles packed near a crack tip.
function section(w, h, seed, round) {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const g = c.getContext('2d'), r = rng(seed);
  g.fillStyle = '#a49c8d'; g.fillRect(0, 0, w, h);
  const img = g.getImageData(0, 0, w, h), d = img.data;          // fine grain in the paste
  for (let i = 0; i < d.length; i += 4) { const n = (r() - .5) * 22; d[i] += n; d[i + 1] += n; d[i + 2] += n * .9; }
  g.putImageData(img, 0, 0);
  const stones = ['#5f656b', '#7c766c', '#4c5156', '#8d8473', '#41464c', '#6d655a', '#958d80'];
  const n = Math.round(w * h / 2600);
  for (let k = 0; k < n; k++) {                                   // angular aggregate
    const x = r() * w, y = r() * h, s = (7 + r() ** 2 * 52) * Math.max(w, 1024) / 1024 * (round ? 1 : .85), v = 5 + (r() * 5 | 0), a0 = r() * 6.28;
    if (round) { const dx = x - w / 2, dy = y - h / 2; if (dx * dx + dy * dy > (w / 2 - s) ** 2) continue; }
    g.beginPath();
    for (let j = 0; j < v; j++) { const a = a0 + j / v * 6.28 + (r() - .5) * .7, q = s * (.55 + r() * .5); g[j ? 'lineTo' : 'moveTo'](x + Math.cos(a) * q, y + Math.sin(a) * q); }
    g.closePath();
    const col = stones[r() * stones.length | 0], gr = g.createLinearGradient(x - s, y - s, x + s, y + s);
    gr.addColorStop(0, col); gr.addColorStop(1, new Color(col).multiplyScalar(.8).getStyle());
    g.fillStyle = gr; g.fill(); g.strokeStyle = 'rgba(60,55,48,.35)'; g.lineWidth = 1.2 * w / 1024; g.stroke();
  }
  for (let k = 0; k < n * .9; k++) {                              // pores
    const x = r() * w, y = r() * h, s = (1.5 + r() ** 3 * 9) * w / 1024;
    g.fillStyle = `rgba(52,47,40,${.5 + r() * .4})`; g.beginPath(); g.ellipse(x, y, s, s * (.7 + r() * .3), r() * 3, 0, 6.28); g.fill();
  }
  // a hairline crack that stops where the nanoparticles have filled the paste
  let x = w * .08, y = h * (.3 + r() * .4); const tipX = w * .58, tipY = y + (r() - .5) * h * .1;
  g.strokeStyle = 'rgba(38,34,30,.85)'; g.lineWidth = 1.6 * w / 1024; g.beginPath(); g.moveTo(x, y);
  while (x < tipX) { x += (8 + r() * 14) * w / 1024; y += (r() - .5) * 14 * w / 1024 + (tipY - y) * .05; g.lineTo(x, y); }
  g.stroke();
  for (let k = 0; k < 1500; k++) {                                 // silica nanoparticles packed at the tip
    const a = r() * 6.28, q = Math.sqrt(r()) * w * .1;
    g.fillStyle = r() < .4 ? `rgba(226,250,255,${.6 + r() * .4})` : `rgba(70,205,245,${.55 + r() * .45})`; g.beginPath(); g.arc(x + w * .05 + Math.cos(a) * q, y + Math.sin(a) * q * .8, (.8 + r() * 1.8) * w / 1024, 0, 6.28); g.fill();
  }
  const t = new CanvasTexture(c); t.colorSpace = SRGBColorSpace; t.anisotropy = 4; return t;
}

function skin(seed) {                                             // the cored outside surface
  const c = document.createElement('canvas'); c.width = 1024; c.height = 512;
  const g = c.getContext('2d'), r = rng(seed);
  g.fillStyle = '#a9a295'; g.fillRect(0, 0, 1024, 512);
  const img = g.getImageData(0, 0, 1024, 512), d = img.data;
  for (let i = 0; i < d.length; i += 4) { const n = (r() - .5) * 16; d[i] += n; d[i + 1] += n; d[i + 2] += n; }
  g.putImageData(img, 0, 0);
  for (let k = 0; k < 260; k++) { const s = .8 + r() ** 3 * 5; g.fillStyle = `rgba(70,64,56,${.25 + r() * .4})`; g.beginPath(); g.arc(r() * 1024, r() * 512, s, 0, 6.28); g.fill(); }
  for (let k = 0; k < 60; k++) { g.strokeStyle = `rgba(120,112,100,${.08 + r() * .1})`; g.lineWidth = 1; const y = r() * 512; g.beginPath(); g.moveTo(0, y); g.lineTo(1024, y + (r() - .5) * 6); g.stroke(); }
  const t = new CanvasTexture(c); t.colorSpace = SRGBColorSpace; return t;
}

export function mount(stage, { still = false } = {}) {
  const canvas = document.createElement('canvas');
  canvas.setAttribute('aria-hidden', 'true');
  let renderer;
  try { renderer = new WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'low-power' }); }
  catch (e) { return null; }                                      // no WebGL: the poster image stays
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  renderer.outputColorSpace = SRGBColorSpace; renderer.toneMapping = ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = PCFShadowMap;

  const scene = new Scene(), pm = new PMREMGenerator(renderer);
  scene.environment = pm.fromScene(new RoomEnvironment(), .04).texture;
  const cam = new PerspectiveCamera(28, 1, .1, 60); cam.position.set(0, 2.5, 7.9);

  scene.add(new HemisphereLight('#fffaf0', '#9aa6b2', .35));
  const key = new DirectionalLight('#fff3df', 2.4); key.position.set(3.2, 5.5, 4.2); key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024); key.shadow.radius = 6; key.shadow.bias = -.0004;
  Object.assign(key.shadow.camera, { left: -3, right: 3, top: 3, bottom: -3, near: 1, far: 16 });
  scene.add(key);
  const rim = new DirectionalLight('#cfdcff', 1.1); rim.position.set(-4.5, 2.5, -3.5); scene.add(rim);

  const rig = new Group(); scene.add(rig);
  const core = new Group(); rig.add(core);
  const cut = section(1024, 1024, 7, true), face = section(512, 1152, 11, false), outside = skin(3);
  const mat = (map, rough = .86) => new MeshStandardMaterial({ map, roughness: rough, metalness: 0, envMapIntensity: .3 });
  const body = new Mesh(new CylinderGeometry(R, R, H, 128, 1, false, T0, Math.PI * 2 - WEDGE), [mat(outside, .92), mat(cut, .5), mat(outside, .92)]);
  body.castShadow = true; core.add(body);
  for (const [a, flip] of [[T0, false], [T1, true]]) {           // the two flat cut faces of the opening
    const p = new Mesh(new PlaneGeometry(R, H), new MeshStandardMaterial({ map: face, roughness: .62, envMapIntensity: .3, side: DoubleSide }));
    p.position.set(Math.sin(a) * R / 2, 0, Math.cos(a) * R / 2); p.rotation.y = a - Math.PI / 2;
    if (flip) p.scale.x = -1;
    p.castShadow = true; core.add(p);
  }
  const plinth = new Mesh(new CylinderGeometry(1.42, 1.48, .14, 128),
    new MeshPhysicalMaterial({ color: PLINTH, toneMapped: false, roughness: .5, clearcoat: 0, clearcoatRoughness: .4, envMapIntensity: .35 }));
  plinth.position.y = -H / 2 - .07; plinth.receiveShadow = true; plinth.castShadow = true; rig.add(plinth);
  const floor = new Mesh(new PlaneGeometry(14, 14), new ShadowMaterial({ opacity: .3 }));
  floor.rotation.x = -Math.PI / 2; floor.position.y = -H / 2 - .14; floor.receiveShadow = true; scene.add(floor);

  // Silica nanoparticles: each one drifts in from outside and settles into one of the cut faces.
  const N = 170, r = rng(99), parts = [];
  const dots = new InstancedMesh(new SphereGeometry(.024, 14, 10), new MeshBasicMaterial({ color: GLOW, toneMapped: false }), N);
  core.add(dots);
  for (let i = 0; i < N; i++) {
    const out = AIM + (r() - .5) * 1.2, start = new Vector3(Math.sin(out) * (1.5 + r() * .6), -.2 + r() * 1.6, Math.cos(out) * (1.5 + r() * .6));
    const a = r() < .5 ? T0 : T1, q = .15 + r() * .8, end = new Vector3(Math.sin(a) * q, (r() - .5) * H * .85, Math.cos(a) * q);
    const mid = start.clone().lerp(end, .5).add(new Vector3((r() - .5) * .5, .25 + r() * .3, (r() - .5) * .5));
    parts.push({ start, mid, end, off: r(), dur: 6 + r() * 7, size: .6 + r() * .8 });
  }
  const m4 = new Matrix4(), pos = new Vector3(), one = new Quaternion(), sc = new Vector3();
  function place(t) {
    for (let i = 0; i < N; i++) {
      const P = parts[i], u = ((t / P.dur + P.off) % 1), v = 1 - u;
      pos.set(0, 0, 0).addScaledVector(P.start, v * v).addScaledVector(P.mid, 2 * u * v).addScaledVector(P.end, u * u);
      const grow = Math.min(1, u / .12), sink = u > .9 ? (1 - u) / .1 : 1;
      sc.setScalar(P.size * grow * sink);
      dots.setMatrixAt(i, m4.compose(pos, one, sc));
    }
    dots.instanceMatrix.needsUpdate = true;
  }

  // Size, pointer and loop
  let w = 0, h = 0;
  function size() {
    const b = stage.getBoundingClientRect(); w = Math.max(1, b.width | 0); h = Math.max(1, b.height | 0);
    renderer.setSize(w, h, false); cam.aspect = w / h;
    cam.fov = w / h < .9 ? 33 : 29; cam.updateProjectionMatrix(); cam.lookAt(0, -.2, 0);
  }
  const aim = { x: 0, y: 0 }, now = { x: 0, y: 0 };
  addEventListener('pointermove', e => { aim.x = e.clientX / innerWidth * 2 - 1; aim.y = e.clientY / innerHeight * 2 - 1; }, { passive: true });
  // drag to turn the core; it keeps a little momentum, then eases back to show the cut
  let turn = 0, speed = 0, held = null;
  stage.addEventListener('pointerdown', e => { held = e.clientX; speed = 0; stage.setPointerCapture(e.pointerId); stage.classList.add('held'); });
  stage.addEventListener('pointermove', e => { if (held === null) return; speed = (e.clientX - held) * .011; turn += speed; held = e.clientX; });
  const drop = () => { held = null; stage.classList.remove('held'); };
  stage.addEventListener('pointerup', drop); stage.addEventListener('pointercancel', drop);
  const BASE = -.18;
  function frame(t) {
    now.x += (aim.x - now.x) * .05; now.y += (aim.y - now.y) * .05;
    if (held === null) {
      turn += speed; speed *= .95;
      if (Math.abs(speed) < .004) turn += (Math.round(turn / 6.2832) * 6.2832 - turn) * .025;
    }
    rig.rotation.y = BASE + Math.sin(t * .4) * .3 + now.x * .3 + turn + scrollY / innerHeight * 3.4;       // scrolling turns it too
    rig.rotation.x = now.y * .1;
    rig.position.y = Math.sin(t * .55) * .03;
    cam.position.x = now.x * .25; cam.lookAt(0, -.2, 0);
    place(t);
    renderer.render(scene, cam);
  }
  stage.append(canvas); size();
  new ResizeObserver(() => { size(); if (still) frame(6); }).observe(stage);
  if (still) { frame(6); stage.classList.add('live'); return { frame }; }
  let on = true, t0 = performance.now();
  new IntersectionObserver(([e]) => { on = e.isIntersecting; }).observe(stage);
  (function loop(ms) { requestAnimationFrame(loop); if (on && !document.hidden) frame((ms - t0) / 1000); })(t0);
  requestAnimationFrame(() => stage.classList.add('live'));
  return { frame };
}
