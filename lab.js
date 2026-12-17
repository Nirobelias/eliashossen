/* Runs the three models in the visitor's browser. Nothing is uploaded.
   Geometry, decoding and braking rules match the Python code in the project repositories. */
{
const $ = i => document.getElementById(i);
const sig = z => 1 / (1 + Math.exp(-z));
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
let ortReady;
const loadOrt = () => ortReady ||= new Promise((ok, no) => {
  const s = document.createElement('script'); s.src = ORT + 'ort.wasm.min.js'; s.crossOrigin = 'anonymous';
  s.onload = () => { ort.env.wasm.wasmPaths = ORT; ort.env.wasm.numThreads = 1; ort.env.logLevel = 'error'; ok(); };
  s.onerror = () => { ortReady = null; no(new Error('The model runner did not load. Check your connection and try again.')); };
  document.head.append(s);
});
const models = {};
const model = name => models[name] ||= (async () => {
  try {
    await loadOrt();
    const r = await fetch(`try/${name}.onnx`);
    if (!r.ok) throw new Error('The model file did not load. Try again in a moment.');
    return await ort.InferenceSession.create(new Uint8Array(await r.arrayBuffer()), { executionProviders: ['wasm'] });
  } catch (e) { models[name] = null; throw e; }
})();
/* One model call at a time */
let queue = Promise.resolve();
const run = (net, feeds) => { const p = queue.then(() => net.run(feeds)); queue = p.catch(() => {}); return p; };
const canvas = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };
const ctx2 = c => c.getContext('2d', { willReadFrequently: true });

/* ---------- detector shared by the plate and print demos ---------- */
function letterbox(src, W, H) {
  const w = src.width, h = src.height, s = Math.min(W / w, H / h), nw = Math.max(1, Math.round(w * s)), nh = Math.max(1, Math.round(h * s));
  const dx = (W - nw) >> 1, dy = (H - nh) >> 1;
  let cur = src;                                     // halve repeatedly, so small text survives shrinking
  while (cur.width > 2 * nw && cur.height > 2 * nh) { const c = canvas(cur.width >> 1, cur.height >> 1); c.getContext('2d').drawImage(cur, 0, 0, c.width, c.height); cur = c; }
  const c = canvas(W, H), g = ctx2(c); g.fillStyle = 'rgb(114,114,114)'; g.fillRect(0, 0, W, H);
  g.imageSmoothingQuality = 'high'; g.drawImage(cur, dx, dy, nw, nh);
  const d = g.getImageData(0, 0, W, H).data, x = new Float32Array(3 * W * H);
  for (let i = 0, n = W * H; i < n; i++) { x[i] = d[4 * i] / 255; x[n + i] = d[4 * i + 1] / 255; x[2 * n + i] = d[4 * i + 2] / 255; }
  return { x, s, dx, dy };
}
const iou = (a, b) => { const w = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1), h = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1); if (w <= 0 || h <= 0) return 0; const i = w * h; return i / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - i); };
/* A plate found twice: drop a box that lies mostly inside a stronger one */
const dropNested = (boxes, share = .6) => { const keep = []; for (const b of [...boxes].sort((p, q) => q.score - p.score)) { const a = Math.max(1e-9, (b.x2 - b.x1) * (b.y2 - b.y1)); if (keep.every(k => Math.max(0, Math.min(b.x2, k.x2) - Math.max(b.x1, k.x1)) * Math.max(0, Math.min(b.y2, k.y2) - Math.max(b.y1, k.y1)) / a <= share)) keep.push(b); } return keep; };
async function detect(name, src, W, H, conf, overlap) {
  const net = await model(name), { x, s, dx, dy } = letterbox(src, W, H);
  const out = (await run(net, { image: new ort.Tensor('float32', x, [1, 3, H, W]) })).grid, o = out.data, [, C, h, w] = out.dims, n = h * w, all = [];
  const clip = v => Math.exp(Math.max(-6, Math.min(6, v))) * 8;
  for (let i = 0; i < n; i++) {
    let score = sig(o[i]); if (score <= conf) continue;
    const cx = (i % w + .5) * 8, cy = ((i / w | 0) + .5) * 8; let cls = 0;
    if (C > 5) { let m = -1e9, sum = 0; for (let c = 5; c < C; c++) if (o[c * n + i] > m) { m = o[c * n + i]; cls = c - 5; } for (let c = 5; c < C; c++) sum += Math.exp(o[c * n + i] - m); score /= sum; }
    all.push({ x1: cx - clip(o[n + i]), y1: cy - clip(o[2 * n + i]), x2: cx + clip(o[3 * n + i]), y2: cy + clip(o[4 * n + i]), score, cls });
  }
  all.sort((a, b) => b.score - a.score);
  const keep = []; for (const b of all) if (keep.every(k => iou(k, b) <= overlap)) keep.push(b);
  const fx = (v, d, m) => Math.max(0, Math.min(m, (v - d) / s));
  return keep.map(b => ({ ...b, x1: fx(b.x1, dx, src.width), x2: fx(b.x2, dx, src.width), y1: fx(b.y1, dy, src.height), y2: fx(b.y2, dy, src.height) })).filter(b => b.x2 - b.x1 > 1 && b.y2 - b.y1 > 1);
}
async function fileToCanvas(f, max = 1600) {
  let im;
  try { im = await createImageBitmap(f, { imageOrientation: 'from-image' }); }
  catch { throw new Error('That file could not be opened as a picture. Use a JPG or PNG.'); }
  const s = Math.min(1, max / Math.max(im.width, im.height)), c = canvas(Math.round(im.width * s), Math.round(im.height * s));
  const g = c.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(im, 0, 0, c.width, c.height); return c;
}
const urlToCanvas = async u => { const r = await fetch(u); if (!r.ok) throw new Error('The sample picture did not load.'); return fileToCanvas(await r.blob()); };
function show(view, src, boxes, colour) {
  view.width = src.width; view.height = src.height; const g = view.getContext('2d'); g.drawImage(src, 0, 0);
  g.lineWidth = Math.max(2, src.width / 220); g.strokeStyle = colour; for (const b of boxes) g.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
}
/* Wire a set of sample buttons, a file box and drag and drop to one handler */
function pictureInput(id, handler) {
  const say = $(id + '-say'), strip = $(id + '-samples'); let turn = 0;
  const go = async get => {
    const t = ++turn; say.textContent = 'Working. The first try also loads the model.'; say.dataset.s = 'busy';
    try { const c = await get(); const done = await handler(c); if (t === turn) done(); } catch (e) { if (t === turn) { say.textContent = e.message || 'Something went wrong. Try another picture.'; say.dataset.s = 'bad'; } }
  };
  strip.addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; for (const x of strip.children) x.setAttribute('aria-pressed', x === b); go(() => urlToCanvas(b.dataset.u)); });
  const pick = f => { if (!f) return; for (const x of strip.children) x.setAttribute('aria-pressed', false); go(() => fileToCanvas(f)); };
  $(id + '-file').addEventListener('change', e => { pick(e.target.files[0]); e.target.value = ''; });
  const zone = $(id + '-view').parentElement;
  zone.addEventListener('dragover', e => e.preventDefault()); zone.addEventListener('drop', e => { e.preventDefault(); pick(e.dataTransfer.files[0]); });
  return go;
}

/* ---------- number plates ---------- */
const DIG = [...'০১২৩৪৫৬৭৮৯'], LET = [...'অইউএকখগঘঙচছজঝটঠডঢতথদনপফবভমযলসহ'], METRO = 'মেট্রো';
const DIST = 'ঢাকা গাজীপুর নারায়ণগঞ্জ নরসিংদী মানিকগঞ্জ মুন্সিগঞ্জ টাঙ্গাইল কিশোরগঞ্জ ফরিদপুর গোপালগঞ্জ মাদারীপুর রাজবাড়ী শরীয়তপুর চট্টগ্রাম কক্সবাজার রাঙ্গামাটি বান্দরবান খাগড়াছড়ি ফেনী নোয়াখালী লক্ষ্মীপুর চাঁদপুর কুমিল্লা ব্রাহ্মণবাড়িয়া রাজশাহী নাটোর নওগাঁ চাঁপাইনবাবগঞ্জ পাবনা সিরাজগঞ্জ বগুড়া জয়পুরহাট রংপুর দিনাজপুর ঠাকুরগাঁও পঞ্চগড় নীলফামারী লালমনিরহাট কুড়িগ্রাম গাইবান্ধা খুলনা বাগেরহাট সাতক্ষীরা যশোর ঝিনাইদহ মাগুরা নড়াইল কুষ্টিয়া চুয়াডাঙ্গা মেহেরপুর বরিশাল ভোলা পটুয়াখালী পিরোজপুর বরগুনা ঝালকাঠি সিলেট মৌলভীবাজার হবিগঞ্জ সুনামগঞ্জ ময়মনসিংহ জামালপুর শেরপুর নেত্রকোনা'.split(' ');
const EN = 'Dhaka Gazipur Narayanganj Narsingdi Manikganj Munshiganj Tangail Kishoreganj Faridpur Gopalganj Madaripur Rajbari Shariatpur Chattogram Cox’s_Bazar Rangamati Bandarban Khagrachhari Feni Noakhali Lakshmipur Chandpur Cumilla Brahmanbaria Rajshahi Natore Naogaon Chapainawabganj Pabna Sirajganj Bogura Joypurhat Rangpur Dinajpur Thakurgaon Panchagarh Nilphamari Lalmonirhat Kurigram Gaibandha Khulna Bagerhat Satkhira Jashore Jhenaidah Magura Narail Kushtia Chuadanga Meherpur Barishal Bhola Patuakhali Pirojpur Barguna Jhalokathi Sylhet Moulvibazar Habiganj Sunamganj Mymensingh Jamalpur Sherpur Netrokona'.split(' ').map(s => s.replace('_', ' '));
const CLS = [...DIG, ...LET, METRO, ...DIST];
const ascii = s => s.replace(/[০-৯]/g, d => DIG.indexOf(d));
function rowsOf(boxes) {
  const rows = [], my = b => (b.y1 + b.y2) / 2;
  for (const b of [...boxes].sort((a, b) => a.x1 - b.x1)) {
    let best = null;
    for (const r of rows) { const l = r.at(-1), gap = Math.abs(my(l) - my(b)) / Math.max(1, Math.min(b.y2 - b.y1, l.y2 - l.y1)); if (gap < .6 && (!best || gap < best[0])) best = [gap, r]; }
    best ? best[1].push(b) : rows.push([b]);
  }
  const mean = r => r.reduce((s, b) => s + my(b), 0) / r.length;
  return rows.sort((a, b) => mean(a) - mean(b));
}
function compose(boxes) {
  const t = rowsOf(boxes).map(r => r.map(b => CLS[b.cls])), all = t.flat(), d = all.filter(x => DIG.includes(x)), w = all.filter(x => !DIG.includes(x)), l = w.filter(x => LET.includes(x)), p = w.filter(x => DIST.includes(x)), m = w.filter(x => x === METRO).length;
  if (d.length === 6 && l.length === 1 && p.length === 1 && m <= 1) return { ok: true, top: p[0] + (m ? ' ' + METRO : '') + '-' + l[0], low: d.slice(0, 2).join('') + '-' + d.slice(2).join(''), place: EN[DIST.indexOf(p[0])] + (m ? ' Metro' : '') };
  return { ok: false, top: t.map(r => r.join('')).join(' '), low: '', place: '' };
}
const readPlate = async crop => { const b = await detect('reader', crop, 224, 128, .35, .35); return { boxes: b, score: b.length ? b.reduce((s, x) => s + x.score, 0) / b.length : 0, ...compose(b) }; };
async function platesIn(src) {
  const found = dropNested(await detect('plate', src, 320, 256, .2, .4)), out = [];
  for (const b of found.slice(0, 4)) {
    const px = (b.x2 - b.x1) * .06, py = (b.y2 - b.y1) * .06, x = Math.max(0, b.x1 - px | 0), y = Math.max(0, b.y1 - py | 0);
    const c = canvas(Math.max(1, Math.min(src.width, b.x2 + px + 1) - x | 0), Math.max(1, Math.min(src.height, b.y2 + py + 1) - y | 0));
    c.getContext('2d').drawImage(src, -x, -y); out.push({ box: b, crop: c, r: await readPlate(c) });
  }
  return out;
}
function plateCards(list) {
  const root = $('plate-out'); root.replaceChildren();
  for (const { crop, r } of list) {
    const d = document.createElement('div'); d.className = 'plate'; crop.className = 'crop';
    const p = document.createElement('p'), s = document.createElement('p'); p.className = 'bn'; p.lang = 'bn';
    p.textContent = r.top ? `${r.top}${r.low ? '\n' + r.low : ''}` : 'Nothing readable';
    s.textContent = r.ok ? `${r.place}, ${ascii(r.low)}. Confidence ${Math.round(r.score * 100)}%.` : 'Incomplete, so a gate would ask a person to check.';
    d.append(crop, p, s); root.append(d);
  }
}
const plateGo = pictureInput('plate', async src => {
  const list = await platesIn(src);
  return () => {
    show($('plate-view'), src, list.map(p => p.box), '#ffc61a'); plateCards(list); const s = $('plate-say'); s.dataset.s = list.length ? 'ok' : 'none';
    s.textContent = list.length ? `Found ${list.length} plate${list.length > 1 ? 's' : ''}.` : 'No plate found. Try a closer, straighter photo of the plate.';
  };
});
/* Make-your-own plate */
$('mk-place').innerHTML = DIST.map((d, i) => `<option value="${i}">${EN[i]} (${d})</option>`).join('');
$('mk-letter').innerHTML = LET.map((l, i) => `<option ${l === 'গ' ? 'selected' : ''}>${l}</option>`).join('');
async function makePlate() {
  const num = $('mk-num').value.replace(/[০-৯]/g, d => DIG.indexOf(d)).replace(/\D/g, '').slice(0, 6).padEnd(6, '0'), bn = [...num].map(d => DIG[d]).join('');
  const top = DIST[$('mk-place').value] + ($('mk-metro').checked ? ' ' + METRO : '') + '-' + $('mk-letter').value, low = bn.slice(0, 2) + '-' + bn.slice(2);
  await document.fonts.load('600 60px "Hind Siliguri"', top);
  const c = canvas(900, 720), g = c.getContext('2d'), gr = (a, b, y0, y1) => { const q = g.createLinearGradient(0, y0, 0, y1); q.addColorStop(0, a); q.addColorStop(1, b); return q; };
  g.fillStyle = gr('#9fc3d6', '#dfe6e6', 0, 330); g.fillRect(0, 0, 900, 330); g.fillStyle = gr('#7d8284', '#5c6163', 330, 720); g.fillRect(0, 330, 900, 390);
  g.fillStyle = '#1a1c1e'; g.fillRect(200, 560, 90, 90); g.fillRect(610, 560, 90, 90);
  g.fillStyle = gr('#b5312a', '#85201b', 110, 610); g.beginPath(); for (const [x, y] of [[250, 110], [650, 110], [720, 330], [745, 385], [745, 600], [155, 600], [155, 385], [180, 330]]) g.lineTo(x, y); g.fill();
  g.fillStyle = '#25313a'; g.beginPath(); for (const [x, y] of [[270, 140], [630, 140], [680, 310], [220, 310]]) g.lineTo(x, y); g.fill();
  g.fillStyle = '#f3d9b0'; g.fillRect(170, 385, 85, 60); g.fillRect(645, 385, 85, 60); g.fillStyle = '#2b2e30'; g.fillRect(150, 575, 600, 34);
  const pw = 290, ph = 128, x = 305, y = 432; g.fillStyle = '#f2f2f0'; g.fillRect(x, y, pw, ph); g.lineWidth = 4; g.strokeStyle = '#161616'; g.strokeRect(x + 5, y + 5, pw - 10, ph - 10);
  g.fillStyle = '#161616'; g.textAlign = 'center'; g.textBaseline = 'middle';
  for (const [s, yy, size] of [[top, y + 38, 44], [low, y + 91, 60]]) { let z = size; do g.font = `600 ${z--}px "Hind Siliguri",sans-serif`; while (g.measureText(s).width > pw - 34); g.fillText(s, x + pw / 2, yy); }
  return c;
}
$('mk').addEventListener('submit', e => { e.preventDefault(); for (const x of $('plate-samples').children) x.setAttribute('aria-pressed', false); plateGo(makePlate); });

/* ---------- 3D prints ---------- */
let lastPrint = null;
const printVerdict = () => {
  if (!lastPrint) return; const thr = $('print-thr').value / 100, hit = lastPrint.boxes.filter(b => b.score > thr), s = $('print-say');
  show($('print-view'), lastPrint.src, hit, '#ff2d2d'); s.dataset.s = hit.length ? 'bad' : 'ok';
  s.textContent = hit.length ? `Defect found, score ${hit[0].score.toFixed(2)}. The printer would stop.` : `No defect above ${thr.toFixed(2)}. The printer would keep going.`;
};
pictureInput('print', async src => { const boxes = await detect('defect', src, 256, 256, .05, .3); return () => { lastPrint = { src, boxes }; printVerdict(); }; });
$('print-thr').addEventListener('input', () => { $('print-thr-o').textContent = ($('print-thr').value / 100).toFixed(2); printVerdict(); });

/* ---------- collision avoidance ---------- */
const SIZE = 96, F = 74, CAM = 10, PITCH = 6 * Math.PI / 180, HALF = 15, NAMES = ['pedestrian', 'car', 'motorcycle'], TALL = [17, 14, 16];
let SHAPES = null;
const project = (x, y, z, off) => { x -= off; y -= CAM; const c = Math.cos(PITCH), s = Math.sin(PITCH), Y = c * y + s * z, Z = Math.max(1, -s * y + c * z); return [SIZE / 2 + F * x / Z, SIZE / 2 - F * Y / Z]; };
const grey = v => `rgb(${v},${v},${v})`;
/* The camera's 96-unit square sits in the middle; a wide canvas shows more to each side. */
const fitView = (w, h) => { const k = Math.min(h / 72, w / SIZE); return { k, ox: (w - SIZE * k) / 2, oy: (h - SIZE * k) / 2 }; };
/* pal: colours by part */
function scene(g, w, h, pal, off, thing, travelled) {
  const { k, ox, oy } = fitView(w, h), P = (x, y, z) => { const [u, v] = project(x, y, z, off); return [u * k + ox, v * k + oy]; };
  const poly = (pts, f) => { g.fillStyle = f; g.beginPath(); for (const p of pts) g.lineTo(...p); g.closePath(); g.fill(); };
  const hz = (SIZE / 2 - F * Math.tan(PITCH)) * k + oy;
  g.fillStyle = pal.sky; g.fillRect(0, 0, w, h); g.fillStyle = pal.grass; g.fillRect(0, hz, w, h - hz);
  if (pal.hills) for (const [x, ww, hh, c] of pal.hills) { g.fillStyle = c; g.fillRect(x * k + ox, hz - hh * k, ww * k, hh * k + 1); }
  const strip = (a, b, f, z0 = 7, z1 = 600) => poly([P(a, 0, z0), P(a, 0, z1), P(b, 0, z1), P(b, 0, z0)], f);
  strip(-HALF - 3, HALF + 3, pal.road);
  if (pal.texture) for (let z = 20 - travelled % 20; z < 260; z += 20) if (z > 8) strip(-HALF - 3, HALF + 3, pal.texture, z, z + 5);
  for (const s of [-1, 1]) strip(s * HALF - .9, s * HALF + .9, pal.line);
  if (thing && thing.z > 4) {
    const H = TALL[thing.cls];
    if (pal.texture) { const [x, y] = P(thing.x, 0, thing.z), r = H * F / thing.z * k; g.fillStyle = 'rgba(0,0,0,.28)'; g.beginPath(); g.ellipse(x, y, r * SHAPES[NAMES[thing.cls]].width * .55, r * .06, 0, 0, 7); g.fill(); }
    for (const q of SHAPES[NAMES[thing.cls]].variants[thing.variant]) {
      const pts = q[0] === 'poly' ? q[2] : Array.from({ length: 24 }, (_, i) => [q[2] + q[4] * Math.cos(i * Math.PI / 12), q[3] + q[5] * Math.sin(i * Math.PI / 12)]);
      poly(pts.map(([a, b]) => P(thing.x + a * H, b * H, thing.z)), pal.parts[q[1]]);
    }
  }
}
function decodeRoad(o, conf = .5) {
  const b = [], c = [], out = [];
  for (let i = 0; i < 144; i++) { c[i] = 0; for (let k = 1; k < 3; k++) if (o[k * 144 + i] > o[c[i] * 144 + i]) c[i] = k; b[i] = sig(o[c[i] * 144 + i]); }
  for (let y = 0; y < 12; y++) for (let x = 0; x < 12; x++) {
    const i = y * 12 + x; if (b[i] < conf) continue; let peak = true;
    for (let v = Math.max(0, y - 1); v <= Math.min(11, y + 1); v++) for (let u = Math.max(0, x - 1); u <= Math.min(11, x + 1); u++) if (b[v * 12 + u] > b[i]) peak = false;
    if (!peak) continue; const h = 16 * Math.exp(Math.min(3, o[432 + i])), X = (x + .5 + o[576 + i]) * 8;
    const d = F * TALL[c[i]] / Math.max(1, h); out.push({ cls: c[i], x: X, y: (y + .5 + o[720 + i]) * 8, h, score: b[i], d, side: (X - 48) * d / F });
  }
  return out;
}
const eye = canvas(96, 96), big = canvas(384, 384), eyeG = ctx2(eye);
const COL = { sky: '#cfdfe6', grass: '#8d9a86', road: '#6a7072', texture: 'rgba(255,255,255,.045)', line: '#f6f6f2', hills: [[-52, 20, 8, '#b4c1c5'], [-36, 9, 15, '#9dadb3'], [-20, 18, 10, '#acbabf'], [4, 12, 10, '#a9b8bd'], [13, 7, 17, '#98a9af'], [34, 16, 8, '#b4c1c5'], [61, 9, 14, '#a3b3b9'], [72, 18, 9, '#afbdc2'], [99, 8, 16, '#9dadb3'], [112, 22, 9, '#b1bec3'], [139, 10, 13, '#a3b3b9']] };
const PARTS = [['#2a3140', '#e0572b', '#d9a57e', '#14181b'], ['#26323a', '#c5352c', '#ffd9a0', '#14181b'], ['#30363a', '#e08a1e', '#e8e8e8', '#14181b']];
let sim = null, reduce = matchMedia('(prefers-reduced-motion:reduce)').matches;
const runs = [];
const val = i => +$(i).value;
function drawSim() {
  const v = $('road'), w = v.width = v.clientWidth * Math.min(2, devicePixelRatio || 1) | 0, h = v.height = v.clientHeight * Math.min(2, devicePixelRatio || 1) | 0, g = v.getContext('2d');
  const s = sim || { x: 0, z: 170, cls: val('r-what'), variant: 0, tx: 0, gone: 0, v: 0 };
  scene(g, w, h, { ...COL, parts: PARTS[s.cls] }, s.x, { cls: s.cls, x: s.tx, z: s.z, variant: s.variant }, s.gone);
  const f = w / 900;
  if (s.braking) { g.fillStyle = 'rgba(220,30,30,.9)'; g.fillRect(0, h - 10 * f, w, 10 * f); }
  for (const b of s.over ? [] : s.found || []) {
    const { k, ox, oy } = fitView(w, h), hw = b.h * SHAPES[NAMES[b.cls]].width / 2 + 1.5;
    g.strokeStyle = '#ffc61a'; g.lineWidth = 3 * Math.max(1, f); g.strokeRect((b.x - hw) * k + ox, (b.y - b.h / 2 - 1) * k + oy, hw * 2 * k, (b.h + 2) * k);
    const t = `${NAMES[b.cls]}, ${Math.round(b.d)} cm`; g.font = `600 ${Math.max(13, 17 * f)}px Archivo,sans-serif`; const m = g.measureText(t).width, X = Math.min(w - m - 14, Math.max(0, (b.x - hw) * k + ox)), Y = Math.max(0, (b.y - b.h / 2 - 1) * k + oy - 28 * Math.max(.8, f));
    g.fillStyle = '#ffc61a'; g.fillRect(X, Y, m + 12, 26 * Math.max(.8, f)); g.fillStyle = '#14181b'; g.textBaseline = 'middle'; g.fillText(t, X + 6, Y + 14 * Math.max(.8, f));
  }
}
function lookThroughCamera(s) {
  const g = big.getContext('2d'), p = s.look;
  scene(g, 384, 384, { sky: grey(p.sky), grass: grey(p.grass), road: grey(p.road), line: grey(235), parts: p.parts.map(grey) }, s.x, { cls: s.cls, x: s.tx, z: s.z, variant: s.variant }, 0);
  const m = canvas(192, 192); m.getContext('2d').drawImage(big, 0, 0, 192, 192); eyeG.drawImage(m, 0, 0, 96, 96);
  const im = eyeG.getImageData(0, 0, 96, 96), x = new Float32Array(9216);
  for (let i = 0; i < 9216; i++) { const v = Math.max(0, Math.min(255, im.data[4 * i] + (Math.random() - .5) * 9)); im.data[4 * i] = im.data[4 * i + 1] = im.data[4 * i + 2] = v; x[i] = v / 127.5 - 1; }
  $('eye').getContext('2d').putImageData(im, 0, 0); return x;
}
const status = (t, s) => { $('road-say').textContent = t; $('road-say').dataset.s = s; };
async function drive() {
  const id = Symbol(); status('Loading the car’s vision.', 'busy'); $('go').disabled = true;
  let net; try { net = await model('roadnet'); } catch (e) { status(e.message, 'bad'); $('go').disabled = false; return; }
  const cls = val('r-what'), u = (a, b) => a + Math.random() * (b - a);
  const s = sim = { id, x: 0, tx: u(-3, 3), z: 170, v: val('r-speed') / 100, set: val('r-speed') / 100, cls, variant: Math.random() * 2 | 0, gone: 0, braking: false, brakeAt: null, found: [], wait: [], gap: val('r-gap') / 100, late: val('r-late') / 1000, a: val('r-mu') * 9.814, look: { sky: u(160, 230), grass: u(110, 180), road: u(65, 115), parts: [u(15, 90), u(50, 230), u(150, 240), 25] } };
  const cfg = { speed: val('r-speed'), gap: val('r-gap'), late: val('r-late') };
  status('Driving. The car brakes by itself.', 'busy'); $('road').scrollIntoView({ block: 'nearest', behavior: reduce ? 'auto' : 'smooth' }); $('go').disabled = false; $('go').textContent = 'Start again';
  /* Fixed simulated time, so the result does not depend on how fast this device is. */
  let t = 0, next = 0; const dt = .01, start = performance.now(), end = (msg, st, gap) => {
    s.over = true; drawSim(); status(msg, st); runs.unshift({ ...cfg, cls, gap, st }); runs.length = Math.min(runs.length, 6); drawRuns(); $('go').textContent = 'Drive';
  };
  while (sim === s && !s.over) {
    if (t >= next - 1e-9) {
      next += .1; const o = await run(net, { image: new ort.Tensor('float32', lookThroughCamera(s), [1, 1, 96, 96]) }); if (sim !== s) return;
      s.found = decodeRoad(o.grid.data); const near = s.found.filter(b => Math.abs(b.side) < 13).map(b => b.d / 100), l = o.lines.data;
      s.wait.push({ at: t + s.late, d: near.length ? Math.min(...near) : null, left: l[0] > 0, right: l[1] > 0 });
      $('lines').textContent = l[0] > 0 && l[1] > 0 ? 'Sees both road lines' : l[0] > 0 ? 'Sees the left line only' : l[1] > 0 ? 'Sees the right line only' : 'Sees no road lines';
      drawSim(); const ahead = t * 1000 - (performance.now() - start); await new Promise(r => ahead > 4 && !reduce ? setTimeout(r, ahead) : requestAnimationFrame(r)); if (sim !== s) return;
    }
    while (s.wait.length && s.wait[0].at <= t) { const c = s.wait.shift(); s.braking = c.d !== null && c.d < s.gap * (s.braking ? 1.1 : 1); if (s.braking && s.brakeAt === null) s.brakeAt = s.z; s.steer = c.right && !c.left ? -1 : c.left && !c.right ? 1 : 0; }
    s.v = s.braking ? Math.max(0, s.v - s.a * dt) : Math.min(s.set, s.v + s.a * .25 * dt); s.z -= s.v * 100 * dt; s.gone += s.v * 100 * dt; s.x += (s.steer || 0) * .25 * s.v * 100 * dt; t += dt;
    if (s.z <= 0) { s.z = 5; return end('It hit the ' + NAMES[cls] + '. Try a shorter delay or a longer braking distance.', 'bad', 0); }
    if (s.v === 0 && s.braking) return end(`Stopped ${Math.round(s.z)} cm away. After the delay, the brakes came on at ${Math.round(s.brakeAt)} cm.`, 'ok', s.z);
    if (t > 25) return end('The car did not finish the run. Try a faster speed.', 'bad', s.z);
  }
}
function drawRuns() { $('runs').innerHTML = runs.map(r => `<li data-s="${r.st}"><span>${NAMES[r.cls][0].toUpperCase() + NAMES[r.cls].slice(1)}, ${r.speed} cm/s, ${r.late} ms delay</span><i><b style="width:${Math.min(100, r.gap / .8)}%"></b></i><span>${r.st === 'ok' ? Math.round(r.gap) + ' cm left' : 'Hit'}</span></li>`).join(''); }
for (const [i, f] of [['r-speed', v => v + ' cm/s'], ['r-late', v => v + ' ms'], ['r-gap', v => v + ' cm']]) { const o = () => $(i + '-o').textContent = f(val(i)); $(i).addEventListener('input', o); o(); }
$('go').addEventListener('click', drive);
$('r-what').addEventListener('change', () => { if (!sim || sim.over) { sim = null; drawSim(); } });
fetch('try/shapes.json').then(r => r.json()).then(j => { SHAPES = j; document.fonts.ready.then(() => drawSim()); const ro = new ResizeObserver(() => drawSim()); ro.observe($('road')); }).catch(() => status('The road scene did not load. Reload the page.', 'bad'));
}
