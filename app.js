/* Urban heat as a graph: every view below is drawn from results.json / design.json (see ../export_data.py). */
(async () => {
const $ = i => document.getElementById(i), T3 = THREE;
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
let moving = !still;

/* ---------- decode and colour ---------- */
const dec = (s, T) => new T(Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer);
const f2 = s => Float32Array.from(dec(s, Int16Array), v => v / 100);
const rows = (a, n) => Array.from({length: a.length / n}, (_, i) => a.subarray(i * n, i * n + n));
const ramp = hex => { const c = hex.split(' ').map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16))); return t => { t = Math.max(0, Math.min(1, t || 0)) * (c.length - 1); const i = Math.min(c.length - 2, t | 0), f = t - i; return c[i].map((v, k) => v + (c[i + 1][k] - v) * f); }; };
const HEAT = ramp('#0b0724 #2f0a5b #65156e #9f2a63 #d44842 #f57d15 #fac228 #fcffa4');
const TEAL = ramp('#071918 #0f4d4b #1fa9a4 #b9fffa');
const DIV = ramp('#35d6d0 #1c7f7c #2b2d2e #b23c28 #ff7a5c');
const css = c => `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`;
const col = c => new T3.Color(c[0] / 255, c[1] / 255, c[2] / 255);
const YEL = '#c39b1c', TL = '#1fa9a4', RED = '#e0533a';
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const ext = a => a.reduce((r, v) => [Math.min(r[0], v), Math.max(r[1], v)], [1e9, -1e9]);
const key = (el, r, a, b) => { el.innerHTML = `<span>${a}</span><i style="background:linear-gradient(90deg,${[0, .2, .4, .6, .8, 1].map(t => css(r(t))).join()})"></i><span>${b}</span>`; };
const hh = t => String(t + 8).padStart(2, '0') + ':00';
const tip = $('tip');
const showTip = (e, s) => { tip.hidden = !s; if (s) { tip.textContent = s; tip.style.left = Math.min(e.clientX + 14, innerWidth - 250) + 'px'; tip.style.top = Math.max(4, e.clientY - 44) + 'px'; } };

/* ---------- data ---------- */
let R, D;
try {
  [R, D] = await Promise.all(['results.json', 'design.json'].map(async u => { const r = await fetch(u); if (!r.ok) throw Error(u + ' ' + r.status); return r.json(); }));
  await Promise.race([document.fonts.load('16px Questrial'), new Promise(r => setTimeout(r, 2500))]);
} catch (e) { $('load').textContent = 'The model results did not load. Reload the page to try again.'; throw e; }
$('load').remove();

function prep(s) {
  const n = s.n, o = {...s, P: f2(s.pos), U: rows(f2(s.utci), n), Y: rows(f2(s.truth), n), sh: rows(dec(s.shadow, Int16Array), n), ve: rows(dec(s.veg, Int16Array), n)};
  const k = dec(s.knn, Uint16Array), E = k.length / 2; o.E = Array.from({length: E}, (_, i) => [k[i], k[i + E]]);
  o.obj = {}; s.buildings.forEach(b => { b.c = [mean(b.p.map(q => q[0])), mean(b.p.map(q => q[1]))]; o.obj[b.i] = {x: b.c[0], y: b.c[1], b}; });
  s.trees.forEach((t, j) => o.obj[s.nb + j] = {x: t[0], y: t[1], t});
  return o;
}
const S = prep(R.showcase), n = S.n, TRIO = R.trio.map(prep);
const [ULO, UHI] = [Math.floor(Math.min(...S.U.map(a => ext(a)[0]))), Math.ceil(Math.max(...S.U.map(a => ext(a)[1])))];
/* wind edges: neighbours lying along the hour's wind vector, the test used in dataset.py */
const wind = R.wind.map(d => [Math.sin(d * Math.PI / 180), Math.cos(d * Math.PI / 180)]);
const windE = t => S.E.filter(([a, b]) => (S.P[2 * b] - S.P[2 * a]) * wind[t][0] + (S.P[2 * b + 1] - S.P[2 * a + 1]) * wind[t][1] > 0);

/* continuous field between the 4 m nodes: inverse-distance weights of the 4 nearest */
function field(P, G = 100, half = 40) {
  const N = P.length / 2, I = new Int32Array(G * G * 4).fill(-1), W = new Float32Array(G * G * 4), buf = document.createElement('canvas'); buf.width = buf.height = G;
  for (let r = 0; r < G; r++) for (let c = 0; c < G; c++) {
    const x = -half + (c + .5) / G * 2 * half, y = half - (r + .5) / G * 2 * half, q = (r * G + c) * 4, bd = [1e9, 1e9, 1e9, 1e9], bi = [-1, -1, -1, -1];
    for (let i = 0; i < N; i++) { const d = (P[2 * i] - x) ** 2 + (P[2 * i + 1] - y) ** 2; if (d < bd[3]) { let k = 3; while (k && bd[k - 1] > d) { bd[k] = bd[k - 1]; bi[k] = bi[k - 1]; k--; } bd[k] = d; bi[k] = i; } }
    if (bd[0] > 26) continue; let s = 0; for (let k = 0; k < 4; k++) s += W[q + k] = bd[k] > 70 ? 0 : 1 / (bd[k] + .4); for (let k = 0; k < 4; k++) { W[q + k] /= s; I[q + k] = bi[k]; }
  }
  const at = (v, r, c) => { const q = (r * G + c) * 4; if (I[q] < 0) return NaN; let s = 0; for (let k = 0; k < 4; k++) if (I[q + k] >= 0) s += W[q + k] * v[I[q + k]]; return s; };
  const paint = (v, lo, hi, rmp, cv = buf) => { cv.width = cv.height = G; const g = cv.getContext('2d'), im = g.createImageData(G, G); for (let i = 0; i < G * G; i++) { const u = at(v, i / G | 0, i % G); if (u === u) { const c = rmp((u - lo) / (hi - lo)); im.data.set([c[0], c[1], c[2], 255], i * 4); } } g.putImageData(im, 0, 0); return cv; };
  return {G, half, at, paint};
}

/* ---------- one WebGL renderer shared by every 3D view ---------- */
const gl = new T3.WebGLRenderer({antialias: true, alpha: true}); gl.setClearColor(0, 0); gl.autoClear = true;
gl.outputEncoding = T3.LinearEncoding; let GW = 0, GH = 0;
const dpr = () => Math.min(devicePixelRatio || 1, 1.75), views = [];
const eye = new IntersectionObserver(es => es.forEach(e => { const v = views.find(v => v.cv === e.target); if (v) { v.on = e.isIntersecting; v.dirty = true; } }), {rootMargin: '80px'});
function fit(cv) { const d = dpr(), w = Math.round(cv.clientWidth * d), h = Math.round(cv.clientHeight * d); if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; return true; } return false; }
class View {
  constructor(id, o) { Object.assign(this, {az: -.6, el: .6, span: 110, look: [0, 0, 0], wide: 1}, o); this.cv = $(id); this.g = this.cv.getContext('2d'); this.dirty = true; this.t = 0;
    if (!this.flat) { this.scene = new T3.Scene(); this.cam = new T3.OrthographicCamera(-1, 1, 1, -1, -900, 900); this.scene.add(new T3.AmbientLight(0xffffff, .5)); const l = new T3.DirectionalLight(0xffffff, .62); l.position.set(-.55, 1, .5); this.scene.add(l); this.drag(); }
    views.push(this); eye.observe(this.cv); }
  drag() { let p = null; const c = this.cv; c.onpointerdown = e => { p = [e.clientX, e.clientY, this.az, this.el, e.pointerType]; c.setPointerCapture(e.pointerId); }; c.onpointermove = e => { if (!p) return; this.az = p[2] - (e.clientX - p[0]) * .006; if (p[4] === 'mouse') this.el = Math.max(.12, Math.min(1.5, p[3] + (e.clientY - p[1]) * .005)); this.dirty = this.held = true; }; c.onpointerup = c.onpointercancel = () => p = null;
    c.onkeydown = e => { const k = {ArrowLeft: [-.1, 0], ArrowRight: [.1, 0], ArrowUp: [0, .08], ArrowDown: [0, -.08]}[e.key]; if (!k) return; e.preventDefault(); this.az += k[0]; this.el = Math.max(.12, Math.min(1.5, this.el + k[1])); this.dirty = this.held = true; }; }
  px(x, y, z) { const v = new T3.Vector3(x, z, -y).project(this.cam); return [(v.x + 1) / 2 * this.cv.clientWidth, (1 - v.y) / 2 * this.cv.clientHeight]; }
  draw(dt) {
    if (fit(this.cv)) this.dirty = true; const w = this.cv.width, h = this.cv.height; if (!w || !h) return;
    if (moving && this.tick) { this.t += dt; this.tick(dt, this.t); this.dirty = true; } if (!this.dirty) return; this.dirty = false;
    const g = this.g, d = dpr(); g.setTransform(1, 0, 0, 1, 0, 0);
    if (!this.flat) {
      if (w > GW || h > GH) { GW = Math.max(GW, w); GH = Math.max(GH, h); gl.setSize(GW, GH, false); }
      const asp = w / h, H = Math.max(this.span, this.span * this.wide / asp) / 2, c = this.cam; c.left = -H * asp; c.right = H * asp; c.top = H; c.bottom = -H; const s = this.shift || [0, 0]; if (innerWidth > 900) { c.left -= s[0] * H * asp; c.right -= s[0] * H * asp; } c.top += s[1] * H; c.bottom += s[1] * H; c.updateProjectionMatrix();
      const [x, y, z] = this.look; c.position.set(x + Math.sin(this.az) * Math.cos(this.el) * 300, z + Math.sin(this.el) * 300, -y + Math.cos(this.az) * Math.cos(this.el) * 300); c.lookAt(x, z, -y); c.updateMatrixWorld();
      gl.setViewport(0, 0, w, h); gl.setScissor(0, 0, w, h); gl.setScissorTest(true); gl.clear(); gl.render(this.scene, c); g.clearRect(0, 0, w, h); g.drawImage(gl.domElement, 0, GH - h, w, h, 0, 0, w, h);
    }
    g.setTransform(d, 0, 0, d, 0, 0); if (this.over) this.over(g, this.cv.clientWidth, this.cv.clientHeight);
  }
}
const txt = (g, s, x, y, o = {}) => { g.font = `${o.size || 15}px Questrial,"Century Gothic",sans-serif`; g.textAlign = o.align || 'left'; g.lineWidth = 4; g.strokeStyle = '#000'; g.lineJoin = 'round'; g.strokeText(s, x, y); g.fillStyle = o.fill || '#f2f2ef'; g.fillText(s, x, y); };
const dash = (g, x, y, w, h) => { g.setLineDash([7, 5]); g.lineWidth = 2; g.strokeStyle = '#fff'; g.strokeRect(x, y, w, h); g.setLineDash([]); };

/* ---------- shared 3D pieces ---------- */
const lamb = (c, o = 1) => new T3.MeshLambertMaterial({color: c, transparent: o < 1, opacity: o});
function city(S, {op = 1, tone = 0xd9dcdc, line = .35, leaf = .5} = {}) {
  const G = new T3.Group(), M = lamb(tone, op), L = new T3.LineBasicMaterial({color: op < 1 ? 0xffffff : 0x55595a, transparent: true, opacity: line});
  S.buildings.forEach(b => { const g = new T3.ExtrudeGeometry(new T3.Shape(b.p.map(p => new T3.Vector2(...p))), {depth: b.h, bevelEnabled: false}); g.rotateX(-Math.PI / 2); G.add(new T3.Mesh(g, M), new T3.LineSegments(new T3.EdgesGeometry(g, 30), L)); });
  G.add(trees(S.trees, TL, leaf)); return G;
}
function trees(T, c = TL, op = 1) { const G = new T3.Group(); if (!T.length) return G; const m = new T3.InstancedMesh(new T3.IcosahedronGeometry(1, 2), lamb(c, op), T.length), s = new T3.InstancedMesh(new T3.CylinderGeometry(.16, .16, 1, 5), lamb(0x8b9092), T.length), M = new T3.Matrix4();
  T.forEach((t, i) => { const r = Math.min(t[3], t[2] * .45); M.makeScale(t[3], r, t[3]).setPosition(t[0], t[2] - r, -t[1]); m.setMatrixAt(i, M); M.makeScale(1, t[2] - r, 1).setPosition(t[0], (t[2] - r) / 2, -t[1]); s.setMatrixAt(i, M); }); G.add(m, s); return G; }
function lines(cap, color, op) { const g = new T3.BufferGeometry(); g.setAttribute('position', new T3.BufferAttribute(new Float32Array(cap * 6), 3)); const l = new T3.LineSegments(g, new T3.LineBasicMaterial({color, transparent: true, opacity: op, depthWrite: false})); l.frustumCulled = false; l.put = a => { const p = g.attributes.position; a.forEach((e, i) => { p.setXYZ(2 * i, e[0], e[2], -e[1]); p.setXYZ(2 * i + 1, e[3], e[5], -e[4]); }); p.needsUpdate = true; g.setDrawRange(0, a.length * 2); }; return l; }
function dots(cap, color, size, vc) { const g = new T3.BufferGeometry(); g.setAttribute('position', new T3.BufferAttribute(new Float32Array(cap * 3), 3)); if (vc) g.setAttribute('color', new T3.BufferAttribute(new Float32Array(cap * 3), 3)); const p = new T3.Points(g, new T3.PointsMaterial({color: vc ? 0xffffff : color, size: size * dpr(), sizeAttenuation: false, vertexColors: !!vc, transparent: true, depthWrite: false})); p.frustumCulled = false; p.set = (i, x, y, z) => { g.attributes.position.setXYZ(i, x, z, -y); g.attributes.position.needsUpdate = true; }; p.tint = (i, c) => { g.attributes.color.setXYZ(i, c[0] / 255, c[1] / 255, c[2] / 255); g.attributes.color.needsUpdate = true; }; p.count = k => g.setDrawRange(0, k); return p; }
const plate = (z, o = .35, half = 40) => { const l = lines(4, 0xffffff, o), h = half; l.put([[-h, -h, z, h, -h, z], [h, -h, z, h, h, z], [h, h, z, -h, h, z], [-h, h, z, -h, -h, z]]); return l; };
const sheet = (cv, z = .15, half = 40) => { const t = new T3.CanvasTexture(cv); t.minFilter = T3.LinearFilter; t.generateMipmaps = false; const m = new T3.Mesh(new T3.PlaneGeometry(2 * half, 2 * half), new T3.MeshBasicMaterial({map: t, transparent: true})); m.rotation.x = -Math.PI / 2; m.position.y = z; m.tex = t; return m; };
const M4 = new T3.Matrix4();
const cubes = N => { const m = new T3.InstancedMesh(new T3.BoxGeometry(1, 1, 1), new T3.MeshLambertMaterial({color: 0xffffff}), N); m.frustumCulled = false; m.put = (i, x, y, z, a, b, h, c) => { M4.makeScale(a, h, b).setPosition(x, z + h / 2, -y); m.setMatrixAt(i, M4); if (c) m.setColorAt(i, col(c)); }; m.done = () => { m.instanceMatrix.needsUpdate = true; if (m.instanceColor) m.instanceColor.needsUpdate = true; }; return m; };
const plan = (g, w, S, half, stroke, fill) => { const k = w / 2 / half; g.lineWidth = 1; g.strokeStyle = stroke; g.fillStyle = fill || 'transparent'; S.buildings.forEach(b => { g.beginPath(); b.p.forEach((p, i) => g[i ? 'lineTo' : 'moveTo']((p[0] + half) * k, (half - p[1]) * k)); g.closePath(); if (fill) g.fill(); g.stroke(); }); };
const flat = (cv, fn) => { const go = () => { fit(cv); const g = cv.getContext('2d'), d = dpr(); g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, cv.clientWidth, cv.clientHeight); fn(g, cv.clientWidth, cv.clientHeight); }; const ro = new ResizeObserver(go); ro.observe(cv); return go; };
const slider = (id, out, fmt, fn) => { const e = $(id), go = () => { if (out) $(out).textContent = fmt(+e.value); fn(+e.value); }; e.addEventListener('input', go); return go; };
const pick = (id, fn) => $(id).addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; $(id).querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x === b)); fn(b); });

/* ---------- opening: the region ---------- */
{ const A = R.atlas, c = dec(A.cells, Uint16Array), k = dec(A.cnt, Uint16Array), N = k.length, W = 75, H = 128;
  const X = u => (u - .5) * W, Y = v => (v - .5) * H;
  const v = new View('atlas', {az: -.95, el: .62, span: 88, wide: 1.2, look: [2, 6, 0], shift: [.34, .06]});
  const b = cubes(N); for (let i = 0; i < N; i++) { const q = Math.min(1, k[i] / 60), g = 50 + 130 * Math.sqrt(q); b.put(i, X(c[2 * i] / A.w), Y(c[2 * i + 1] / A.h), 0, .24, .24, .08 + q * 1.1, [g, g, g + 3]); } b.done(); v.scene.add(b);
  const lo = 34, hi = 52, s = cubes(300), grow = p => { A.sites.forEach((q, i) => { const u = (q[2] - lo) / (hi - lo), e = Math.max(.02, Math.min(1, p * 2.2 - q[1] * 1.2)); s.put(i, X(q[0]), Y(q[1]), 0, .55, .55, (1.2 + Math.max(0, u) * 15) * (1 - (1 - e) ** 3), HEAT(.18 + .82 * u)); }); s.done(); };
  v.scene.add(s); grow(moving ? 0 : 1); let done = !moving;
  v.tick = (dt, t) => { if (!done) { const p = Math.min(1, t / 2.6); grow(p); done = p === 1; } if (!v.held) v.az = -.95 + Math.sin(t * .07) * .22; };
  const LL = (lon, lat) => [X((lon - 120.55) / .75), Y((lat - 23.95) / 1.15)];
  v.over = (g, w) => { [['Taichung', 120.68, 24.14], ['Miaoli', 120.82, 24.56], ['Hsinchu', 120.97, 24.80], ['Taoyuan', 121.30, 24.99]].forEach(([s, a, b]) => { const p = v.px(...LL(a, b), 0); if (w > 700) txt(g, s, p[0], p[1] + 26, {size: 15, align: 'center'}); }); if (w > 900) { txt(g, 'Column: simulated heat index at 14:00, site mean', w - 24, 92, {align: 'right', size: 14}); const r = g.createLinearGradient(w - 254, 0, w - 64, 0); [0, .25, .5, .75, 1].forEach(t => r.addColorStop(t, css(HEAT(.18 + .82 * t)))); g.fillStyle = r; g.fillRect(w - 254, 106, 190, 8); txt(g, lo + '', w - 262, 115, {align: 'right', size: 14}); txt(g, hi + ' °C', w - 24, 115, {align: 'right', size: 14}); } }; }

/* ---------- 01 graph ---------- */
const relInfo = [['contiguity', 'Neighbours', 'Each point of open ground to its eight nearest'], ['convective', 'Wind', 'The neighbours that lie along the wind'], ['shadow', 'Shade', 'A building to every point it shades now'], ['veg_et', 'Canopy', 'A tree to the ground beneath it'], ['semantic', 'Form', 'Every building and tree to every other']];
{ const v = new View('v1', {az: -.62, el: .5, span: 184, wide: 1.0, look: [0, 0, 50]}), on = {contiguity: 1, convective: 1, shadow: 1, veg_et: 1, semantic: 1};
  let h = 8, L = 48; const c = city(S, {op: .3, tone: 0xaeb4b5, line: .42, leaf: .4}); v.scene.add(c, plate(0, .4));
  const G = new T3.Group(), O = new T3.Group(); v.scene.add(G, O);
  const kn = lines(S.E.length, 0xffffff, .13); kn.put(S.E.map(([a, b]) => [S.P[2 * a], S.P[2 * a + 1], 0, S.P[2 * b], S.P[2 * b + 1], 0])); const cv = lines(S.E.length, 0xffffff, .3), nd = dots(n, 0xffffff, 6, true); for (let i = 0; i < n; i++) nd.set(i, S.P[2 * i], S.P[2 * i + 1], 0); G.add(plate(0, .5), kn, cv, nd);
  const ob = Object.values(S.obj), se = lines(ob.length ** 2 / 2, YEL, .09), sp = []; ob.forEach((a, i) => ob.slice(i + 1).forEach(b => sp.push([a.x, a.y, 0, b.x, b.y, 0]))); se.put(sp); const on1 = dots(ob.length, YEL, 9, true); ob.forEach((o, i) => { on1.set(i, o.x, o.y, 0); on1.tint(i, o.b ? [232, 190, 50] : [53, 214, 208]); }); O.add(se, on1);
  const sh = lines(n, YEL, .8), ve = lines(n, TL, .8), up = lines(ob.length, 0xffffff, .2); v.scene.add(sh, ve, up);
  const run = dots(260, 0xffffff, 5), rs = Array.from({length: 260}, (_, i) => [i / 260, i]); v.scene.add(run); let act = [];
  const upd = () => { G.position.y = L; O.position.y = 2 * L; kn.visible = on.contiguity; se.visible = on.semantic; cv.visible = on.convective; cv.put(windE(h).map(([a, b]) => [S.P[2 * a], S.P[2 * a + 1], .1, S.P[2 * b], S.P[2 * b + 1], .1])); act = [];
    [[sh, 'shadow', S.sh, 0], [ve, 'veg_et', S.ve, S.nb]].forEach(([l, r, src, off]) => { const e = []; if (on[r]) src[h].forEach((s, i) => { const o = s >= 0 && S.obj[s + off]; if (o) e.push([o.x, o.y, 2 * L, S.P[2 * i], S.P[2 * i + 1], L]); }); l.put(e); act.push(...e); });
    up.put(ob.map(o => [o.x, o.y, o.b ? o.b.h : o.t[2], o.x, o.y, 2 * L])); up.visible = L > 5; S.U[h].forEach((u, i) => nd.tint(i, HEAT(.2 + .8 * (u - ULO) / (UHI - ULO)))); run.count(0); v.dirty = true; };
  v.tick = (dt, t) => { if (!v.held) v.az = -.62 + Math.sin(t * .09) * .16; const m = act.length ? 260 : 0; run.count(m); if (m) rs.forEach((r, i) => { r[0] += dt * .45; if (r[0] > 1) { r[0] = 0; r[1] = Math.random() * act.length | 0; } const e = act[r[1] % act.length], f = r[0]; run.set(i, e[0] + (e[3] - e[0]) * f, e[1] + (e[4] - e[1]) * f, e[2] + (e[5] - e[2]) * f); }); };
  v.over = (g, w, H) => { const s = w < 600 ? 13 : 16; [[2 * L, 'Buildings and trees', S.nobj + ' nodes'], [L, 'Open ground', n + ' nodes, coloured by predicted heat'], [0, 'The site', '80 × 80 m of real footprints']].forEach(([z, a, b], i) => { if (L < 14 && i < 2) return; const y = v.px(0, 0, z)[1]; txt(g, a, 4, y - 4, {size: s + 3}); if (w > 760) txt(g, b, 4, y + 17, {size: 14, fill: '#a9acad'}); }); };
  const cards = relInfo.map(([r, a, b]) => { const e = document.createElement('button'); e.type = 'button'; e.setAttribute('aria-pressed', true); e.innerHTML = `<canvas></canvas><b>${a}</b><span class="c"></span><span>${b}</span>`; $('rels').append(e); e.onclick = () => { on[r] = !on[r]; e.setAttribute('aria-pressed', !!on[r]); upd(); };
    const go = flat(e.firstChild, (g, w) => { const H = r === 'semantic' ? 62 : 44, k = w / 2 / H, q = (x, y) => [(x + H) * k, (H - y) * k]; plan(g, w, S, H, '#4a4e50'); const seg = (x, y, X, Y) => { g.moveTo(...q(x, y)); g.lineTo(...q(X, Y)); }; g.beginPath(); g.lineWidth = r === 'semantic' ? .4 : 1; g.strokeStyle = {shadow: YEL, semantic: YEL, veg_et: '#35d6d0'}[r] || '#fff'; g.globalAlpha = r === 'semantic' ? .12 : .8;
      if (r === 'contiguity') S.E.forEach(([a, b]) => seg(S.P[2 * a], S.P[2 * a + 1], S.P[2 * b], S.P[2 * b + 1])); if (r === 'convective') windE(h).forEach(([a, b]) => seg(S.P[2 * a], S.P[2 * a + 1], S.P[2 * b], S.P[2 * b + 1])); if (r === 'semantic') sp.forEach(e => seg(e[0], e[1], e[3], e[4])); if (r === 'shadow' || r === 'veg_et') (r === 'shadow' ? S.sh : S.ve)[h].forEach((s, i) => { const o = s >= 0 && S.obj[s + (r === 'shadow' ? 0 : S.nb)]; if (o) seg(o.x, o.y, S.P[2 * i], S.P[2 * i + 1]); }); g.stroke(); g.globalAlpha = 1; });
    return () => { const c = S.counts[r]; e.querySelector('.c').textContent = (Array.isArray(c) ? c[h] : c).toLocaleString('en') + ' edges'; go(); }; });
  slider('h1', 'o1', hh, x => { h = x; upd(); cards.forEach(f => f()); })(); slider('lift', 0, 0, x => { L = x * .68; v.look[2] = 6 + L; upd(); })(); }

/* ---------- 02 features ---------- */
{ const F = S.feat, two = k => { const a = f2(F[k]); return a.length > n ? rows(a, n) : Array(11).fill(a); }, ts = rows(f2(F.ts).map(v => v * R.ts_scale[1] + R.ts_scale[0]), n);
  const L = [['Nearest building height', two('building_height'), 'm'], ['Nearest tree height', two('tree_height'), 'm'], ['Sky view', two('svf'), ''], ['Shade', two('in_shadow'), ''], ['Radiant temperature', two('mrt'), '°C'], ['Surface temperature', ts, '°C'], ['Air temperature', two('ta'), '°C'], ['Humidity', two('rh'), '%'], ['Wind speed', two('va'), 'm/s'], ['Predicted heat index', S.U, '°C']];
  const even = L.map(([, d]) => d.every(r => { const e = ext(r); return e[1] - e[0] < 1e-3; })), sh2 = (i, u) => i === 9 ? HEAT(.1 + .9 * u) : TEAL(even[i] ? .1 + .28 * u : .12 + .88 * u); const rg = L.map(([, d]) => { let a = 1e9, b = -1e9; d.forEach(r => { const e = ext(r); a = Math.min(a, e[0]); b = Math.max(b, e[1]); }); return [a, b === a ? a + 1 : b]; });
  const v = new View('v2', {az: -.7, el: .42, span: 215, wide: .82, look: [0, 0, 88]}); let h = 6, x = 1, hot = -1; v.scene.add(city(S, {op: .55, tone: 0xaeb4b5}), plate(0));
  const m = cubes(n * 10), pl = L.map(() => plate(0, .28)), pin = lines(1, 0xffffff, 1); v.scene.add(m, pin, ...pl); const z = i => 6 + (x * 17.5) * (i + 1) + (i === 9 ? x * 8 : 0);
  const upd = () => { L.forEach(([, d], i) => { pl[i].position.y = z(i); for (let j = 0; j < n; j++) { const u = (d[h][j] - rg[i][0]) / (rg[i][1] - rg[i][0]), big = j === hot; m.put(i * n + j, S.P[2 * j], S.P[2 * j + 1], z(i), big ? 5 : 3.5, big ? 5 : 3.5, big ? 2.5 : .5, big ? [255, 255, 255] : sh2(i, u)); } }); m.done(); pin.visible = hot >= 0; if (hot >= 0) pin.put([[S.P[2 * hot], S.P[2 * hot + 1], 0, S.P[2 * hot], S.P[2 * hot + 1], z(9) + 8]]); v.dirty = true; };
  v.tick = (dt, t) => { if (!v.held) v.az = -.7 + Math.sin(t * .08) * .12; };
  v.over = (g, w) => { if (x < .35) return; const s = w < 600 ? 13 : 15; L.forEach(([a], i) => { const c = [[-40, -40], [40, -40], [40, 40], [-40, 40]].map(p => v.px(...p, z(i))).sort((a, b) => b[0] - a[0])[0]; txt(g, a, Math.min(c[0] + 10, w - 4), c[1] + 5, {size: s, align: c[0] + 160 > w ? 'right' : 'left', fill: i === 9 ? '#fac228' : '#f2f2ef'}); }); };
  let ord = []; const cv = $('matrix'), go = flat(cv, (g, w, H) => { const r = H / 10; ord = [...Array(n).keys()].sort((a, b) => S.U[h][a] - S.U[h][b]); [...L.keys()].reverse().forEach((i, y) => { ord.forEach((j, q) => { const u = (L[i][1][h][j] - rg[i][0]) / (rg[i][1] - rg[i][0]); g.fillStyle = css(sh2(i, u)); g.fillRect(q / n * w, y * r + 17, w / n + .6, r - 19); }); g.font = '13px Questrial,sans-serif'; g.fillStyle = '#d6d8d8'; g.fillText(L[i][0], 0, y * r + 13); }); if (hot >= 0) { g.fillStyle = '#fff'; g.fillRect(ord.indexOf(hot) / n * w - 1, 0, 2, H); } });
  const read = () => { $('mread').textContent = hot < 0 ? '' : L.map(([a, d, u]) => `${a} ${a === 'Shade' ? (d[h][hot] ? 'yes' : 'no') : d[h][hot].toFixed(u === '%' ? 0 : a === 'Sky view' ? 2 : 1) + (u && u !== '%' ? ' ' : '') + u}`).join(', ') + '.'; };
  const set = j => { hot = j; upd(); go(); read(); }; cv.onpointermove = e => { const b = cv.getBoundingClientRect(); set(ord[Math.max(0, Math.min(n - 1, (e.clientX - b.left) / b.width * n | 0))]); }; cv.onpointerdown = cv.onpointermove; cv.onkeydown = e => { const d = {ArrowLeft: -1, ArrowRight: 1}[e.key]; if (d) { e.preventDefault(); set(ord[Math.max(0, Math.min(n - 1, ord.indexOf(hot) + d))]); } };
  slider('exp', 0, 0, q => { x = .02 + q / 100 * .98; v.look[2] = 10 + 78 * x; upd(); })(); slider('h2', 'o2', hh, q => { h = q; upd(); go(); read(); })(); set(ord[n - 1] ?? 0); }

/* ---------- 03 message passing ---------- */
{ const ra = dec(S.reach_air, Uint16Array), tg = S.target, tot = ra.reduce((a, b) => a + b, 0) / 60000 + S.reach_obj.reduce((a, b) => a + b, 0), hop = new Int8Array(n).fill(-1); hop[tg] = 0;
  const inn = Array.from({length: n}, () => []); S.E.forEach(([a, b]) => inn[b].push(a)); for (let k = 0; k < 3; k++) for (let i = 0; i < n; i++) if (hop[i] === k) inn[i].forEach(j => { if (hop[j] < 0) hop[j] = k + 1; });
  const share = [0, 1, 2, 3].map(k => ra.reduce((s, v, i) => s + (hop[i] === k ? v : 0), 0) / 60000 / tot), sobj = S.reach_obj.reduce((a, b) => a + b, 0) / tot;
  const v = new View('v3', {az: -.5, el: .5, span: 56, wide: 1.1, look: [S.P[2 * tg], S.P[2 * tg + 1], 9]}); v.scene.add(city(S, {op: .1, tone: 0x9aa0a2, line: .28, leaf: .13}), plate(0, .4));
  const all = lines(S.E.length, 0xffffff, .13); all.put(S.E.map(([a, b]) => [S.P[2 * a], S.P[2 * a + 1], .3, S.P[2 * b], S.P[2 * b + 1], .3])); v.scene.add(all);
  const E = [1, 2, 3].map(k => S.E.filter(([a, b]) => hop[a] === k && hop[b] === k - 1)), LN = [[0xffffff, .75], [0x8ff5f0, .5], [0x35d6d0, .42]].map(([c, o]) => lines(S.E.length * 6, c, o)); const top = i => .8 + Math.sqrt(ra[i] / 60000) * 30, arc = ([a, b], q) => [S.P[2 * a] + (S.P[2 * b] - S.P[2 * a]) * q, S.P[2 * a + 1] + (S.P[2 * b + 1] - S.P[2 * a + 1]) * q, top(a) + (top(b) - top(a)) * q + Math.sin(q * Math.PI) * 2.2];
  E.forEach((e, k) => LN[k].put(e.flatMap(p => [0, 1, 2, 3, 4, 5].map(j => [...arc(p, j / 6), ...arc(p, (j + 1) / 6)])))); v.scene.add(...LN);
  const c = cubes(n), run = dots(1400, 0xffffff, 6); run.material.depthTest = false; run.renderOrder = 9; v.scene.add(c, run); let r = 3, ph = 9;
  const upd = () => { LN.forEach((l, k) => l.visible = k < r); for (let i = 0; i < n; i++) { const q = Math.sqrt(ra[i] / 60000), inr = hop[i] >= 0 && hop[i] <= r, wave = hop[i] >= 0 ? Math.max(0, 1 - Math.abs(ph - (r - hop[i])) * 1.6) : 0; c.put(i, S.P[2 * i], S.P[2 * i + 1], .3, i === tg ? 1.7 : 1.1, i === tg ? 1.7 : 1.1, inr ? .5 + q * 30 : .2, i === tg ? [250, 194, 40] : inr ? TEAL(.4 + .6 * Math.max(q, wave * .9)) : [70, 74, 76]); } c.done(); v.dirty = true; };
  v.tick = (dt, t) => { if (!v.held) v.az = -.5 + Math.sin(t * .1) * .18; ph = (t * .75) % (r + .9); const k = Math.floor(ph), f = ph - k, e = k < r ? E[r - 1 - k] : [], m = Math.min(1400, e.length * 4); run.count(m); for (let i = 0; i < m; i++) { const q = Math.max(0, Math.min(1, f * 1.3 - (i % 4) * .09)); run.set(i, ...arc(e[i >> 2], q * q * (3 - 2 * q))); } upd(); };
  v.over = (g, w) => { const p = v.px(S.P[2 * tg], S.P[2 * tg + 1], 31); txt(g, 'The spot being predicted', p[0] + 10, p[1] - 6, {size: w < 600 ? 14 : 17}); };
  const pc = q => (q * 100).toFixed(q < .01 ? 1 : 0) + '%'; run.count(0);
  const say = () => { $('reach').textContent = `Of all the influence on this spot, ${pc(share[0])} is its own data, ${pc(share[1])} comes from one step away, ${pc(share[2])} from two and ${pc(share[3])} from three. Buildings and trees send the other ${pc(sobj)} directly.`; };
  pick('rounds', b => { r = +b.dataset.r; ph = 9; v.t = 0; upd(); }); upd(); say();
  S.layers.forEach((s, k) => { const d = document.createElement('div'); d.innerHTML = `<canvas role="img" aria-label="Node states after ${k} rounds"></canvas><p>${k ? k + (k > 1 ? ' rounds' : ' round') : 'Before'}</p>`; $('layers').append(d); const a = dec(s, Uint8Array); flat(d.firstChild, (g, w) => { plan(g, w, S, 42, '#4a4e50'); const q = w / 84; for (let i = 0; i < n; i++) { g.fillStyle = css(TEAL(.1 + .9 * a[i] / 255)); g.fillRect((S.P[2 * i] + 40.2) * q, (40.2 - S.P[2 * i + 1]) * q, 3.5 * q, 3.5 * q); } }); });
  const K = R.knockout, nm = {contiguity: 'Neighbours', convective: 'Wind', semantic: 'Form', veg_et: 'Canopy', shadow: 'Shade'}; $('knock').innerHTML = Object.keys(nm).map(k => `<div><span>Without ${nm[k].toLowerCase()} edges</span><i style="--w:${K[k].RMSE / 2};--c:${k === 'contiguity' ? TL : '#8b9092'}">${K[k].RMSE.toFixed(2)} °C</i></div>`).join(''); }

/* paths along wind edges */
{ const v = new View('v4', {flat: true}); let h = 6; const nx = windE(h).reduce((o, [a, b]) => ((o[a] ||= []).push(b), o), {}), W = Array.from({length: 900}, () => ({a: Math.random() * n | 0, f: Math.random()})), seed = w => { w.a = Math.random() * n | 0; w.f = 0; w.b = null; w.tr = []; }; W.forEach(seed);
  const step = dt => W.forEach(w => { if (w.b == null) { const o = nx[w.a]; if (!o || Math.random() < .03) return seed(w); w.b = o[Math.random() * o.length | 0]; } w.f += dt * 2.4; const f = Math.min(1, w.f); w.tr.push([S.P[2 * w.a] + (S.P[2 * w.b] - S.P[2 * w.a]) * f, S.P[2 * w.a + 1] + (S.P[2 * w.b + 1] - S.P[2 * w.a + 1]) * f, S.U[h][w.a]]); if (w.tr.length > 60) w.tr.shift(); if (w.f >= 1) { w.a = w.b; w.b = null; w.f = 0; } });
  for (let i = 0; i < 90; i++) step(.03); const e = ext(S.U[h]);
  v.tick = dt => step(Math.min(dt, .05)); v.over = (g, w, H) => { g.clearRect(0, 0, w, H); const s = Math.min(w, H); g.save(); g.translate((w - s) / 2, (H - s) / 2); plan(g, s, S, 42, '#5a5f61', '#161819'); const k = s / 84; g.lineCap = 'round'; g.lineWidth = 1.6; W.forEach(p => { const L = p.tr.length; for (let i = 6; i < L; i += 6) { const a = p.tr[i - 6], b = p.tr[i]; g.globalAlpha = i / L; g.strokeStyle = css(HEAT(.3 + .7 * (b[2] - e[0]) / (e[1] - e[0]))); g.beginPath(); g.moveTo((a[0] + 42) * k, (42 - a[1]) * k); g.lineTo((b[0] + 42) * k, (42 - b[1]) * k); g.stroke(); } }); g.restore(); g.globalAlpha = 1; }; }

/* latent space */
{ const A = R.latent, N = A.n, X = dec(A.xyz, Int16Array), C = dec(A.cluster, Uint8Array), V = {utci: f2(A.utci), svf: f2(A.svf), shade: f2(A.shade)}, v = new View('v5', {az: .5, el: .35, span: 54, wide: 1, look: [0, 0, 0]}), p = dots(N, 0xffffff, 3.4, true); let k = 'utci', fam = -1; const q = 36 / 32000;
  const cen = A.clusters.map(() => [0, 0, 0, 0]); for (let i = 0; i < N; i++) { p.set(i, X[3 * i] * q, X[3 * i + 1] * q, X[3 * i + 2] * q); const c = cen[C[i]]; for (let j = 0; j < 3; j++) c[j] += X[3 * i + j] * q; c[3]++; } cen.forEach(c => { for (let j = 0; j < 3; j++) c[j] /= c[3]; });
  { const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (let i = 0; i < N; i++) for (let j = 0; j < 3; j++) { const u = X[3 * i + j] * q; lo[j] = Math.min(lo[j], u); hi[j] = Math.max(hi[j], u); } v.look = lo.map((a, j) => (a + hi[j]) / 2); } const ax = lines(3, 0xffffff, .3); ax.put([[-26, 0, 0, 30, 0, 0], [0, -20, 0, 0, 20, 0], [0, 0, -18, 0, 0, 18]]); v.scene.add(p, ax);
  const lim = {utci: [34, 50], svf: [.2, 1], shade: [0, .6]}, upd = () => { const [a, b] = lim[k], r = k === 'utci' ? HEAT : TEAL; for (let i = 0; i < N; i++) p.tint(i, fam < 0 || C[i] === fam ? r(.16 + .84 * (V[k][i] - a) / (b - a)) : [38, 41, 43]); key($('latkey'), t => r(.16 + .84 * t), {utci: '34', svf: 'enclosed', shade: 'none'}[k], {utci: '50 °C', svf: 'open', shade: '60% of the day'}[k]); v.dirty = true; };
  v.tick = dt => { if (!v.held) v.az += dt * .12; }; v.over = (g, w) => { [[31, 0, 0, `Axis 1, ${(A.var[0] * 100).toFixed(0)}% of variance`], [0, 21, 0, `Axis 2, ${(A.var[1] * 100).toFixed(0)}%`], [0, 0, 19, `Axis 3, ${(A.var[2] * 100).toFixed(0)}%`]].forEach(([x, y, z, s]) => { const p = v.px(x, y, z); txt(g, s, Math.max(4, Math.min(w - 4, p[0])), p[1], {size: 14, fill: '#a9acad', align: p[0] > w * .6 ? 'right' : 'left'}); }); if (fam >= 0) { const c = v.px(...cen[fam]); dash(g, c[0] - 46, c[1] - 46, 92, 92); } };
  pick('lat', b => { k = b.dataset.k; upd(); }); upd();
  $('fam').innerHTML = A.clusters.map((c, i) => `<button type="button" aria-pressed="false"><b>${c.utci.toFixed(1)} °C</b>${(c.svf * 100).toFixed(0)}% open sky<br>${c.building_height.toFixed(0)} m buildings near<br>${c.tree_height.toFixed(1)} m trees near<br>${c.scenes} sites</button>`).join('');
  $('fam').onclick = e => { const b = e.target.closest('button'); if (!b) return; const i = [...$('fam').children].indexOf(b); fam = fam === i ? -1 : i; [...$('fam').children].forEach((x, j) => x.setAttribute('aria-pressed', j === fam)); upd(); }; }

/* ---------- 04 field ---------- */
const SF = field(S.P);
{ const v = new View('v6', {az: -.55, el: .62, span: 108, wide: 1.2, look: [0, 0, 8]}); let h = 6, mode = 'field', th = 80, cut = 6; const buf = document.createElement('canvas'), full = new T3.Group(), ghost = city(S, {op: .12, tone: 0x9aa0a2, line: .28, leaf: .1}), nt = new T3.Group();
  full.add(city(S, {tone: 0xf1f3f3, leaf: .62})); SF.paint(S.U[h], ULO, UHI, HEAT, buf); const sh = sheet(buf), ln = lines(1, 0xffffff, 1); v.scene.add(full, ghost, sh, ln, plate(0, .3)); const V = cubes(n * 11), hz = 6.4; nt.add(V); for (let t = 0; t <= 10; t += 2) nt.add(plate(t * hz, .16)); v.scene.add(nt);
  const thv = () => ULO + th / 100 * (UHI - ULO);
  const upd = () => { const f = mode === 'field'; full.visible = sh.visible = ln.visible = f; nt.visible = ghost.visible = !f; $('lh6').hidden = !f; $('lth').hidden = f; v.span = f ? 108 : 132; v.look[2] = f ? 8 : 34;
    if (f) { SF.paint(S.U[h], ULO, UHI, HEAT, buf); sh.tex.needsUpdate = true; ln.put([[-46, cut, .4, 46, cut, .4]]); } else { const q = thv(); $('oth').textContent = q.toFixed(1) + ' °C'; for (let t = 0; t < 11; t++) for (let i = 0; i < n; i++) { const u = S.U[t][i], on = u >= q; V.put(t * n + i, S.P[2 * i], S.P[2 * i + 1], t * hz, on ? 3.8 : .45, on ? 3.8 : .45, on ? hz - .7 : .45, HEAT((u - ULO) / (UHI - ULO))); } V.done(); } v.dirty = true; };
  let clock = 0, user = false; v.tick = (dt, t) => { if (!v.held) v.az = -.55 + Math.sin(t * .08) * .2; if (mode === 'field' && !user && (clock += dt) > 1.6) { clock = 0; h = (h + 1) % 11; $('h6').value = h; $('o6').textContent = hh(h); upd(); } };
  v.over = (g, w) => { if (mode === 'volume') { [0, 2, 4, 6, 8, 10].forEach(t => { const p = v.px(44, -40, t * hz + 2); txt(g, hh(t), Math.min(w - 44, p[0]), p[1], {size: 14}); }); } else { const c = S.U[h], i = c.indexOf(Math.max(...c)), j = c.indexOf(Math.min(...c)); [[i, 'Hottest'], [j, 'Coolest']].forEach(([k, s], m) => { const p = v.px(S.P[2 * k], S.P[2 * k + 1], .5), up = m ? 50 : 96; g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.setLineDash([2, 4]); g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(p[0], p[1] - up); g.stroke(); g.setLineDash([]); dash(g, p[0] - 9, p[1] - 7, 18, 14); txt(g, `${s} ${c[k].toFixed(1)} °C`, p[0], p[1] - up - 8, {size: w < 600 ? 14 : 17, align: 'center'}); }); } };
  key($('fkey'), HEAT, ULO, UHI + ' °C'); pick('fmode', b => { mode = b.dataset.m; upd(); }); $('h6').addEventListener('input', () => user = true);
  const sec = flat($('section'), (g, w, H) => { const L = w < 600 ? 44 : 64, W = w - L - 4, X = x => L + (x + 40) / 80 * W, st = Math.max(13, H * .034), base = H - st * 11 - 12, top = Math.max(60, ...S.buildings.map(b => b.h)), k = Math.min(W / 80, (base - 14) / top), r = Math.max(0, Math.min(SF.G - 1, Math.round((40 - cut) / 80 * SF.G - .5)));
    const box = (a, b, z, f, s) => { a = Math.max(-40, a); b = Math.min(40, b); if (b <= a) return; g.fillStyle = f; g.fillRect(X(a), base - z * k, X(b) - X(a), z * k); if (s) { g.strokeStyle = s; g.strokeRect(X(a), base - z * k, X(b) - X(a), z * k); } };
    S.buildings.filter(b => b.c[1] > cut).sort((a, b) => b.c[1] - a.c[1]).forEach(b => { const e = ext(b.p.map(p => p[0])), d = Math.min(1, (b.c[1] - cut) / 90), q = 62 - 38 * d; box(e[0], e[1], b.h, `rgb(${q},${q + 3},${q + 4})`, '#000'); });
    S.trees.filter(t => Math.abs(t[1] - cut) < 7).forEach(t => { const x = X(t[0]), rr = Math.min(t[3], t[2] * .45) * k; g.strokeStyle = '#8b9092'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(x, base); g.lineTo(x, base - t[2] * k + rr); g.stroke(); g.fillStyle = TL; g.beginPath(); g.ellipse(x, base - t[2] * k + rr, t[3] * k, rr, 0, 0, 7); g.fill(); });
    S.buildings.forEach(b => { const xs = []; b.p.forEach((p, i) => { const q = b.p[(i + 1) % b.p.length]; if ((p[1] > cut) !== (q[1] > cut)) xs.push(p[0] + (cut - p[1]) / (q[1] - p[1]) * (q[0] - p[0])); }); xs.sort((a, b) => a - b); for (let i = 0; i + 1 < xs.length; i += 2) box(xs[i], xs[i + 1], b.h, '#f1f3f3', '#000'); });
    for (let t = 0; t < 11; t++) { const y = base + 8 + t * st; for (let c = 0; c < SF.G; c++) { const u = SF.at(S.U[t], r, c); g.fillStyle = u === u ? css(HEAT((u - ULO) / (UHI - ULO))) : '#17191a'; g.fillRect(L + c / SF.G * W, y, W / SF.G + .6, st - 2); } if (t % 2 === 0) txt(g, hh(t), L - 8, y + st - 4, {size: 13, align: 'right', fill: '#c9cccc'}); }
    g.fillStyle = '#fff'; g.fillRect(L, base, W, 2); txt(g, '1.5 m', L - 8, base + 2, {size: 13, align: 'right', fill: '#a9acad'}); });
  slider('th', 0, 0, x => { th = x; upd(); }); slider('cut', 0, 0, x => { cut = x; sec(); upd(); })(); slider('h6', 'o6', hh, x => { h = x; upd(); })(); }

/* ---------- 05 validation ---------- */
{ const A = R.density, c = dec(A.c, Uint32Array), mx = Math.log1p(Math.max(...c)), cv = $('dens'), st = (A.hi - A.lo) / A.n, pad = 46;
  flat(cv, (g, w) => { const W = w - pad - 6, k = W / A.n; for (let i = 0; i < A.n; i++) for (let j = 0; j < A.n; j++) { const q = c[i * A.n + j]; if (q) { g.fillStyle = css(TEAL(.15 + .85 * Math.log1p(q) / mx)); g.fillRect(pad + i * k, 6 + W - (j + 1) * k, k - .6, k - .6); } } const X = u => pad + (u - A.lo) / (A.hi - A.lo) * W, Y = u => 6 + W - (u - A.lo) / (A.hi - A.lo) * W; g.strokeStyle = '#a9acad'; g.setLineDash([6, 4]); g.lineWidth = 1.5; g.beginPath(); g.moveTo(X(A.lo), Y(A.lo)); g.lineTo(X(A.hi), Y(A.hi)); g.stroke(); g.setLineDash([]); [30, 40, 50].forEach(u => { txt(g, u + '', X(u), W + 26, {size: 14, align: 'center', fill: '#c9cccc'}); txt(g, u + '', pad - 8, Y(u) + 5, {size: 14, align: 'right', fill: '#c9cccc'}); }); txt(g, 'Simulated, °C', w - 6, W + 44, {size: 14, align: 'right', fill: '#c9cccc'}); txt(g, 'Predicted, °C', pad + 8, 22, {size: 14, fill: '#c9cccc'}); txt(g, 'R² ' + R.eval.main.R2.toFixed(3), X(49), Y(29), {size: 26, align: 'center'}); });
  cv.onpointermove = e => { const b = cv.getBoundingClientRect(), k = (b.width - pad - 6) / A.n, i = Math.floor((e.clientX - b.left - pad) / k), j = Math.floor((6 + k * A.n - (e.clientY - b.top)) / k), q = i >= 0 && i < A.n && j >= 0 && j < A.n && c[i * A.n + j]; showTip(e, q && `Simulated ${(A.lo + i * st).toFixed(1)}, predicted ${(A.lo + j * st).toFixed(1)} °C\n${q.toLocaleString('en')} site-hours`); }; cv.onpointerleave = () => tip.hidden = true;
  const bars = (id, a, m, lab, name) => { $(id).innerHTML = a.map((v, i) => `<div data-t="${name(i)}">${lab ? v.toFixed(2) : ''}<i style="height:${v / m * 82}%"></i>${lab ? `<span>${lab(i)}</span>` : ''}</div>`).join(''); $(id).onpointermove = e => { const d = e.target.closest('[data-t]'); showTip(e, d && d.dataset.t); }; $(id).onpointerleave = () => tip.hidden = true; };
  bars('hourly', R.hourly.map(h => h.RMSE), 1.2, i => i + 8, i => `${hh(i)}: RMSE ${R.hourly[i].RMSE.toFixed(2)} °C, R² ${R.hourly[i].R2.toFixed(2)}`); bars('sites', R.scenes.map(s => s.rmse), 2.2, 0, i => { const s = R.scenes[i]; return `Site ${s.id}: RMSE ${s.rmse.toFixed(2)} °C, ${s.bldg} buildings, ${s.tree} trees`; });
  let h = 6; const re = TRIO.map((s, k) => { const F = field(s.P, 72), d = document.createElement('div'), lo = ext(s.Y.flatMap(a => ext(a))); d.innerHTML = `<h4>${['Near the best', 'The middle', 'The worst'][k]}: ${s.rmse.toFixed(2)} °C</h4><div class="maps">${['Simulated', 'Predicted', 'Error'].map(x => `<div><canvas role="img" aria-label="${x}"></canvas><p>${x}</p></div>`).join('')}</div>`; $('trio').append(d); const gs = [...d.querySelectorAll('canvas')].map((cv, m) => flat(cv, (g, w) => { const q = m === 2 ? s.U[h].map((u, i) => u - s.Y[h][i]) : m ? s.U[h] : s.Y[h], e = ext([...s.Y[h], ...s.U[h]]), t = m === 2 ? F.paint(q, -3, 3, DIV) : F.paint(q, ...e, HEAT); g.drawImage(t, 0, 0, w, w); plan(g, w, s, 40, '#000', '#e9ebeb'); })); return () => gs.forEach(f => f()); });
  slider('h5', 'o5', hh, x => { h = x; re.forEach(f => f()); })(); key($('ukey'), HEAT, 'cool', 'hot, scaled per site'); key($('ekey'), DIV, '−3', '+3 °C error');
  const B = [['Radiant temperature simulated', 0], ['This model', R.eval.main.RMSE, TL], ['Plain network, no graph', R.bench.mlp_sim_s0.RMSE], ['Radiant temperature estimated, as in a design tool', 0], ['This model, not retrained', R.eval.main_on_estimated_mrt.RMSE, RED], ['Graph model, retrained', 1.223, TL], ['Plain network, retrained', 1.221]]; $('bench').innerHTML = B.map(([a, v, c]) => v ? `<div><span>${a}</span><i style="--w:${v / 3.3};--c:${c || '#8b9092'}">${v.toFixed(2)} °C</i></div>` : `<p class="note" style="margin:10px 0 0">${a}</p>`).join('');
  $('tab').innerHTML = '<tr><th>Hour</th><th>R²</th><th>RMSE °C</th><th>MAE °C</th></tr>' + R.hourly.map((h, i) => `<tr><td>${hh(i)}</td><td>${h.R2.toFixed(3)}</td><td>${h.RMSE.toFixed(2)}</td><td>${h.MAE.toFixed(2)}</td></tr>`).join('') + `<tr><td>All</td><td>${R.eval.main.R2.toFixed(3)}</td><td>${R.eval.main.RMSE.toFixed(2)}</td><td>${R.eval.main.MAE.toFixed(2)}</td></tr>`; }

/* ---------- 06 design ---------- */
{ const W = D.sweep, FL = W.floors, TR = W.trees, LY = Object.keys(W.layouts), at = (l, f, t) => W.layouts[l].cells[f * TR.length + t], ref = at('Slabs', 0, 0), v = new View('v7', {az: -.6, el: .6, span: 104, wide: 1.15, look: [0, 0, 10]});
  const F = Object.fromEntries(LY.map(l => [l, field(f2(W.layouts[l].pos))])), day = (l, f, t) => { const c = at(l, f, t); return c.D ||= rows(f2(c.day), W.layouts[l].n); }; let l = 'Court', f = 2, t = 2, cur = 0; const buf = document.createElement('canvas'); buf.width = buf.height = 100; const sh = sheet(buf), bg = new T3.Group(), tg = new T3.Group(); v.scene.add(sh, bg, tg, plate(0, .4));
  const LO = 36, HI = 48, M = lamb(0xf1f3f3), E = new T3.LineBasicMaterial({color: 0x55595a});
  $('lay').innerHTML = LY.map(x => `<button type="button" data-l="${x}">${x}</button>`).join('');
  const build = () => { bg.clear(); W.layouts[l].rects.forEach(([x, y, w, d]) => { const g = new T3.BoxGeometry(w, 1, d), m = new T3.Mesh(g, M), e = new T3.LineSegments(new T3.EdgesGeometry(g), E), G = new T3.Group(); G.add(m, e); G.position.set(x + w / 2, 0, -(y + d / 2)); bg.add(G); }); };
  const rise = () => bg.children.forEach(g => { g.scale.y = Math.max(.5, cur); g.position.y = Math.max(.5, cur) / 2; });
  const sg = x => (x < -.004 ? '−' : x > .004 ? '+' : '') + Math.abs(x).toFixed(1);
  const upd = k => { if (k) build(); const c = at(l, f, t); if (!moving) cur = FL[f] * 4.5; rise(); tg.clear(); tg.add(trees(W.layouts[l].trees.slice(0, TR[t]).map(p => [p[0], p[1], 8, 3.2]))); F[l].paint(day(l, f, t)[3], LO, HI, HEAT, buf); sh.tex.needsUpdate = true; v.dirty = true;
    $('fl').value = f; $('tr').value = t; $('ofl').textContent = FL[f]; $('otr').textContent = TR[t]; $('lay').querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.l === l)); document.querySelectorAll('.cells button').forEach(b => b.setAttribute('aria-pressed', b.dataset.k === [l, f, t].join()));
    const d = c.est - ref.est, s = c.seeds.map((q, i) => q - ref.seeds[i]); $('delta').textContent = sg(d) + ' °C'; $('dnote').textContent = `Day-mean heat index against two-storey slabs without trees. Floor area ratio ${c.far.toFixed(2)}, canopy over ${(c.canopy * 100).toFixed(0)}% of the site.`; $('seeds').innerHTML = `Each of the three trained models: ${s.map(sg).join(', ')} °C<div>${s.map(q => `<i style="left:${Math.min(100, Math.max(0, (q + 7) / 8 * 100))}%"></i>`).join('')}<i class="z" style="left:87.5%"></i></div><span style="display:flex;justify-content:space-between"><span>−7</span><span>0 is the reference</span></span>`; };
  v.tick = (dt, q) => { if (!v.held) v.az = -.6 + Math.sin(q * .09) * .2; const g = FL[f] * 4.5; if (Math.abs(cur - g) > .02) { cur += (g - cur) * Math.min(1, dt * 5); rise(); } };
  key($('dkey'), HEAT, LO, HI + ' °C at 14:00'); $('lay').onclick = e => { const b = e.target.closest('button'); if (b) { l = b.dataset.l; cur = 0; upd(1); } }; $('fl').oninput = e => { f = +e.target.value; upd(); }; $('tr').oninput = e => { t = +e.target.value; upd(); };
  const lum = c => (c[0] * .299 + c[1] * .587 + c[2] * .114) > 125 ? '#000' : '#fff';
  $('space').innerHTML = LY.map(y => `<div><h4>${y}</h4><div class="cells"><span></span>${TR.map(q => `<span style="text-align:center">${q}</span>`).join('')}${[...FL.keys()].reverse().map(i => `<span>${FL[i]}</span>` + TR.map((q, j) => { const d = at(y, i, j).est - ref.est, c = TEAL(.12 + .8 * Math.min(1, -d / 3)); return `<button type="button" data-k="${[y, i, j]}" style="background:${css(c)};color:${lum(c)}" aria-label="${y}, ${FL[i]} storeys, ${q} trees: ${sg(d)} °C">${sg(d)}</button>`; }).join('')).join('')}</div><p>Storeys up, trees across</p></div>`).join('');
  $('space').onclick = e => { const b = e.target.closest('button'); if (!b) return; const [a, i, j] = b.dataset.k.split(','); if (a !== l) cur = 0; l = a; f = +i; t = +j; upd(1); $('v7').scrollIntoView({block: 'center', behavior: moving ? 'smooth' : 'auto'}); }; upd(1);

  const nm = {A: 'Along the street', B: 'Across the court', C: 'Diagonal'}, Q = D.nsga;
  $('evo').innerHTML = Object.entries(Q).map(([k, q]) => { const g = ext(q.front.map(p => p.g * 100)), a = ext(q.front.map(p => p.far)); return `<div class="evo"><span>${nm[k]}<br><span class="note">${q.front.length} designs<br>canopy ${g[0].toFixed(1)} to ${g[1].toFixed(1)}%<br>floor area ratio ${a[0].toFixed(1)} to ${a[1].toFixed(1)}</span></span><div>${q.front.map((_, i) => `<canvas data-r="${k}" data-i="${i}"></canvas>`).join('')}</div></div>`; }).join('');
  document.querySelectorAll('#evo canvas').forEach(cv => { const q = Q[cv.dataset.r], p = [...q.front].sort((a, b) => a.far - b.far)[cv.dataset.i]; flat(cv, (g, w) => { const k = w / 80; g.strokeStyle = '#4a4e50'; g.strokeRect(.5, .5, w - 1, w - 1); p.t.forEach(t => { g.fillStyle = TL; g.beginPath(); g.arc(t[0] * k, w - t[1] * k, t[2] * k, 0, 7); g.fill(); }); p.b.forEach(b => { g.save(); g.translate(b[0] * k, w - b[1] * k); g.rotate(-b[4] * Math.PI / 180); g.fillStyle = YEL; g.fillRect(-b[2] / 2 * k, -b[3] / 2 * k, b[2] * k, b[3] * k); g.restore(); }); g.setLineDash([3, 2]); g.strokeStyle = '#fff'; g.beginPath(); q.way.forEach((a, i) => g[i ? 'lineTo' : 'moveTo'](a[0] * k, w - a[1] * k)); g.stroke(); g.setLineDash([]); }); cv.onpointermove = e => showTip(e, `Heat index ${p.u.toFixed(2)} °C\nCanopy ${(p.g * 100).toFixed(1)}%, floor area ratio ${p.far.toFixed(2)}\nStoreys ${p.b.map(b => b[5]).join(' and ')}`); cv.onpointerleave = () => tip.hidden = true; });
  const gv = $('gen'), co = {A: TL, B: YEL, C: '#e8eaea'}; flat(gv, (g, w, H) => { const L = 44, Rr = 130, X = i => L + i / 49 * (w - L - Rr), Y = y => H - 34 - y / .05 * (H - 54); [0, .02, .04].forEach(y => { g.fillStyle = '#34383a'; g.fillRect(L, Y(y), w - L - Rr, 1); txt(g, y * 100 + '%', L - 8, Y(y) + 5, {size: 14, align: 'right', fill: '#c9cccc'}); }); [1, 25, 50].forEach(i => txt(g, i + '', X(i - 1), H - 10, {size: 14, align: 'center', fill: '#c9cccc'})); const e = Object.entries(Q).map(([k, q]) => { g.strokeStyle = co[k]; g.lineWidth = 2; g.lineJoin = 'round'; g.beginPath(); q.hist.forEach((r, i) => g[i ? 'lineTo' : 'moveTo'](X(i), Y(r[1]))); g.stroke(); return [Y(q.hist[49][1]), nm[k], co[k]]; }).sort((a, b) => a[0] - b[0]); let last = -99; e.forEach(([y, s, c]) => { y = Math.max(y, last + 18); last = y; g.fillStyle = c; g.fillRect(X(49) + 6, y - 4, 8, 8); txt(g, s, X(49) + 19, y + 5, {size: 13}); }); });
  gv.onpointermove = e => { const b = gv.getBoundingClientRect(), i = Math.round((e.clientX - b.left - 44) / (b.width - 174) * 49); showTip(e, i >= 0 && i < 50 && `Generation ${i + 1}\n` + Object.entries(Q).map(([k, q]) => `${nm[k]}: ${(q.hist[i][1] * 100).toFixed(1)}%`).join('\n')); }; gv.onpointerleave = () => tip.hidden = true; }

/* ---------- loop ---------- */
const mb = $('motion'), lab = () => { mb.textContent = moving ? 'Pause motion' : 'Play motion'; mb.setAttribute('aria-pressed', !moving); }; mb.onclick = () => { moving = !moving; lab(); }; lab();
addEventListener('resize', () => views.forEach(v => v.dirty = true));
let last = performance.now(); const loop = now => { const dt = Math.min(.05, (now - last) / 1000); last = now; for (const v of views) if (v.on) v.draw(dt); requestAnimationFrame(loop); }; requestAnimationFrame(loop);
window.showcase = {views, ready: true};
})();
