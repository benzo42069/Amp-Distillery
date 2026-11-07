import * as THREE from "./vendor/three.module.min.js";

/* ---------- data ---------- */

const params = new URLSearchParams(location.search);
let runName = params.get("run");
const $ = (id) => document.getElementById(id);

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status}`);
  return r.json();
}

function quality(e) {
  if (e == null || !isFinite(e)) return ["", ""];
  if (e < 0.01) return ["excellent", "Excellent"];
  if (e < 0.05) return ["close", "Very close"];
  if (e < 0.1) return ["near", "Close"];
  return ["rough", "Clearly different"];
}
const fmtEsr = (v) => (v == null ? "—" : v < 0.001 ? v.toExponential(1) : v.toFixed(4));
const fmtTime = (s) => (s == null ? "—" : s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`);

/* ---------- scene ---------- */

const W = 14;            // width of the excerpt in scene units
const AMP = 2;           // target peak height
const SPACING = 0.34;    // depth between snapshots
const MAX = 80;

const canvas = $("c");
// Transparent canvas: the Graphite backdrop (an Inkscape SVG behind the page) shows through.
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5)); // the monitor shares the GPU with training
renderer.setClearColor(0x000000, 0);
const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0x0a1016, 18, 44);
const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 200);

const FLOOR = -3.2;
const grid = new THREE.GridHelper(40, 40, 0x1f3a48, 0x111c24);
grid.position.set(0, FLOOR, -12);
scene.add(grid);

const world = new THREE.Group();
scene.add(world);

const GOOD = new THREE.Color(0x59d9a0), MID = new THREE.Color(0xffb547), BAD = new THREE.Color(0xff6b6b);
function esrColor(e) {
  const lo = Math.log10(0.005), hi = Math.log10(0.5);
  const t = Math.min(1, Math.max(0, (Math.log10(Math.max(e, 1e-6)) - lo) / (hi - lo)));
  return t < 0.5 ? new THREE.Color().lerpColors(GOOD, MID, t * 2) : new THREE.Color().lerpColors(MID, BAD, (t - 0.5) * 2);
}

let scale = 1;
const xs = (i, n) => (i / (n - 1) - 0.5) * W;
const clampY = (v) => Math.max(-AMP * 1.8, Math.min(AMP * 1.8, v));

function linePositions(values, z, yOff = 0, s = scale) {
  const p = new Float32Array(values.length * 3);
  for (let i = 0; i < values.length; i++) {
    p[i * 3] = xs(i, values.length);
    p[i * 3 + 1] = yOff + clampY(values[i] * s);
    p[i * 3 + 2] = z;
  }
  return p;
}

// WebGL draws lines one pixel wide, so the lines that matter are ribbons: a strip of
// triangles offset along the curve's normal, which keeps an even thickness on steep edges.
// Writes a ribbon's vertices into pos (6 floats a point); the live line refills the same buffer every frame.
function fillRibbon(pos, values, z, halfWidth, s = scale) {
  const n = values.length;
  for (let i = 0; i < n; i++) {
    const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1);
    const x = xs(i, n), y = clampY(values[i] * s);
    const dx = xs(b, n) - xs(a, n), dy = clampY(values[b] * s) - clampY(values[a] * s), len = Math.hypot(dx, dy) || 1;
    const nx = (-dy / len) * halfWidth, ny = (dx / len) * halfWidth, o = i * 6;
    pos[o] = x + nx; pos[o + 1] = y + ny; pos[o + 2] = z;
    pos[o + 3] = x - nx; pos[o + 4] = y - ny; pos[o + 5] = z;
  }
}
function ribbonGeometry(values, z, halfWidth, s = scale) {
  const n = values.length, pos = new Float32Array(n * 6), idx = [];
  fillRibbon(pos, values, z, halfWidth, s);
  for (let i = 0; i < n - 1; i++) idx.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setIndex(idx);
  return g;
}
const ribbonMat = (color, opacity = 1, additive = false) => new THREE.MeshBasicMaterial({
  color, transparent: true, opacity, side: THREE.DoubleSide, depthWrite: false,
  blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending,
});

let targetValues = null, targetGroup = null, residual = null, floorBars = null, newest = null;
const BAR_EVERY = 6, BAR_Z = 1.2;
const snaps = []; // {step, esr, line, z}

function buildTarget(t) {
  targetValues = t.target;
  const peak = Math.max(...t.target.map(Math.abs), 1e-6);
  scale = AMP / peak;
  targetGroup = new THREE.Group();
  // Bright target ribbon with a soft additive halo, slightly in front of the newest snapshot.
  targetGroup.add(new THREE.Mesh(ribbonGeometry(t.target, 0.035, 0.14), ribbonMat(0xbff3ff, 0.12, true)));
  const bold = canvas.clientWidth < canvas.clientHeight ? 1.4 : 1; // phones: the target must beat the green
  targetGroup.add(new THREE.Mesh(ribbonGeometry(t.target, 0.04, 0.03 * bold), ribbonMat(0xffffff)));
  // Soft filled area under the target.
  const n = t.target.length, step = 2, m = Math.floor(n / step);
  const pos = new Float32Array(m * 2 * 3), idx = [];
  for (let k = 0; k < m; k++) {
    const i = k * step, x = xs(i, n), y = clampY(t.target[i] * scale);
    pos.set([x, 0, 0.03, x, y, 0.03], k * 6);
    if (k < m - 1) idx.push(2 * k, 2 * k + 1, 2 * k + 2, 2 * k + 1, 2 * k + 3, 2 * k + 2);
  }
  const fg = new THREE.BufferGeometry();
  fg.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  fg.setIndex(idx);
  targetGroup.add(new THREE.Mesh(fg, new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.05, side: THREE.DoubleSide, depthWrite: false })));
  // Dry input, small and dim, below everything.
  const inPeak = Math.max(...t.input.map(Math.abs), 1e-6);
  const ig = new THREE.BufferGeometry();
  ig.setAttribute("position", new THREE.BufferAttribute(linePositions(t.input, 0.04, -2.75, 0.4 / inPeak), 3));
  targetGroup.add(new THREE.Line(ig, new THREE.LineBasicMaterial({ color: 0x5a6b78 })));
  world.add(targetGroup);
  // Difference bars between target and the newest snapshot.
  const rg = new THREE.BufferGeometry();
  rg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(Math.ceil(n / 4) * 6), 3));
  residual = new THREE.LineSegments(rg, new THREE.LineBasicMaterial({ color: 0xff6b6b, transparent: true, opacity: 0.4 }));
  world.add(residual);
  // The same difference as bars standing on the floor in front of the waves: one quad per bar.
  const nb = Math.ceil(n / BAR_EVERY), bg = new THREE.BufferGeometry(), bidx = [];
  for (let k = 0; k < nb; k++) bidx.push(4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 1, 4 * k + 3, 4 * k + 2);
  bg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(nb * 12), 3));
  bg.setIndex(bidx);
  floorBars = new THREE.Mesh(bg, ribbonMat(0xff6b6b, 0.8));
  world.add(floorBars);
  dirty = true;
  $("tLabel").textContent = t.label === "blend" ? "the amps mixed" : t.label;
  if (t.teachers && t.teachers.length) buildTeachers(t);
  if (t.neurons && teachers.length) buildAtom(t);
}

function addSnapshot(s) {
  lastSnapAt = performance.now();
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(linePositions(s.y, 0), 3));
  const mat = new THREE.LineBasicMaterial({ color: esrColor(s.esr), transparent: true, opacity: 1 });
  const line = new THREE.Line(g, mat);
  line.position.z = 0;
  world.add(line);
  // Only the newest output gets a ribbon; it rides along with its line as it slides back.
  if (newest) { newest.parent.remove(newest); newest.geometry.dispose(); newest.material.dispose(); }
  newest = new THREE.Mesh(ribbonGeometry(s.y, 0, 0.022), ribbonMat(esrColor(s.esr)));
  newest.visible = !live; // while live frames play, the live line is the bright one
  line.add(newest);
  for (const o of snaps) o.goal -= SPACING;
  snaps.push({ ...s, line, goal: 0 });
  dirty = true;
  while (snaps.length > MAX) {
    const old = snaps.shift();
    world.remove(old.line);
    old.line.geometry.dispose();
    old.line.material.dispose();
  }
  if (!live) updateDiff(s.y);
  if (s.shares && teachers.length === s.shares.length) {
    teachers.forEach((t, i) => (t.aim = s.shares[i]));
    unexplained = s.unexplained;
    shareTrail.push(s.shares.slice());
    if (shareTrail.length > 14) shareTrail.shift();
  }
  if (atom) { atomQueue.push(s); if (atomQueue.length > 14) atomQueue.splice(0, atomQueue.length - 14); }
}

// Residual lines and floor bars: the difference between the target and the output on the front line.
function updateDiff(y) {
  const p = residual.geometry.attributes.position.array, n = targetValues.length;
  for (let k = 0, i = 0; i < n; i += 4, k++) {
    const x = xs(i, n), o = k * 6;
    p[o] = x; p[o + 1] = clampY(targetValues[i] * scale); p[o + 2] = 0.02;
    p[o + 3] = x; p[o + 4] = clampY(y[i] * scale); p[o + 5] = 0.02;
  }
  residual.geometry.attributes.position.needsUpdate = true;
  const b = floorBars.geometry.attributes.position.array, bw = (W / n) * BAR_EVERY * 0.32;
  for (let k = 0, i = 0; i < n; i += BAR_EVERY, k++) {
    const x = xs(i, n), h = Math.min(1.4, Math.abs(y[i] - targetValues[i]) * scale * 2);
    b.set([x - bw, FLOOR, BAR_Z, x + bw, FLOOR, BAR_Z, x - bw, FLOOR + h, BAR_Z, x + bw, FLOOR + h, BAR_Z], k * 12);
  }
  floorBars.geometry.attributes.position.needsUpdate = true;
}

/* ---------- live front line ----------
 * Between history snapshots the trainer takes a light reading of its output up to 4 times a
 * second (every 4th point; fewer on a slow GPU). They arrive in batches about once a second, so they are played back
 * roughly a second behind, blending from one reading to the next: the front line moves smoothly
 * instead of jumping. Playback speeds up when readings pile up and slows when they run short. */
const LIVE_MS = 250, LIVE_BUFFER = 4, LIVE_Z = 0.01;
let live = null, liveStep = -1;

function upsample(y, n) {
  const out = new Float32Array(n), m = y.length;
  for (let i = 0; i < n; i++) {
    const f = Math.min((i * m) / n, m - 1), k = Math.floor(f), w = f - k;
    out[i] = y[k] + (y[Math.min(m - 1, k + 1)] - y[k]) * w;
  }
  return out;
}

function pushLive(frames, catchUp) {
  if (!live) {
    const cur = new Float32Array(targetValues.length);
    const mesh = new THREE.Mesh(ribbonGeometry(cur, LIVE_Z, 0.024), ribbonMat(0xffffff));
    mesh.visible = false;
    world.add(mesh);
    live = { mesh, cur, from: null, to: null, t: 1, queue: [] };
    if (newest) newest.visible = false;
  }
  for (const f of frames) live.queue.push({ step: f.step, t: f.t, esr: f.esr ?? 1, y: upsample(f.y, targetValues.length) });
  // Opening the monitor mid-run: start from the newest readings rather than replaying the backlog.
  const keep = catchUp ? 2 : 24;
  if (live.queue.length > keep) live.queue.splice(0, live.queue.length - keep);
}

function endLive() {
  if (!live) return;
  world.remove(live.mesh);
  live.mesh.geometry.dispose();
  live.mesh.material.dispose();
  live = null;
  if (newest) newest.visible = true;
  const last = snaps[snaps.length - 1];
  if (last) { updateDiff(last.y); showFrontEsr(last.esr); }
}

const livePlaying = () => !!live && (live.t < 1 || live.queue.length > 0);

// Advances playback by dt ms and redraws the live line. Returns whether anything changed.
function stepLive(dt) {
  if (!livePlaying()) return false;
  const L = live;
  if (L.t >= 1) {
    L.from = L.to || L.queue[0];
    L.to = L.queue.shift();
    L.t = L.from === L.to ? 1 : 0;
    showFrontEsr(L.to.esr);
  }
  // Each blend takes as long as the trainer took between the two readings (they slow down on slow GPUs).
  const gap = L.from.t != null && L.to.t != null ? Math.max(100, Math.min(2000, (L.to.t - L.from.t) * 1000)) : LIVE_MS;
  const speed = Math.max(0.6, Math.min(4, (L.queue.length + 1) / LIVE_BUFFER));
  L.t = reduceMotion ? 1 : Math.min(1, L.t + (dt / gap) * speed);
  const a = L.from.y, b = L.to.y, cur = L.cur, t = L.t;
  for (let i = 0; i < cur.length; i++) cur[i] = a[i] + (b[i] - a[i]) * t;
  const pos = L.mesh.geometry.attributes.position;
  fillRibbon(pos.array, cur, LIVE_Z, 0.024);
  pos.needsUpdate = true;
  L.mesh.material.color.copy(esrColor(L.from.esr + (L.to.esr - L.from.esr) * t));
  L.mesh.visible = true;
  updateDiff(cur);
  return true;
}

function showFrontEsr(e) {
  $("sSnap").textContent = fmtEsr(e);
  const [q, t] = quality(e);
  $("sSnapQ").className = "q " + q; $("sSnapQ").textContent = t;
}

/* ---------- teachers: where the student's sound comes from ----------
 * Mix runs record each teacher on the same excerpt as the target, and every snapshot
 * says how much of each teacher best explains the student's output (shares.py). The
 * teachers sit on an arc above the waterfall; a stream of particles runs from each one
 * into the target, as strong as that teacher's share is close to its goal weight. */

const TEACHER_COLORS = ["#6fe3ff", "#ffb547", "#59d9a0", "#b79cff", "#e48cff", "#4f9dff", "#f2ea7a", "#93a3ad"]; // same as --t1..--t8; no reds
const teachers = []; // {label, goal, aim, cur, pos, curve, line, dots, chip}
let unexplained = null, shareTrail = [], flowPhase = 0;
const ARC = { x: 0, y: -0.7, z: -5.5, rx: 10, ry: 4.7 }, MINI_W = 2.5, DOTS = 34;

// Round, soft dots for the streams (drawn once into a tiny canvas texture).
const dotTexture = (() => {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d"), grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, "rgba(255,255,255,1)");
  grad.addColorStop(0.4, "rgba(255,255,255,.55)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
})();

// A small ribbon of one teacher's waveform, centred on its own origin.
function miniRibbon(values, ampScale, halfWidth) {
  const n = values.length, step = 4, m = Math.floor(n / step), pos = new Float32Array(m * 6), idx = [];
  const pt = (k) => [(k / (m - 1) - 0.5) * MINI_W, Math.max(-1.1, Math.min(1.1, values[Math.min(n - 1, k * step)] * ampScale))];
  for (let k = 0; k < m; k++) {
    const [x0, y0] = pt(Math.max(0, k - 1)), [x1, y1] = pt(Math.min(m - 1, k + 1)), [x, y] = pt(k);
    const dx = x1 - x0, dy = y1 - y0, len = Math.hypot(dx, dy) || 1;
    pos.set([x - (dy / len) * halfWidth, y + (dx / len) * halfWidth, 0, x + (dy / len) * halfWidth, y - (dx / len) * halfWidth, 0], k * 6);
    if (k < m - 1) idx.push(2 * k, 2 * k + 1, 2 * k + 2, 2 * k + 1, 2 * k + 3, 2 * k + 2);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setIndex(idx);
  return g;
}

function buildTeachers(t) {
  const n = t.teachers.length, N = targetValues.length;
  const peak = Math.max(...t.teachers.flatMap((tt) => tt.y.map(Math.abs)), 1e-6);
  const group = new THREE.Group();
  t.teachers.forEach((tt, i) => {
    const color = new THREE.Color(TEACHER_COLORS[i % TEACHER_COLORS.length]);
    // Few teachers cluster near the top of the arc; eight spread across it.
    const span = Math.min(136, 40 * (n - 1));
    const ang = (n === 1 ? 90 : 90 + span / 2 - (span * i) / (n - 1)) * (Math.PI / 180);
    const pos = new THREE.Vector3(ARC.x + ARC.rx * Math.cos(ang), ARC.y + ARC.ry * Math.sin(ang), ARC.z);
    const mini = new THREE.Group();
    mini.position.copy(pos);
    mini.add(new THREE.Mesh(miniRibbon(tt.y, 0.95 / peak, 0.11), ribbonMat(color, 0.16, true)));
    mini.add(new THREE.Mesh(miniRibbon(tt.y, 0.95 / peak, 0.025), ribbonMat(color)));
    group.add(mini);
    // The stream lands on the target at a spot that keeps the teachers' left-to-right order.
    const k = Math.round(((i + 0.5) / n) * (N - 1));
    const end = new THREE.Vector3(xs(k, N) * 0.8, clampY(targetValues[k] * scale), 0.06);
    const start = pos.clone().add(new THREE.Vector3(0, -1.2, 0));
    const curve = new THREE.CubicBezierCurve3(start, start.clone().add(new THREE.Vector3(0, -2.4, 2.6)),
      end.clone().add(new THREE.Vector3(0, 3, 1.4)), end);
    const lg = new THREE.BufferGeometry().setFromPoints(curve.getPoints(60));
    const line = new THREE.Line(lg, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.1, depthWrite: false }));
    group.add(line);
    const dg = new THREE.BufferGeometry();
    dg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(DOTS * 3), 3));
    const dots = new THREE.Points(dg, new THREE.PointsMaterial({
      color, size: 0.22, map: dotTexture, transparent: true, opacity: 0.1, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    group.add(dots);
    const chip = document.createElement("div");
    chip.className = "tl";
    chip.innerHTML = `<i style="background:${TEACHER_COLORS[i % TEACHER_COLORS.length]}"></i><b></b><span class="pct"></span>`;
    chip.querySelector("b").textContent = tt.label;
    $("tlabels").append(chip);
    const amp = 0.95 / peak;
    const rTop = Math.min(1.1, Math.max(...tt.y) * amp) + 0.03, rBot = Math.max(-1.1, Math.min(...tt.y) * amp) - 0.03;
    teachers.push({ label: tt.label, goal: tt.weight, aim: 0, cur: 0, pos, curve, line, dots, chip, rTop, rBot,
      fuzzy: tt.distinct != null && tt.distinct < 0.1 });
  });
  world.add(group);
  buildSharePanel();
  // Make room for the arc: aim a little higher; measureFree() sets the distance.
  look.set(0, 0.9, -3.2);
  measureFree();
}

/* HUD panel: one bar per teacher (learned share against its goal) and, for three or
 * more teachers, a radar whose shape grows from the centre towards the goal shape. */
function buildSharePanel() {
  const box = $("shares");
  box.hidden = false;
  const rows = $("shareRows");
  rows.replaceChildren();
  teachers.forEach((t, i) => {
    const row = document.createElement("div");
    row.className = "srow" + (t.fuzzy ? " fuzzy" : "");
    if (t.fuzzy) row.title = "Sounds like a mix of the other amps on this excerpt, so its share is approximate.";
    row.innerHTML = `<i style="background:${TEACHER_COLORS[i % TEACHER_COLORS.length]}"></i><span class="nm"></span>` +
      `<span class="track"><span class="fill" style="background:${TEACHER_COLORS[i % TEACHER_COLORS.length]}"></span><span class="tick"></span></span><span class="v"></span>`;
    row.querySelector(".nm").textContent = t.label;
    row.querySelector(".tick").style.left = `${Math.min(100, t.goal * 100)}%`;
    rows.append(row);
    t.row = row;
  });
  $("radar").toggleAttribute("hidden", true); // shown from the third snapshot on (an SVG element has no .hidden property)
  // Phones: one compact key row so every colour is named even with the sheet collapsed.
  $("shareKey").replaceChildren(...teachers.map((t, i) => {
    const k = document.createElement("span");
    k.innerHTML = `<i style="background:${TEACHER_COLORS[i % 8]}"></i>`;
    k.append(t.label.replace(/[^A-Za-z0-9]/g, "").slice(0, 3).toUpperCase());
    k.title = t.label;
    return k;
  }));
  $("fuzzyNote").hidden = !teachers.some((t) => t.fuzzy);
  $("legendTeachers").hidden = false;
  document.querySelector(".legend").classList.add("has-teachers");
}

const pct = (v) => `${Math.round(Math.max(0, v) * 100)}%`;
function radarPath(vals, rmax) {
  const n = vals.length, R = 62;
  return vals.map((v, i) => {
    const a = -Math.PI / 2 + (2 * Math.PI * i) / n, r = (R * Math.max(0, v)) / rmax;
    return `${i ? "L" : "M"}${(70 + r * Math.cos(a)).toFixed(1)},${(70 + r * Math.sin(a)).toFixed(1)}`;
  }).join("") + "Z";
}
let panelSig = "";
function drawSharePanel() {
  const sig = teachers.map((t) => Math.round(t.cur * 1000)).join() + "|" + shareTrail.length + "|" + unexplained;
  if (sig === panelSig) return;
  panelSig = sig;
  $("radar").toggleAttribute("hidden", teachers.length < 3 || shareTrail.length < 3);
  const rmax = Math.max(...teachers.map((t) => Math.max(t.goal, t.cur)), 0.05) * 1.1;
  teachers.forEach((t) => {
    t.row.querySelector(".fill").style.width = `${Math.min(100, Math.max(0, t.cur) * 100)}%`;
    t.row.querySelector(".v").textContent = `${t.fuzzy ? "≈" : ""}${pct(t.cur)} / ${pct(t.goal)}`;
  });
  $("unexplained").textContent = unexplained == null ? "" : `Not from any teacher: ${pct(unexplained)}`;
  if (teachers.length >= 3) {
    const n = teachers.length;
    $("radarAxes").setAttribute("d", teachers.map((_, i) => {
      const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
      return `M70,70L${(70 + 62 * Math.cos(a)).toFixed(1)},${(70 + 62 * Math.sin(a)).toFixed(1)}`;
    }).join(""));
    $("radarGoal").setAttribute("d", radarPath(teachers.map((t) => t.goal), rmax));
    $("radarTrail").replaceChildren(...shareTrail.slice(-4, -1).map((v, i, arr) => {
      const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
      p.setAttribute("d", radarPath(v, rmax));
      p.setAttribute("opacity", [0.12, 0.2, 0.3].slice(-arr.length)[i]);
      return p;
    }));
    $("radarNow").setAttribute("d", radarPath(teachers.map((t) => t.cur), rmax));
  }
}

// Called every drawn frame: ease shares toward the latest snapshot, move the stream dots
// (waveform view only), and keep the 3D labels pinned over their teachers without ever
// covering the HUD.
const tmp = new THREE.Vector3(), ARC_UP = new THREE.Vector3(0, 1.45, 0), ANCHOR_UP = new THREE.Vector3(0, 0.95, 0);
function updateTeachers(dt) {
  if (!teachers.length) return false;
  let moving = false;
  const flow = view === "wave" && !reduceMotion;
  if (flow) flowPhase = (flowPhase + dt * 0.00022) % 1;
  const ease = reduceMotion ? 1 : 1 - Math.exp(-dt / 250); // settles in about a second, whatever the frame rate
  for (const t of teachers) {
    const d = t.aim - t.cur;
    t.cur += d * ease;
    if (Math.abs(d) > 0.0005) moving = true;
    if (view !== "wave") continue;
    const strength = Math.max(0, Math.min(1, t.cur / Math.max(t.goal, 0.02)));
    t.line.material.opacity = 0.06 + 0.3 * strength;
    t.dots.material.opacity = 0.08 + 0.92 * strength;
    t.dots.material.size = 0.12 + 0.16 * strength;
    const p = t.dots.geometry.attributes.position.array;
    for (let k = 0; k < DOTS; k++) {
      t.curve.getPoint((flowPhase + k / DOTS) % 1, tmp);
      p[k * 3] = tmp.x; p[k * 3 + 1] = tmp.y; p[k * 3 + 2] = tmp.z;
    }
    t.dots.geometry.attributes.position.needsUpdate = true;
  }
  placeLabels();
  drawSharePanel();
  return moving;
}

// Labels: project, keep inside the free area, nudge apart, and hide any that would still
// touch a HUD panel. Sizes are measured once per text change, never per frame.
const ribbonCorner = new THREE.Vector3();
function placeLabels() {
  if (!free) return;
  const placed = [], leaders = [], portrait = free.W < free.H;
  // In the waveform view, the teachers' own ribbons are obstacles too.
  if (view === "wave" && !portrait) for (const t of teachers) {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const [dx, dy] of [[-MINI_W / 2, t.rBot], [MINI_W / 2, t.rTop]]) {
      ribbonCorner.copy(t.pos).add(tmp.set(dx, dy, 0)).project(camera);
      const sx = ((ribbonCorner.x + 1) / 2) * free.W, sy = ((1 - ribbonCorner.y) / 2) * free.H;
      x0 = Math.min(x0, sx); x1 = Math.max(x1, sx); y0 = Math.min(y0, sy); y1 = Math.max(y1, sy);
    }
    placed.push({ x: (x0 + x1) / 2, y: y1, w: x1 - x0, h: y1 - y0 });
  }
  const top3 = new Set([...teachers].sort((a, b) => b.cur - a.cur).slice(0, 3));
  // In the atom, each teacher's glowing orb is an obstacle: its projected glow radius + 6 px.
  const orbs = [];
  if (view === "atom" && atom) teachers.forEach((_, i) => {
    const d = atom.anchorPos[i].distanceTo(camera.position);
    tmp.copy(atom.anchorPos[i]).project(camera);
    const rad = Math.min(48, (2.2 * neuronMaterial.uniforms.scale.value) / d / 2) + 6;
    const ox = ((tmp.x + 1) / 2) * free.W, oy = ((1 - tmp.y) / 2) * free.H;
    orbs.push({ ox, oy, rad });
    placed.push({ x: ox, y: oy + rad, w: rad * 2, h: rad * 2 });
  });
  teachers.forEach((t, i) => {
    const txt = pct(t.cur);
    if (t.chipText !== txt) { t.chip.querySelector(".pct").textContent = txt; t.chipText = txt; t.chipW = t.chip.offsetWidth; t.chipH = t.chip.offsetHeight; }
    if (view === "atom" && atom) tmp.copy(atom.anchorPos[i]).add(ANCHOR_UP).project(camera);
    else if (portrait) tmp.copy(t.pos).add(ribbonCorner.set(-MINI_W / 2, 0.5, 0)).project(camera);
    else tmp.copy(t.pos).add(ARC_UP).project(camera);
    const behind = tmp.z > 1;
    const w = t.chipW || 80, h = t.chipH || 22;
    const ax = ((tmp.x + 1) / 2) * free.W, ay = ((1 - tmp.y) / 2) * free.H;
    const x0 = Math.max(free.left + w / 2 + 16, Math.min(free.right - w / 2 - 16, ax));
    // Candidate spots, nearest first: above (at most 48 px), beside, then below the anchor.
    // A spot must clear other chips (8 px gap), every HUD panel, and the top of the free area.
    // "Below" starts under the orb's glow in the atom, not under its centre.
    const side = w / 2 + 16, below = view === "atom" && orbs[i] ? orbs[i].oy + orbs[i].rad + 4 + h - ay : h + 24;
    const tries = [[0, 0], [0, -26], [0, -48], [side, 0], [-side, 0], [side, -26], [-side, -26], [0, below], [side, below], [-side, below]];
    const clear = (cx, cy) => {
      const box = { left: cx - w / 2, right: cx + w / 2, top: cy - h, bottom: cy };
      return box.top >= free.top - 4 && box.left >= 4 && box.right <= free.W - 4 &&
        !placed.some((q) => Math.abs(q.x - cx) < (q.w + w) / 2 + 8 && cy - h < q.y + 4 && cy > q.y - (q.h || h) - 4) &&
        !free.rects.some((b2) => box.left < b2.right && box.right > b2.left && box.top < b2.bottom && box.bottom > b2.top);
    };
    const pick = tries.find(([dx, dy]) => clear(x0 + dx, ay + dy));
    // Nowhere free: shrink to a colour dot sitting on the anchor, so every teacher stays tagged.
    const tiny = !pick;
    t.chip.classList.toggle("tiny", tiny);
    const x = tiny ? ax : x0 + pick[0], y = tiny ? ay + 7 : ay + pick[1];
    const cw = tiny ? 14 : w, ch = tiny ? 14 : h;
    t.chip.classList.toggle("full", top3.has(t));
    placed.push({ x, y, w: cw, h: ch });
    t.chip.style.opacity = behind ? "0" : "1";
    t.chip.style.transform = `translate(${x - cw / 2}px, ${y - ch}px)`;
    // Atom: a chip pushed well away from its orb gets a leader too, so the pairing stays obvious.
    if (view === "atom" && orbs[i] && !tiny && !behind && Math.hypot(x - orbs[i].ox, y - orbs[i].oy) > 60) {
      const o = orbs[i], above = y < o.oy, ey = above ? o.oy - o.rad + 6 : o.oy + o.rad - 6;
      leaders.push([x, above ? y : y - h, o.ox, ey, TEACHER_COLORS[i % 8], false]);
    }
    if (view === "wave" && !portrait && !tiny && !behind) {
      tmp.copy(t.pos).add(ribbonCorner.set(0, t.rTop, 0)).project(camera);
      leaders.push([x, y, ((tmp.x + 1) / 2) * free.W, ((1 - tmp.y) / 2) * free.H, TEACHER_COLORS[i % 8], false]);
    }
  });
  // Leaders: a hairline from each chip to the top of its ribbon, ending in a small dot.
  const svg = $("leaders");
  const sig = leaders.map((l) => l.slice(0, 4).map(Math.round).join(",") + l[5]).join(";");
  if (svg.dataset.sig !== sig) {
    svg.dataset.sig = sig;
    svg.innerHTML = leaders.filter((l) => !l[5] && Math.hypot(l[2] - l[0], l[3] - l[1]) > 6).map(([x, y, bx, by, c]) =>
      `<line x1="${x.toFixed(1)}" y1="${y.toFixed(1)}" x2="${bx.toFixed(1)}" y2="${by.toFixed(1)}" stroke="${c}" stroke-opacity=".35"/>` +
      `<circle cx="${bx.toFixed(1)}" cy="${by.toFixed(1)}" r="1.5" fill="${c}" fill-opacity=".7"/>`).join("");
  }
}

/* ---------- atom view: the student's neurons as a swirling sphere ----------
 * Each neuron is one channel of one layer. Training splits the output into every
 * neuron's exact contribution (Student.neuron_contributions) and records, per neuron,
 * the teacher it most resembles, whether the output would be worse (it helps) or better
 * (it hurts) without it, and its energy (shares.neuron_stats).
 *   helping  tinted toward its teacher, sized by energy; the strongest are threaded to
 *            their teacher with a curved, fading thread
 *   hurting  (two snapshots in a row) turns red, pulses, lets go and sinks below its shell;
 *            floats back if it recovers
 *   quiet    small and grey
 * The two blocks of layers are two shells; layers run pole to pole as bands. */

let view = "wave", atom = null, lastSnapAt = -1e9;
const ATOM = { shells: [3.0, 4.6], orbit: 7.2 };
const RED = new THREE.Color(0xff6b6b), QUIET = new THREE.Color(0x5e707c), WHITE = new THREE.Color(0xffffff);
const X_AXIS = new THREE.Vector3(1, 0, 0), THREAD_SEG = 12;

const neuronMaterial = new THREE.ShaderMaterial({
  uniforms: { scale: { value: 300 } },
  vertexShader: `
    attribute float size; attribute float alpha; attribute vec3 tint;
    varying vec3 vTint; varying float vAlpha;
    uniform float scale;
    void main() {
      vTint = tint; vAlpha = alpha;
      vec4 mv = modelViewMatrix * vec4(position, 1.0);
      gl_PointSize = min(size * scale / -mv.z, 96.0);
      gl_Position = projectionMatrix * mv;
    }`,
  fragmentShader: `
    varying vec3 vTint; varying float vAlpha;
    void main() {
      float d = length(gl_PointCoord - 0.5);
      float a = smoothstep(0.5, 0.0, d);
      gl_FragColor = vec4(mix(vTint, vec3(1.0), smoothstep(0.18, 0.0, d) * 0.6), vAlpha * a);
    }`,
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
});

// Hurting neurons get their own layer with normal blending, so the red reads as red on the
// dark background instead of a dim maroon: a hot centre, a soft red halo like the other
// neurons' glow, and a thin ring so hurting still reads by shape as well as colour.
const hurtMaterial = new THREE.ShaderMaterial({
  uniforms: { scale: { value: 300 } },
  vertexShader: neuronMaterial.vertexShader,
  fragmentShader: `
    varying vec3 vTint; varying float vAlpha;
    void main() {
      float d = length(gl_PointCoord - 0.5);
      float core = smoothstep(0.2, 0.13, d);
      float halo = exp(-d * d * 22.0) * 0.8;
      float ring = smoothstep(0.035, 0.0, abs(d - 0.4)) * 0.7;
      float a = max(max(core, halo), ring) * smoothstep(0.5, 0.44, d);
      if (a < 0.01) discard;
      vec3 c = mix(vTint, vec3(1.0, 0.86, 0.82), smoothstep(0.13, 0.0, d) * 0.65);
      gl_FragColor = vec4(c, vAlpha * a);
    }`,
  transparent: true, depthWrite: false,
});

function fibonacciSphere(n, r) {
  const out = [], g = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i++) {
    const y = 1 - (2 * (i + 0.5)) / n, rad = Math.sqrt(1 - y * y), th = g * i;
    out.push(new THREE.Vector3(Math.cos(th) * rad * r, y * r, Math.sin(th) * rad * r));
  }
  return out;
}

function buildAtom(t) {
  const arr = t.neurons.array, N = arr.length;
  const group = new THREE.Group();
  const base = new Array(N), shellOf = new Int8Array(N);
  const nShells = Math.max(...arr) + 1;
  const shellR = (a) => ATOM.shells[Math.min(a, ATOM.shells.length - 1)] + (a >= 2 ? a - 1 : 0);
  for (let a = 0; a < nShells; a++) {
    const ids = arr.map((v, i) => (v === a ? i : -1)).filter((i) => i >= 0);
    const pts = fibonacciSphere(ids.length, shellR(a));
    ids.forEach((id, k) => { base[id] = pts[k]; shellOf[id] = a; });
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N * 3), 3));
  geo.setAttribute("tint", new THREE.BufferAttribute(new Float32Array(N * 3), 3));
  geo.setAttribute("size", new THREE.BufferAttribute(new Float32Array(N), 1));
  geo.setAttribute("alpha", new THREE.BufferAttribute(new Float32Array(N), 1));
  const points = new THREE.Points(geo, neuronMaterial);
  points.frustumCulled = false;
  points.renderOrder = 3;
  group.add(points);
  const hg = new THREE.BufferGeometry();
  hg.setAttribute("position", geo.attributes.position);
  hg.setAttribute("tint", new THREE.BufferAttribute(new Float32Array(N * 3).map((_, j) => RED.toArray()[j % 3]), 3));
  hg.setAttribute("size", new THREE.BufferAttribute(new Float32Array(N), 1));
  hg.setAttribute("alpha", new THREE.BufferAttribute(new Float32Array(N), 1));
  const hurtPoints = new THREE.Points(hg, hurtMaterial);
  hurtPoints.frustumCulled = false;
  hurtPoints.renderOrder = 6;
  group.add(hurtPoints);
  // A dashed red tether from each fallen neuron back to its empty place in the shell.
  const TD = 4;
  const tethg = new THREE.BufferGeometry();
  tethg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N * TD * 6), 3));
  tethg.setAttribute("color", new THREE.BufferAttribute(new Float32Array(N * TD * 8), 4));
  const tethers = new THREE.LineSegments(tethg, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false }));
  tethers.frustumCulled = false;
  group.add(tethers);
  // Faint shell guides (latitude rings) that spin with their neurons, so the shells read as spheres.
  const guides = [];
  for (let a = 0; a < nShells; a++) {
    const R = shellR(a), pts = [];
    for (let k = 1; k < 8; k++) {
      const y = R * Math.cos((k * Math.PI) / 8), rr = R * Math.sin((k * Math.PI) / 8);
      for (let j = 0; j < 64; j++) {
        const t0 = (j / 64) * Math.PI * 2, t1 = ((j + 1) / 64) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(t0) * rr, y, Math.sin(t0) * rr), new THREE.Vector3(Math.cos(t1) * rr, y, Math.sin(t1) * rr));
      }
    }
    const gl = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: 0x6fe3ff, transparent: true, opacity: a ? 0.06 : 0.07, depthWrite: false }));
    group.add(gl);
    guides.push(gl);
  }
  // Threads: a short curve per neuron that bows outward from the shell and fades to nothing
  // before it reaches the teacher, so they read as filaments, not scratches.
  const segs = THREAD_SEG - 1;
  const tg = new THREE.BufferGeometry();
  tg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N * segs * 6), 3));
  tg.setAttribute("color", new THREE.BufferAttribute(new Float32Array(N * segs * 8), 4));
  const threads = new THREE.LineSegments(tg, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
  threads.frustumCulled = false;
  group.add(threads);
  // Teacher anchors on a tilted orbit, with a faint orbit ring.
  const orbit = new THREE.Group();
  orbit.rotation.x = 0.42;
  const ring = new THREE.BufferGeometry().setFromPoints(new THREE.EllipseCurve(0, 0, ATOM.orbit, ATOM.orbit).getPoints(128).map((p) => new THREE.Vector3(p.x, 0, p.y)));
  orbit.add(new THREE.LineLoop(ring, new THREE.LineBasicMaterial({ color: 0x6fe3ff, transparent: true, opacity: 0.1 })));
  group.add(orbit);
  const ag = new THREE.BufferGeometry();
  ag.setAttribute("position", new THREE.BufferAttribute(new Float32Array(teachers.length * 3), 3));
  ag.setAttribute("tint", new THREE.BufferAttribute(new Float32Array(teachers.flatMap((_, i) => new THREE.Color(TEACHER_COLORS[i % 8]).toArray())), 3));
  ag.setAttribute("size", new THREE.BufferAttribute(new Float32Array(teachers.length).fill(2.2), 1));
  ag.setAttribute("alpha", new THREE.BufferAttribute(new Float32Array(teachers.length).fill(1), 1));
  const anchors = new THREE.Points(ag, neuronMaterial);
  anchors.frustumCulled = false;
  group.add(anchors);
  scene.add(group);
  atom = {
    group, points, hurtPoints, tethers, threads, orbit, anchors, base, shellOf, N, guides, wake: 1,
    anchorPos: teachers.map(() => new THREE.Vector3()), anchorFade: new Float32Array(teachers.length).fill(1),
    aim: { t: new Int16Array(N), state: new Int8Array(N), m: new Float32Array(N), thread: new Uint8Array(N), g: new Float32Array(N) },
    grow: new Float32Array(N), reach: new Float32Array(N), applied: 0,
    streak: new Int8Array(N),
    fall: new Float32Array(N), color: Array.from({ length: N }, () => QUIET.clone()), size: new Float32Array(N).fill(0.14),
    alpha: new Float32Array(N).fill(0.22), spin: [0, 0], phase: 0, counts: [0, 0, 0], shown: [0, 0, 0], time: 0,
  };
  $("viewSeg").hidden = false;
  setView(readView());
}

const smooth = (a, b, x) => { const u = Math.min(1, Math.max(0, (x - a) / (b - a))); return u * u * (3 - 2 * u); };
// Snapshots can arrive in a burst (the first steps are recorded densely, and opening the
// monitor mid-run delivers everything since). The atom takes them one at a time so the
// growth plays out instead of jumping.
const atomQueue = [], ATOM_STEP_MS = 260;

// Thresholds scale with the run: a neuron counts as helping or hurting when its effect is a
// real fraction of a typical neuron's, and as quiet when its energy is tiny. A neuron is
// only shown as hurting after two snapshots in a row, so one noisy reading doesn't drop it.
// Growth: every neuron exists from the first step (the network's size is fixed), but it only
// becomes part of the tone as it learns. `s` is how much of the target each neuron supplies;
// an even share is 1/N, and a neuron is drawn fully grown once it supplies about that much.
// Runs recorded before `s` existed show every neuron grown.
function atomSnapshot(s) {
  if (!s.neurons) return;
  const { t, h, m } = s.neurons, N = atom.N, sup = s.neurons.s;
  for (let i = 0; i < N; i++) atom.aim.g[i] = sup ? smooth(0.15 / N, 1 / N, sup[i]) : 1;
  const mags = h.map(Math.abs).sort((a, b) => a - b), med = mags[Math.floor(mags.length / 2)] || 0;
  const mmax = Math.max(...m, 1e-9), eps = 0.15 * med, quiet = 0.01 * mmax;
  let help = 0, hurt = 0, idle = 0;
  const helpingM = [];
  for (let i = 0; i < N; i++) {
    atom.aim.t[i] = t[i];
    atom.aim.m[i] = Math.sqrt(m[i] / mmax);
    // A neuron that hasn't formed isn't part of the tone yet, so it can't be dropped from it.
    const raw = m[i] < quiet ? 0 : h[i] > eps ? 1 : h[i] < -eps && atom.aim.g[i] >= 0.35 ? -1 : 0;
    atom.streak[i] = raw < 0 ? Math.min(9, atom.streak[i] + 1) : 0;
    const prev = atom.aim.state[i];
    const st = raw < 0 ? (atom.streak[i] >= 2 ? -1 : prev === -1 ? -1 : prev) : raw;
    atom.aim.state[i] = st;
    if (st < 0) hurt++; else if (atom.aim.g[i] >= 0.5) { help++; if (st > 0) helpingM.push(atom.aim.m[i]); } else idle++;
  }
  // Threads only for the strongest ~40% of helping neurons.
  helpingM.sort((a, b) => a - b);
  const cut = helpingM.length ? helpingM[Math.floor(helpingM.length * 0.6)] : 1;
  for (let i = 0; i < N; i++) atom.aim.thread[i] = atom.aim.state[i] > 0 && atom.aim.g[i] >= 0.5 && atom.aim.m[i] >= cut ? 1 : 0;
  atom.counts = [help, hurt, idle];
  lastSnapAt = performance.now();
  dirty = true;
}

const tmpColor = new THREE.Color(), tmpA = new THREE.Vector3(), tmpC = new THREE.Vector3();
const P0 = [0, 0, 0], P1 = [0, 0, 0], ZERO8 = new Float32Array(8), SEED_SIZE = 0.14, SEED_ALPHA = 0.22;
function updateAtom(dt) {
  if (!atom) return;
  const nowMs = performance.now();
  if (atomQueue.length && nowMs - atom.applied >= ATOM_STEP_MS) { atom.applied = nowMs; atomSnapshot(atomQueue.shift()); }
  if (view !== "atom") return;
  const k = reduceMotion ? 1 : 1 - Math.exp(-dt / 400), sec = dt / 1000;
  atom.time += sec;
  const w = atom.wake; // eases to 0 before the monitor goes to sleep, so the spin settles instead of freezing
  if (!reduceMotion) { atom.spin[0] += sec * 0.12 * w; atom.spin[1] -= sec * 0.07 * w; atom.phase += sec * 0.05 * w; }
  const nT = teachers.length;
  const coreDist = camera.position.length();
  for (let i = 0; i < nT; i++) {
    const a = atom.phase + (2 * Math.PI * i) / nT;
    atom.anchorPos[i].set(Math.cos(a) * ATOM.orbit, 0, Math.sin(a) * ATOM.orbit).applyAxisAngle(X_AXIS, atom.orbit.rotation.x);
    atom.anchors.geometry.attributes.position.array.set(atom.anchorPos[i].toArray(), i * 3);
    // Threads to a teacher behind the cloud would cross it; fade them out.
    const behind = atom.anchorPos[i].distanceTo(camera.position) - coreDist;
    atom.anchorFade[i] = Math.max(0, Math.min(1, 1 - behind / 3));
  }
  atom.anchors.geometry.attributes.position.needsUpdate = true;
  const pos = atom.points.geometry.attributes.position.array, tint = atom.points.geometry.attributes.tint.array;
  const size = atom.points.geometry.attributes.size.array, alpha = atom.points.geometry.attributes.alpha.array;
  const tp = atom.threads.geometry.attributes.position.array, tc = atom.threads.geometry.attributes.color.array;
  const cos = atom.spin.map(Math.cos), sin = atom.spin.map(Math.sin);
  atom.guides.forEach((g, a) => (g.rotation.y = -atom.spin[Math.min(a, 1)]));
  const pulse = 1 + 0.15 * Math.sin((atom.time * Math.PI * 2) / 1.2) * w;
  const segs = THREAD_SEG - 1, TD = 4;
  const hsize = atom.hurtPoints.geometry.attributes.size.array, halpha = atom.hurtPoints.geometry.attributes.alpha.array;
  const thp = atom.tethers.geometry.attributes.position.array, thc = atom.tethers.geometry.attributes.color.array;
  for (let i = 0; i < atom.N; i++) {
    const st = atom.aim.state[i], sh = Math.min(atom.shellOf[i], 1), b = atom.base[i];
    // Sinking is slower than recovering, so a dropped neuron reads as a decision.
    atom.fall[i] += ((st < 0 ? 1 : 0) - atom.fall[i]) * (st < 0 ? k * 0.45 : k);
    const f = atom.fall[i];
    const x = b.x * cos[sh] - b.z * sin[sh], z = b.x * sin[sh] + b.z * cos[sh];
    const out = 1 + 0.22 * f;
    pos[i * 3] = x * out; pos[i * 3 + 1] = b.y * out - 2.2 * f; pos[i * 3 + 2] = z * out;
    // The thread reaches out from the teacher first; the neuron grows as it arrives.
    const ga = atom.aim.g[i];
    atom.reach[i] += (ga - atom.reach[i]) * (ga > atom.reach[i] ? k * 0.55 : k);
    atom.grow[i] += (Math.min(ga, atom.reach[i]) - atom.grow[i]) * k;
    const gr = atom.grow[i];
    const goalColor = st < 0 ? RED : st > 0 ? tmpColor.set(TEACHER_COLORS[atom.aim.t[i] % 8]).lerp(WHITE, 0.12).lerp(QUIET, 1 - gr) : QUIET;
    atom.color[i].lerp(goalColor, k);
    tint.set([atom.color[i].r, atom.color[i].g, atom.color[i].b], i * 3);
    const full = st > 0 ? 0.42 + 1.1 * atom.aim.m[i] : st < 0 ? 0.6 : 0.32;
    const goalSize = st < 0 ? full : SEED_SIZE + (full - SEED_SIZE) * gr;
    atom.size[i] += (goalSize - atom.size[i]) * k;
    size[i] = atom.size[i];
    const goalAlpha = st < 0 ? 0.3 : SEED_ALPHA + ((st > 0 ? 0.95 : 0.45) - SEED_ALPHA) * gr;
    atom.alpha[i] += (goalAlpha - atom.alpha[i]) * k;
    alpha[i] = atom.alpha[i] * (1 - f * 0.8);
    // The hurting layer takes over as the neuron falls: solid red, ring, pulsing size.
    hsize[i] = 1.35 * pulse;
    halpha[i] = f;
    const hx = b.x * cos[sh] - b.z * sin[sh], hz = b.x * sin[sh] + b.z * cos[sh];
    for (let s = 0; s < TD; s++) {
      const u0 = s / TD, u1 = (s + 0.62) / TD, o = i * TD + s;
      thp.set([hx + (pos[i * 3] - hx) * u0, b.y + (pos[i * 3 + 1] - b.y) * u0, hz + (pos[i * 3 + 2] - hz) * u0,
               hx + (pos[i * 3] - hx) * u1, b.y + (pos[i * 3 + 1] - b.y) * u1, hz + (pos[i * 3 + 2] - hz) * u1], o * 6);
      const ta2 = 0.35 * f;
      thc.set([1, 0.42, 0.42, ta2, 1, 0.42, 0.42, ta2], o * 8);
    }
    // Thread: a curve from the teacher's anchor, bowing outward, to the neuron. While a neuron
    // forms, its thread reaches out from the teacher with a bright tip; once formed, only the
    // strongest helpers keep a faint thread, brightest at the neuron's end.
    const ti = atom.aim.t[i] % nT, anc = atom.anchorPos[ti];
    const vis = (1 - f) * atom.anchorFade[ti];
    const growing = Math.min(1, Math.max(0, (ga - atom.reach[i]) * 5)) * vis;
    const keep = atom.aim.thread[i] ? vis * Math.min(1, atom.reach[i] * 1.5) : 0;
    const ta = keep * (0.04 + 0.18 * atom.aim.m[i]), tEnd = keep * 0.04;
    const reach = atom.reach[i], c = tmpColor.set(TEACHER_COLORS[ti % 8]);
    tmpA.set(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
    tmpC.copy(tmpA).multiplyScalar(1.35);
    const at = (u, out) => {
      const w0 = (1 - u) * (1 - u), w1 = 2 * u * (1 - u), w2 = u * u; // u = 0 at the teacher, 1 at the neuron
      out[0] = w0 * anc.x + w1 * tmpC.x + w2 * tmpA.x; out[2] = w0 * anc.z + w1 * tmpC.z + w2 * tmpA.z;
      out[1] = Math.max(w0 * anc.y + w1 * tmpC.y + w2 * tmpA.y, Math.min(tmpA.y, anc.y) - 0.6); // no drooping loops
    };
    const lit = (u) => {
      const tip = reach > 0.001 ? Math.pow(Math.min(1, u / reach), 3) : 0;
      return Math.max(tEnd + (ta - tEnd) * u, growing * (0.06 + 0.7 * tip));
    };
    for (let sg = 0; sg < segs; sg++) {
      const u0 = sg / segs, u1 = Math.min((sg + 1) / segs, reach), o = i * segs + sg;
      if (u0 >= reach || (ta < 0.002 && growing < 0.002)) { tc.set(ZERO8, o * 8); continue; }
      at(u0, P0); at(u1, P1);
      tp.set([P0[0], P0[1], P0[2], P1[0], P1[1], P1[2]], o * 6);
      const hot = growing * Math.pow(Math.min(1, u1 / Math.max(reach, 1e-3)), 6); // the tip runs whiter
      tc.set([c.r, c.g, c.b, lit(u0), c.r + (1 - c.r) * hot * 0.6, c.g + (1 - c.g) * hot * 0.6, c.b + (1 - c.b) * hot * 0.6, lit(u1)], o * 8);
    }
  }
  for (const key of ["position", "tint", "size", "alpha"]) atom.points.geometry.attributes[key].needsUpdate = true;
  atom.hurtPoints.geometry.attributes.size.needsUpdate = atom.hurtPoints.geometry.attributes.alpha.needsUpdate = true;
  atom.tethers.geometry.attributes.position.needsUpdate = atom.tethers.geometry.attributes.color.needsUpdate = true;
  atom.threads.geometry.attributes.position.needsUpdate = true;
  atom.threads.geometry.attributes.color.needsUpdate = true;
  neuronMaterial.uniforms.scale.value = hurtMaterial.uniforms.scale.value = 300 * renderer.getPixelRatio() * ((free ? free.H : canvas.clientHeight) / 780);
  // Counts ease toward the latest snapshot instead of jumping.
  let changed = false;
  for (let j = 0; j < 3; j++) {
    const next = atom.shown[j] + (atom.counts[j] - atom.shown[j]) * k;
    if (Math.round(next) !== Math.round(atom.shown[j])) changed = true;
    atom.shown[j] = Math.abs(atom.counts[j] - next) < 0.5 ? atom.counts[j] : next;
  }
  if (changed || !$("neuronCounts").textContent) {
    const [a, b2] = atom.shown.map(Math.round);
    $("neuronCounts").textContent = `${atom.N} neurons · ${a} formed · ${b2} hurting`;
  }
}

// Neurons or Waveform. The waterfall, its grid and the teacher arc belong to the waveform
// view; the atom to the neurons view. Remembered per browser.
function readView() { try { return localStorage.getItem("distill-monitor-view") || "atom"; } catch { return "atom"; } }
function setView(v) {
  view = atom ? v : "wave";
  try { localStorage.setItem("distill-monitor-view", view); } catch {}
  world.visible = grid.visible = view === "wave";
  if (atom) atom.group.visible = view === "atom";
  for (const b of document.querySelectorAll("#viewSeg button")) b.setAttribute("aria-pressed", String(b.dataset.view === view));
  document.body.dataset.view = view;
  if (view === "atom") { look.set(0, 0, 0); el = 0.28; }
  else {
    const portrait = canvas.clientWidth < canvas.clientHeight;
    look.set(0, (teachers.length ? 0.9 : -0.6) + (portrait ? -0.1 : 0), teachers.length ? -3.2 : -2.5);
    el = portrait ? 0.55 : 0.3; // a little steeper on tall screens, keeping the target ribbon readable
  }
  zoom = 1;
  for (const t of teachers) t.chipText = null; // re-measure labels (short form differs per view on phones)
  measureFree();
}
for (const b of document.querySelectorAll("#viewSeg button")) b.addEventListener("click", () => setView(b.dataset.view));
$("sharesToggle").addEventListener("click", () => {
  const open = $("shares").classList.toggle("open");
  $("sharesToggle").setAttribute("aria-expanded", String(open));
  $("sharesToggle").setAttribute("aria-label", open ? "Show fewer amps" : "Show all amps");
});

/* ---------- camera and layout: drag to orbit, wheel to zoom, gentle sway ----------
 * The scene is framed in the space the HUD leaves free (between the top chips, the share
 * panel and the legend), not the whole window: the camera's view is offset to that area's
 * centre and pulled back until the scene fits it. */

let az = -0.5, el = 0.3, zoom = 1, dist = 21, lastInput = -1e9, free = null;
const look = new THREE.Vector3(0, -0.6, -2.5);
canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId);
  const sx = e.clientX, sy = e.clientY, a0 = az, e0 = el;
  const move = (m) => {
    az = a0 - (m.clientX - sx) * 0.006;
    el = Math.max(-0.1, Math.min(1.2, e0 + (m.clientY - sy) * 0.005));
    lastInput = performance.now();
    dirty = true;
  };
  const up = () => { canvas.removeEventListener("pointermove", move); canvas.removeEventListener("pointerup", up); };
  canvas.addEventListener("pointermove", move);
  canvas.addEventListener("pointerup", up);
});
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  zoom = Math.max(0.45, Math.min(2, zoom * (1 + e.deltaY * 0.001)));
  lastInput = performance.now();
  dirty = true;
}, { passive: false });

function measureFree() {
  const r = canvas.getBoundingClientRect();
  if (!r.width) return;
  const rects = [...document.querySelectorAll(".hud > *:not([hidden]), #shares:not([hidden]), .legend")]
    .map((e) => e.getBoundingClientRect()).filter((b) => b.width && b.height);
  let left = 0, right = r.width, top = 0, bottom = r.height;
  for (const b of rects) {
    if (b.left > r.width * 0.55 && b.height > r.height * 0.22 && b.top < r.height * 0.5) right = Math.min(right, b.left - 10);
    else if (b.top < r.height * 0.4) top = Math.max(top, b.bottom + 10);
    else bottom = Math.min(bottom, b.top - 10);
  }
  free = { left, right, top, bottom, W: r.width, H: r.height, rects };
  // Pull back until the scene's extent fits the free area: half-height and half-width in
  // scene units, against the 38° vertical field of view.
  const aspect = r.width / Math.max(r.height, 1), portrait = aspect < 1;
  // In portrait the teachers' orbit stands more upright, so the atom uses the screen's height.
  if (atom) atom.orbit.rotation.x = portrait ? 1.0 : 0.42;
  const ext = view === "atom" ? (portrait ? [7.9, 7.4] : [9.4, 6.4]) : teachers.length ? (portrait ? [12.4, 7.2] : [13.4, 7.4]) : [8.2, 4.4];
  const t = Math.tan((38 / 2) * (Math.PI / 180));
  const fh = Math.max(0.2, (bottom - top) / r.height), fw = Math.max(0.2, (right - left) / r.width);
  dist = Math.max(view === "atom" ? 17 : 21, ext[1] / (t * fh), ext[0] / (t * aspect * fw));
  camera.setViewOffset(r.width, r.height, r.width / 2 - (left + right) / 2, r.height / 2 - (top + bottom) / 2, r.width, r.height);
  // Tall screens, waveform view: a bounding box overstates what the angled view shows, so fit
  // what actually projects (teacher ribbons, target, floor lane) to the free area instead.
  if (view === "wave" && portrait && teachers.length && targetValues) fitProjected(r, free);
  scene.fog.near = dist * 0.85;
  scene.fog.far = dist * 2.1;
  dirty = true;
}

function poseCamera(R, a = az) {
  camera.position.set(look.x + R * Math.sin(a) * Math.cos(el), look.y + R * Math.sin(el), look.z + R * Math.cos(a) * Math.cos(el));
  camera.lookAt(look);
  camera.updateMatrixWorld();
}
function fitProjected(r, f) {
  const n = targetValues.length, pts = [];
  for (const t of teachers) for (const dx of [-MINI_W / 2, MINI_W / 2]) for (const dy of [t.rBot, t.rTop]) pts.push(t.pos.clone().add(new THREE.Vector3(dx, dy, 0)));
  for (const x of [xs(0, n), xs(n - 1, n)]) for (const y of [-AMP, AMP]) pts.push(new THREE.Vector3(x, y, 0.04));
  for (const x of [-W / 2, W / 2]) pts.push(new THREE.Vector3(x, FLOOR, BAR_Z));
  let offX = r.width / 2 - (f.left + f.right) / 2, offY = r.height / 2 - (f.top + f.bottom) / 2;
  const fw = f.right - f.left - 32, fh = (f.bottom - f.top) * 0.9, fcx = (f.left + f.right) / 2, fcy = (f.top + f.bottom) / 2;
  for (let it = 0; it < 4; it++) {
    camera.setViewOffset(r.width, r.height, offX, offY, r.width, r.height);
    poseCamera(dist);
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const p of pts) {
      tmp.copy(p).project(camera);
      const sx = ((tmp.x + 1) / 2) * r.width, sy = ((1 - tmp.y) / 2) * r.height;
      x0 = Math.min(x0, sx); x1 = Math.max(x1, sx); y0 = Math.min(y0, sy); y1 = Math.max(y1, sy);
    }
    dist *= Math.max((x1 - x0) / fw, (y1 - y0) / fh);
    offX += (x0 + x1) / 2 - fcx;
    offY += (y0 + y1) / 2 - fcy;
  }
  camera.setViewOffset(r.width, r.height, offX, offY, r.width, r.height);
}

function resize() {
  const r = canvas.parentElement.getBoundingClientRect();
  renderer.setSize(r.width, r.height, false);
  camera.aspect = r.width / Math.max(r.height, 1);
  camera.updateProjectionMatrix();
  measureFree();
}
new ResizeObserver(resize).observe(canvas.parentElement);
const hudObserver = new ResizeObserver(() => measureFree());
for (const e of document.querySelectorAll(".hud, #shares, .legend")) hudObserver.observe(e);

// Training shares the GPU, so draw only as often as needed: 60 fps while you drag or
// snapshots slide back, 30 fps while something animates, 20 fps for the idle sway, 15 fps
// at most when the window is in the background, and nothing at all 20 s after the last
// snapshot or touch (the sphere and streams then rest until something new arrives).
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
let lastDraw = 0, dirty = true;
function frame(now) {
  requestAnimationFrame(frame);
  const interacting = now - lastInput < 600;
  const awake = now - Math.max(lastInput, lastSnapAt) < 20000;
  const idle = now - lastInput > 4000 && !reduceMotion && awake;
  const moving = snaps.some((s) => Math.abs(s.goal - s.line.position.z) > 0.002);
  const playing = livePlaying();
  if (playing) lastSnapAt = now; // a moving front line keeps the scene awake
  const flowing = (teachers.length > 0 || atom) && !reduceMotion && awake;
  let interval = interacting || moving ? 1000 / 60 : flowing || playing ? 1000 / 30 : idle ? 1000 / 20 : Infinity;
  if (!interacting && now - lastInput > 60000) interval = Math.max(interval, 1000 / 24);
  if (!document.hasFocus() && !interacting) interval = Math.max(interval, 1000 / 15);
  // Over the last 1.5 s before sleep, motion eases to a stop rather than freezing mid-turn.
  const since = now - Math.max(lastInput, lastSnapAt), wake = Math.max(0, Math.min(1, (20000 - since) / 1500));
  if (atom) atom.wake = wake * wake * (3 - 2 * wake);
  if (!dirty && now - lastDraw < interval) return;
  const dt = Math.min(100, now - lastDraw);
  lastDraw = now;
  dirty = false;
  const a = az + (idle ? Math.sin(now / 9000) * 0.14 : 0);
  const R = dist * zoom;
  camera.position.set(look.x + R * Math.sin(a) * Math.cos(el), look.y + R * Math.sin(el), look.z + R * Math.cos(a) * Math.cos(el));
  camera.lookAt(look);
  const n = snaps.length;
  snaps.forEach((s, i) => {
    s.line.position.z += (s.goal - s.line.position.z) * (reduceMotion ? 1 : 0.12);
    const age = n - 1 - i;
    s.line.material.opacity = age === 0 ? 1 : Math.max(0.1, 0.75 * Math.pow(0.965, age));
  });
  stepLive(dt);
  updateAtom(dt);
  if (updateTeachers(dt)) dirty = true;
  renderer.render(scene, camera);
}
requestAnimationFrame(frame);

/* ---------- HUD and log ---------- */

let lastStep = -1, haveTarget = false, followLog = true;
const logEl = $("log");
logEl.addEventListener("scroll", () => {
  followLog = logEl.scrollTop + logEl.clientHeight >= logEl.scrollHeight - 24;
});

function renderLog(text) {
  const frag = document.createDocumentFragment();
  for (const line of text.split("\n")) {
    const span = document.createElement("span");
    if (/\*best|^Done\./.test(line)) span.className = "best";
    else if (/Traceback|Error|failed|Stopped/.test(line)) span.className = "err";
    else if (/^\s+(rendered|exported)/.test(line)) span.className = "dim";
    span.textContent = line + "\n";
    frag.append(span);
  }
  logEl.replaceChildren(frag);
  if (followLog) logEl.scrollTop = logEl.scrollHeight;
}

const ENDED = new Set(["done", "failed", "stopped", "cancelled"]);
let wasLive = false, notify = false;

function renderHud(d) {
  const s = d.summary, p = d.progress || {};
  const ended = !s.live && ENDED.has(s.phase);
  // A finished run says so in the tab title, so it's visible from another tab.
  document.title = !ended ? `${s.name}: Distill Monitor` : s.phase === "done" ? `✓ ${s.name} is done` : `${s.name}: ${s.phase}`;
  if (ended && wasLive && notify && "Notification" in window && Notification.permission === "granted") {
    new Notification(s.phase === "done" ? `${s.name} is done` : `${s.name} ${s.phase}`, { body: s.phase === "done" ? "Your model is ready to download." : "Open the monitor for details." });
  }
  wasLive = !!s.live || s.phase === "queued";
  const nam = Object.keys(d.urls || {}).find((n) => n.endsWith(".nam"));
  $("dlBtn").hidden = !nam;
  // Signed links last an hour and polling stops when a run ends, so fetch a fresh one on click.
  $("dlBtn").onclick = nam ? async () => {
    try { location.href = (await getJSON(`/api/runs/${encodeURIComponent(runName)}`)).urls[nam]; }
    catch { $("center").textContent = "Couldn't get the download link. Try again in a moment."; }
  } : null;
  $("notifyBtn").hidden = ended || !("Notification" in window) || Notification.permission === "denied";
  $("title").replaceChildren(s.name, Object.assign(document.createElement("small"), { textContent: d.recipe ? `${d.recipe.mode} · ${d.recipe.student}` : "" }));
  const phase = s.phase === "queued" ? "queued" : s.live ? p.phase || "starting" : s.phase;
  $("phase").textContent = { queued: "Queued", starting: "Starting", rendering: "Rendering amps", training: "Training", exporting: "Exporting", done: "Finished", stopped: "Stopped", failed: "Failed" }[phase] || phase;
  $("phase").className = "pill " + (s.live ? "live" : s.phase);
  $("sStep").textContent = p.phase === "training" || p.step ? `${(p.step || 0).toLocaleString()} / ${(p.steps || 0).toLocaleString()}` : p.phase === "rendering" ? `amps ${p.rendered || 0}/${p.teachers || "?"}` : "—";
  const best = d.report ? d.report.best_mean_val_esr : p.best;
  $("sBest").textContent = fmtEsr(best);
  const [bq, bt] = quality(best);
  $("sBestQ").className = "q " + bq; $("sBestQ").textContent = bt;
  $("sEta").textContent = s.live && p.phase === "training" ? fmtTime(p.eta) : s.live ? "…" : "—";
  const frac = p.phase === "rendering" ? (p.rendered || 0) / (p.teachers || 1) * 0.05 : p.steps ? p.step / p.steps : 0;
  $("bar").style.width = `${Math.round((s.phase === "done" && !s.live ? 1 : frac) * 100)}%`;
  $("stopBtn").hidden = !(s.live && p.phase === "training");
  if (!haveTarget) {
    $("center").textContent = p.phase === "rendering" ? `Running the amps through the training signal (${p.rendered || 0} of ${p.teachers || "?"})…` :
      s.phase === "queued" && s.waiting_on ? `Waiting for your run "${s.waiting_on}" to finish. This one starts right after.` :
      s.phase === "queued" ? `Waiting for a GPU: number ${s.queue_position || 1} in line…` :
      s.live && !p.phase ? "Starting on a GPU. The first snapshot appears once training begins…" :
      s.live ? "Waiting for the first snapshot…" :
      s.phase === "done" ? "This run has no snapshots to replay (it's older than the monitor, or its files were cleared after 30 days)." :
      "This run stopped before training began, so there's nothing to replay.";
  }
}

async function pickRun() {
  if (runName) return runName;
  const j = await getJSON("/api/runs");
  return j.running || (j.runs[0] && j.runs[0].name) || null;
}

// Snapshots and live frames are polled every second; the run's details (HUD, log) every third.
// Once the run has ended and its last snapshots are in, polling stops: only the replay of the
// final live frames keeps going, locally.
let ticks = 0, runLive = false, runEnded = false, finalFetched = false, gone = false, busy = false;
async function tick() {
  if (busy || gone) return; // a slow response: don't stack requests
  if (finalFetched) { if (live && !livePlaying()) endLive(); return; }
  busy = true;
  try {
    if (!runName) {
      runName = await pickRun();
      if (!runName) { $("center").textContent = "No runs yet. Start one from the dashboard."; return; }
    }
    const enc = encodeURIComponent(runName);
    if (ticks++ % 3 === 0 || !haveTarget) {
      const d = await getJSON(`/api/runs/${enc}`);
      renderHud(d);
      renderLog(d.log || "");
      runLive = !!d.summary.live;
      runEnded = !runLive && ENDED.has(d.summary.phase);
    }
    const liveQ = runLive && haveTarget ? `&live_after=${liveStep}` : "";
    const sn = await getJSON(`/api/runs/${enc}/snapshots?after=${haveTarget ? lastStep : -1}${liveQ}`);
    if (!haveTarget && sn.target) { buildTarget(sn.target); haveTarget = true; $("center").textContent = ""; }
    if (haveTarget) {
      for (const s of sn.snaps) if (s.step > lastStep) { addSnapshot(s); lastStep = s.step; }
      const frames = (sn.live || []).filter((f) => f.step > liveStep && Array.isArray(f.y) && f.y.length > 1);
      if (frames.length) {
        pushLive(frames, liveStep < 0);
        liveStep = frames[frames.length - 1].step;
        dirty = true;
      }
      if (!runLive && live && !livePlaying()) endLive();
      const last = snaps[snaps.length - 1];
      if (last && !live) showFrontEsr(last.esr);
    }
    if (runEnded) finalFetched = true;
  } catch (e) {
    if (e.message === "404") {
      gone = true;
      $("center").textContent = `No run called "${runName}". It may have been deleted, or the link is mistyped.`;
    } else {
      $("center").textContent = window.DISTILL_HOSTED ? "Reconnecting…" : "Lost connection to the dashboard. Is it still running?";
    }
  } finally {
    busy = false;
  }
}

$("stopBtn").addEventListener("click", async () => {
  $("stopBtn").disabled = true;
  await fetch("/api/stop", { method: "POST", headers: { "Content-Type": "application/json", "X-Distill": "1" }, body: JSON.stringify({ run: runName }) });
  setTimeout(() => ($("stopBtn").disabled = false), 4000);
});

// The pop-out has no browser toolbar, so offer a way back. Closing only works for a window the
// dashboard opened; a monitor opened directly (bookmark, new tab) goes to the dashboard instead.
function backToDashboard() {
  if (window.opener && !window.opener.closed) {
    window.opener.focus();
    window.close();
  }
  if (!window.closed) location.href = window.DISTILL_HOSTED ? "/app" : "/";
}
$("backBtn").addEventListener("click", backToDashboard);

$("notifyBtn").addEventListener("click", async () => {
  if (!notify && Notification.permission !== "granted") await Notification.requestPermission();
  notify = !notify && Notification.permission === "granted";
  $("notifyBtn").setAttribute("aria-pressed", String(notify));
  $("notifyBtn").querySelector(".lbl").textContent = notify ? "We'll notify you" : "Notify me";
});

// The training log lives in a drawer, closed by default so the scene gets the whole window.
const drawer = $("drawer"), logBtn = $("logBtn");
function setLog(open) {
  drawer.classList.toggle("open", open);
  document.body.classList.toggle("log-open", open);
  drawer.inert = !open;
  logBtn.setAttribute("aria-expanded", String(open));
  if (open) logEl.scrollTop = logEl.scrollHeight;
}
setLog(false);
logBtn.addEventListener("click", () => setLog(!drawer.classList.contains("open")));
$("logClose").addEventListener("click", () => { setLog(false); logBtn.focus(); });
addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if (drawer.classList.contains("open")) setLog(false);
  else backToDashboard();
});

tick();
setInterval(tick, 1000);
