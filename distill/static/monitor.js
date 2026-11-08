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
scene.fog = new THREE.Fog(0x0b0e10, 18, 44);
const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 200);

const FLOOR = -3.2;
const grid = new THREE.GridHelper(40, 40, 0x2a3a43, 0x141b1f);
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
  targetGroup.add(new THREE.Mesh(ribbonGeometry(t.target, 0.035, 0.14), ribbonMat(0xd4eef7, 0.12, true)));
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
  if (typeof s.esr === "number" && s.esr > 0) runBest = Math.min(runBest, s.esr);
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

const TEACHER_COLORS = ["#a4ddf2", "#ffb547", "#59d9a0", "#b79cff", "#e48cff", "#4f9dff", "#f2ea7a", "#93a3ad"]; // same as --t1..--t8; no reds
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
    const rad = Math.min(48, (HUB_SIZE * neuronMaterial.uniforms.scale.value) / d / 2) + 6;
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

/* ---------- neuron view: the student as a living link graph ----------
 * Each neuron is one channel of one layer. Training splits the output into every
 * neuron's exact contribution (Student.neuron_contributions) and records, per neuron,
 * the teacher it most resembles and its energy (shares.neuron_stats). The view lays them
 * out as a force-directed graph:
 *   hubs         one large node per amp, plus a red core for neurons not learned yet
 *   spokes       every neuron is tied to one hub: the core until it learns, then its amp
 *   layer links  each neuron feeds every neuron in the next layer of its array; two of those
 *                links are drawn (fixed per neuron), so the graph keeps the network's depth
 *                without turning into a solid mesh
 * How many neurons have learned follows the run's best error so far (on a log scale), strongest
 * first, so as the model closes in on the target the neurons rewire from the core to their amps
 * and the graph pulls apart into one coloured cluster per amp, and never loses one. Pulses run
 * from each amp down its spokes and on through the layer links. Hover a node to trace its links. */

let view = "wave", atom = null, lastSnapAt = -1e9;
let runBest = Infinity; // the run's best error so far, from every snapshot and the run's own best, even ones the atom never replays
const RED = new THREE.Color(0xff5c5c), WHITE = new THREE.Color(0xffffff);
const DONE_ESR = 0.015;   // a best error this low shows every neuron learned
const HUB_SIZE = 2.2, LINKS_PER = 2;
const PULSES = 140, TRAIL = 4, PULSE_RATE = 4, HOPS = 3; // pulses in flight, points per pulse, pulses a second per amp, layers a pulse can travel on
const GRAPH = { rep: 0.9, link: [1.6, 0.06], core: [1.4, 0.3], spoke: [2.2, 0.35], axis: 0.008, span: 10, tether: [5, 0.08] };

const nodeVertex = `
  attribute float size; attribute float alpha; attribute vec3 tint;
  varying vec3 vTint; varying float vAlpha;
  uniform float scale; uniform float k;
  void main() {
    vTint = tint; vAlpha = alpha;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = min(size * k * scale / -mv.z, 256.0);
    gl_Position = projectionMatrix * mv;
  }`;
// Node bodies: small lit spheres (a normal made up from the point's disc), drawn opaque so
// nearer nodes hide farther ones. `alpha` is brightness here, so hovering can dim the rest.
const neuronMaterial = new THREE.ShaderMaterial({
  uniforms: { scale: { value: 300 }, k: { value: 1 } },
  vertexShader: nodeVertex,
  fragmentShader: `
    varying vec3 vTint; varying float vAlpha;
    void main() {
      vec2 p = gl_PointCoord * 2.0 - 1.0; p.y = -p.y;
      float r2 = dot(p, p);
      if (r2 > 1.0) discard;
      vec3 n = vec3(p, sqrt(1.0 - r2)), L = normalize(vec3(-0.5, 0.65, 0.6));
      float diff = max(dot(n, L), 0.0);
      float spec = pow(max(dot(reflect(-L, n), vec3(0.0, 0.0, 1.0)), 0.0), 18.0);
      float rim = pow(1.0 - n.z, 3.0);
      vec3 c = vTint * (0.3 + 0.75 * diff + 0.7 * rim) + vec3(spec * 0.55);
      gl_FragColor = vec4(c * vAlpha, smoothstep(1.0, 0.8, r2));
    }`,
  alphaToCoverage: true,
});
// A soft halo around every node, added on top.
const glowMaterial = new THREE.ShaderMaterial({
  uniforms: { scale: neuronMaterial.uniforms.scale, k: { value: 3.4 } },
  vertexShader: nodeVertex,
  fragmentShader: `
    varying vec3 vTint; varying float vAlpha;
    void main() {
      float d = length(gl_PointCoord - 0.5) * 2.0;
      gl_FragColor = vec4(vTint, exp(-d * d * 6.0) * smoothstep(1.0, 0.5, d) * 0.4 * vAlpha);
    }`,
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
});
const sparkMaterial = new THREE.ShaderMaterial({
  uniforms: { scale: neuronMaterial.uniforms.scale, k: { value: 1 } },
  vertexShader: nodeVertex,
  fragmentShader: `
    varying vec3 vTint; varying float vAlpha;
    void main() {
      float d = length(gl_PointCoord - 0.5);
      float a = smoothstep(0.5, 0.0, d);
      gl_FragColor = vec4(mix(vTint, vec3(1.0), smoothstep(0.18, 0.0, d) * 0.6), vAlpha * a);
    }`,
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
});
// The links: hairlines shaded from one end's colour to the other's, added on top of each other,
// so the dense bundles into each hub glow.
const edgeMaterial = new THREE.ShaderMaterial({
  vertexShader: `
    attribute vec3 tint; attribute float alpha; varying vec3 vTint; varying float vAlpha;
    void main() { vTint = tint; vAlpha = alpha; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
  fragmentShader: `varying vec3 vTint; varying float vAlpha; void main() { gl_FragColor = vec4(vTint, vAlpha); }`,
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
});

// A fixed pseudo-random number per neuron and purpose, so the layout is the same on every visit.
const hash = (i, k) => { const x = Math.sin(i * 127.1 + k * 311.7) * 43758.5453; return x - Math.floor(x); };

function pointAttrs(geo, n) {
  for (const [key, w] of [["position", 3], ["tint", 3], ["size", 1], ["alpha", 1]]) {
    geo.setAttribute(key, new THREE.BufferAttribute(new Float32Array(n * w), w));
  }
  return geo;
}
function points(geo, material, renderOrder) {
  const p = new THREE.Points(geo, material);
  p.frustumCulled = false;
  p.renderOrder = renderOrder;
  return p;
}

function buildAtom(t) {
  const arr = t.neurons.array, N = arr.length, nT = teachers.length;
  // Runs recorded before layers were saved have no `layer`: every neuron then counts as one layer.
  const hasLayers = Array.isArray(t.neurons.layer) && t.neurons.layer.length === N;
  const lay = hasLayers ? t.neurons.layer : arr.map(() => 0);
  const CORE = N + nT, M = N + nT + 1;
  // Depth through the network, 0 at the input to 1 at the output: arrays in order, layers within each.
  const nArr = Math.max(...arr) + 1;
  const layersIn = Array.from({ length: nArr }, () => 1);
  for (let i = 0; i < N; i++) layersIn[arr[i]] = Math.max(layersIn[arr[i]], lay[i] + 1);
  const offset = layersIn.map((_, a) => layersIn.slice(0, a).reduce((s, v) => s + v, 0));
  const total = offset[nArr - 1] + layersIn[nArr - 1];
  const depth = new Float32Array(N), chan = new Int16Array(N), groups = new Map();
  for (let i = 0; i < N; i++) {
    depth[i] = total > 1 ? (offset[arr[i]] + lay[i]) / (total - 1) : 0.5;
    const key = `${arr[i]}:${lay[i]}`;
    if (!groups.has(key)) groups.set(key, []);
    chan[i] = groups.get(key).length;
    groups.get(key).push(i);
  }
  // Layer links. An array's last layer feeds the next array (through its head).
  const links = [], out = Array.from({ length: N }, () => []), nbr = Array.from({ length: N }, () => []);
  for (let i = 0; i < N; i++) {
    const a = arr[i], l = lay[i];
    const next = groups.get(`${a}:${l + 1}`) || (l === layersIn[a] - 1 ? groups.get(`${a + 1}:0`) : null);
    if (!next) continue;
    const picks = new Set();
    for (let k = 0; picks.size < Math.min(LINKS_PER, next.length) && k < 8; k++) picks.add(next[Math.floor(hash(i, 7 + k) * next.length)]);
    for (const j of picks) { out[i].push([j, links.length / 2]); nbr[i].push(j); nbr[j].push(i); links.push(i, j); }
  }
  const nLinks = links.length / 2, E = nLinks + N;
  // Start compact: neurons in a small ball, the amps on a ring around it. The graph then opens up.
  const pos = new Float32Array(M * 3);
  for (let i = 0; i < M; i++) {
    const hub = i >= N && i < CORE;
    const th = hub ? (2 * Math.PI * (i - N)) / nT : hash(i, 20) * Math.PI * 2;
    const ph = hub ? Math.PI / 2 : Math.acos(2 * hash(i, 21) - 1), r = hub ? 6 : i < N ? 1.2 * Math.cbrt(hash(i, 22)) : 0;
    pos[i * 3] = r * Math.sin(ph) * Math.cos(th); pos[i * 3 + 1] = r * Math.cos(ph); pos[i * 3 + 2] = r * Math.sin(ph) * Math.sin(th);
  }
  const charge = new Float32Array(M).fill(1);
  charge.fill(16, N, CORE); charge[CORE] = 8;
  const nodeGeo = pointAttrs(new THREE.BufferGeometry(), M);
  const edgeGeo = new THREE.BufferGeometry();
  edgeGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(E * 6), 3));
  edgeGeo.setAttribute("tint", new THREE.BufferAttribute(new Float32Array(E * 6), 3));
  edgeGeo.setAttribute("alpha", new THREE.BufferAttribute(new Float32Array(E * 2), 1));
  const bodies = points(nodeGeo, neuronMaterial, 3), glows = points(nodeGeo, glowMaterial, 4);
  const edges = new THREE.LineSegments(edgeGeo, edgeMaterial);
  edges.frustumCulled = false;
  edges.renderOrder = 2;
  const sparks = points(pointAttrs(new THREE.BufferGeometry(), PULSES * TRAIL), sparkMaterial, 5);
  const group = new THREE.Group();
  group.add(bodies, edges, glows, sparks);
  scene.add(group);
  const color = Array.from({ length: M }, (_, i) => (i >= N && i < CORE ? new THREE.Color(TEACHER_COLORS[(i - N) % 8]) : RED.clone()));
  atom = {
    group, bodies, glows, edges, sparks, N, nT, M, CORE, arr, lay, hasLayers, chan, depth, nArr,
    links: Int32Array.from(links), nLinks, out, nbr, pos, vel: new Float32Array(M * 3), force: new Float32Array(M * 3), charge,
    hubOf: new Int32Array(N).fill(CORE), heat: 1, wake: 1, axis: 0, fit: [7, 5], fitScale: 0,
    anchorPos: teachers.map(() => new THREE.Vector3()), anchorGlow: new Float32Array(nT), due: new Float32Array(nT),
    aim: { t: new Int16Array(N), m: new Float32Array(N), g: new Float32Array(N), s: null },
    grow: new Float32Array(N), flash: new Float32Array(M), edgeGlow: new Float32Array(E), best: Infinity, byTeacher: teachers.map(() => []),
    color, size: new Float32Array(N).fill(0.45),
    pulse: { from: new Int32Array(PULSES), to: new Int32Array(PULSES), edge: new Int32Array(PULSES), ti: new Int16Array(PULSES),
      hop: new Int8Array(PULSES), u: new Float32Array(PULSES).fill(2), v: new Float32Array(PULSES) },
    drift: 0, simDue: 0, applied: 0, counts: [0], shown: [0], mouse: null, hover: -1, hl: null,
  };
  for (let n = 0; n < 90; n++) simulate(1 - n / 120);
  $("viewSeg").hidden = false;
  setView(readView());
}

// One step of the layout: every node pushes the others away, links and spokes pull like springs,
// a weak pull lines the layers up along the screen's long side, and a little gravity keeps it all
// together. `alpha` is the step size, high while the graph rearranges and low once it settles.
function simulate(alpha) {
  const { pos, vel, force: F, charge: q, M, N, CORE, hubOf, links, nLinks } = atom;
  F.fill(0);
  for (let i = 0; i < M; i++) {
    const xi = pos[i * 3], yi = pos[i * 3 + 1], zi = pos[i * 3 + 2], qi = q[i] * GRAPH.rep;
    for (let j = i + 1; j < M; j++) {
      const dx = xi - pos[j * 3], dy = yi - pos[j * 3 + 1], dz = zi - pos[j * 3 + 2];
      const d2 = dx * dx + dy * dy + dz * dz + 0.04;
      if (d2 > 400) continue;
      const f = (qi * q[j]) / (d2 * Math.sqrt(d2));
      F[i * 3] += dx * f; F[i * 3 + 1] += dy * f; F[i * 3 + 2] += dz * f;
      F[j * 3] -= dx * f; F[j * 3 + 1] -= dy * f; F[j * 3 + 2] -= dz * f;
    }
  }
  const spring = (i, j, rest, k) => {
    const dx = pos[j * 3] - pos[i * 3], dy = pos[j * 3 + 1] - pos[i * 3 + 1], dz = pos[j * 3 + 2] - pos[i * 3 + 2];
    const d = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1e-3, f = (k * (d - rest)) / d;
    F[i * 3] += dx * f; F[i * 3 + 1] += dy * f; F[i * 3 + 2] += dz * f;
    F[j * 3] -= dx * f; F[j * 3 + 1] -= dy * f; F[j * 3 + 2] -= dz * f;
  };
  for (let e = 0; e < nLinks; e++) spring(links[e * 2], links[e * 2 + 1], GRAPH.link[0], GRAPH.link[1]);
  // Each amp is loosely tethered to the core, so one with no neurons yet stays in view.
  for (let h = N; h < CORE; h++) spring(h, CORE, GRAPH.tether[0], GRAPH.tether[1]);
  // The core pushes less as it empties, so the finished graph closes up around it.
  q[CORE] = 1 + 7 * (1 - atom.counts[0] / N);
  for (let i = 0; i < N; i++) {
    const h = hubOf[i], [rest, k] = h === CORE ? GRAPH.core : GRAPH.spoke;
    spring(i, h, rest * (1.25 - 0.5 * atom.aim.m[i]), k);
    F[i * 3 + atom.axis] += ((atom.depth[i] - 0.5) * GRAPH.span - pos[i * 3 + atom.axis]) * GRAPH.axis;
  }
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < M; i++) {
    const g = i < N ? 0.012 : i === CORE ? 0.15 : 0.03;
    for (let c = 0; c < 3; c++) {
      const o = i * 3 + c;
      let v = (vel[o] + (F[o] - pos[o] * g) * alpha) * 0.55;
      v = Math.max(-0.6, Math.min(0.6, v));
      vel[o] = v; pos[o] += v;
    }
    cx += pos[i * 3]; cy += pos[i * 3 + 1]; cz += pos[i * 3 + 2];
  }
  cx /= M; cy /= M; cz /= M;
  for (let i = 0; i < M; i++) { pos[i * 3] -= cx; pos[i * 3 + 1] -= cy; pos[i * 3 + 2] -= cz; }
}

const smooth = (a, b, x) => { const u = Math.min(1, Math.max(0, (x - a) / (b - a))); return u * u * (3 - 2 * u); };
// Snapshots can arrive in a burst (the first steps are recorded densely, and opening the
// monitor mid-run delivers everything since). The atom takes them one at a time so the
// growth plays out instead of jumping.
const atomQueue = [], ATOM_STEP_MS = 260;

// How far along the run is, from its best error so far: 0 at an error of 1, 1 at DONE_ESR.
const progressOf = (e) => (Number.isFinite(e) && e > 0 ? Math.min(1, Math.max(0, Math.log10(Math.min(e, 1)) / Math.log10(DONE_ESR))) : 0);

function atomSnapshot(s) {
  atom.best = Math.min(atom.best, runBest);
  if (!s.neurons) return;
  const { t, m } = s.neurons, N = atom.N, g = atom.aim.g;
  const lit = Math.floor(progressOf(atom.best) * N);
  // Learned neurons stay learned; the rest learn in order of energy, strongest first.
  const order = Array.from({ length: N }, (_, i) => i).sort((a, b) => (g[b] >= 0.5) - (g[a] >= 0.5) || m[b] - m[a]);
  order.forEach((i, r) => { if (r < lit) g[i] = 1; });
  let mmax = 1e-9;
  for (let i = 0; i < N; i++) mmax = Math.max(mmax, m[i]);
  atom.byTeacher = teachers.map(() => []);
  atom.aim.s = Array.isArray(s.neurons.s) && s.neurons.s.length === N ? s.neurons.s : null;
  let learned = 0, rewired = 0;
  for (let i = 0; i < N; i++) {
    atom.aim.t[i] = t[i];
    atom.aim.m[i] = Math.sqrt(Math.max(0, m[i]) / mmax);
    const hub = g[i] >= 0.5 ? N + (t[i] % atom.nT) : atom.CORE;
    if (hub !== atom.hubOf[i]) { atom.hubOf[i] = hub; rewired++; }
    if (g[i] >= 0.5) { learned++; atom.byTeacher[t[i] % atom.nT]?.push(i); }
  }
  // Rewiring shakes the layout up a little, more the more neurons moved.
  if (rewired) atom.heat = Math.max(atom.heat, Math.min(0.7, 0.2 + rewired / N));
  atom.counts = [learned];
  if (atom.hover >= 0) setHover(atom.hover); // refresh the tooltip and highlight after a rewire
  lastSnapAt = performance.now();
  dirty = true;
}

// A target for a pulse from teacher `ti`: one of its learned neurons, or, while it has none,
// a neuron still in the red core.
function sparkTarget(ti) {
  const own = atom.byTeacher[ti];
  if (own && own.length) return own[Math.floor(Math.random() * own.length)];
  const red = [];
  for (let i = 0; i < atom.N; i++) if (atom.aim.g[i] < 0.5) red.push(i);
  return red.length ? red[Math.floor(Math.random() * red.length)] : Math.floor(Math.random() * atom.N);
}

// Hover: the node under the mouse, if any, and the set it lights up (itself, its hub and its
// layer links; for a hub, every neuron on it).
const pickV = new THREE.Vector3();
function pickNode() {
  const m = atom.mouse, r = canvas.getBoundingClientRect(), A = atom.bodies.geometry.attributes;
  let best = -1, bestD = Infinity;
  for (let i = 0; i < atom.M; i++) {
    pickV.fromArray(A.position.array, i * 3).applyMatrix4(atom.group.matrixWorld);
    const dist = pickV.distanceTo(camera.position);
    pickV.project(camera);
    if (pickV.z > 1) continue;
    const sx = ((pickV.x + 1) / 2) * r.width, sy = ((1 - pickV.y) / 2) * r.height;
    // The point size is in device pixels and the mouse in CSS pixels.
    const rad = Math.max(6, (A.size.array[i] * neuronMaterial.uniforms.scale.value) / renderer.getPixelRatio() / dist / 2) + 3;
    const d = Math.hypot(sx - m.x, sy - m.y);
    if (d < rad && d / rad + dist * 0.001 < bestD) { bestD = d / rad + dist * 0.001; best = i; }
  }
  return best;
}
function setHover(i) {
  atom.hover = i;
  const tip = $("ntip");
  if (i < 0) { atom.hl = null; tip.hidden = true; return; }
  const hl = new Uint8Array(atom.M), N = atom.N;
  hl[i] = 1;
  let html;
  if (i < N) {
    hl[atom.hubOf[i]] = 1;
    for (const j of atom.nbr[i]) hl[j] = 1;
    const block = atom.nArr > 1 ? ` of block ${atom.arr[i] + 1}` : "";
    const learned = atom.aim.g[i] >= 0.5, who = teachers[atom.aim.t[i] % atom.nT]?.label ?? "";
    const share = atom.aim.s ? ` · supplies ${(Math.max(0, atom.aim.s[i]) * 100).toFixed(1)}% of the target` : "";
    const where = atom.hasLayers ? `Layer ${atom.lay[i] + 1}${block} · channel ${atom.chan[i] + 1}` : `Neuron ${atom.chan[i] + 1}${block}`;
    html = `<b>${where}</b><span>${learned ? `Learned · sounds most like ${esc(who)}` : "Not learned yet"}${share}</span>`;
  } else {
    let n = 0;
    for (let j = 0; j < N; j++) if (atom.hubOf[j] === i) { hl[j] = 1; n++; }
    html = i === atom.CORE ? `<b>Not learned yet</b><span>${n} neuron${n === 1 ? "" : "s"} waiting in the core</span>`
      : `<b>${esc(teachers[i - N].label)}</b><span>${n} neuron${n === 1 ? "" : "s"} learned from this amp</span>`;
  }
  atom.hl = hl;
  tip.innerHTML = html;
  tip.hidden = false;
}
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
canvas.addEventListener("pointermove", (e) => {
  if (!atom || view !== "atom" || e.pointerType !== "mouse" || e.buttons) { if (atom && atom.mouse) { atom.mouse = null; atom.moved = true; } return; }
  const r = canvas.getBoundingClientRect();
  atom.mouse = { x: e.clientX - r.left, y: e.clientY - r.top };
  atom.moved = true;
  noteInput(); // draws at the capped interactive rate, not once per mouse event
});
canvas.addEventListener("pointerleave", () => { if (atom) { atom.mouse = null; atom.moved = true; dirty = true; } });

const tmpColor = new THREE.Color(), teacherColor = new THREE.Color();
function updateAtom(dt) {
  if (!atom) return;
  const nowMs = performance.now();
  // With reduced motion nothing animates (frames draw only on change), so take them all at once.
  if (reduceMotion) while (atomQueue.length) atomSnapshot(atomQueue.shift());
  else if (atomQueue.length && nowMs - atom.applied >= ATOM_STEP_MS) { atom.applied = nowMs; atomSnapshot(atomQueue.shift()); }
  if (view !== "atom") return;
  const k = reduceMotion ? 1 : 1 - Math.exp(-dt / 400), sec = dt / 1000;
  const w = atom.wake; // eases to 0 before the monitor goes to sleep, so motion settles instead of freezing
  const still = reduceMotion ? 0 : 1;
  const { N, nT, M, CORE, pos } = atom;
  // Layout: with reduced motion, settle at once; otherwise one step a frame, hotter after a rewire.
  if (reduceMotion) { if (atom.heat > 0.05) { for (let n = 0; n < 150; n++) simulate(0.6 * (1 - n / 150)); atom.heat = 0; } }
  else {
    atom.heat *= Math.exp(-sec / 2.5);
    // Steps at a fixed 30 a second, whatever the frame rate, so the graph moves at the same speed everywhere.
    atom.simDue = Math.min(atom.simDue + dt / 33, 2);
    while (atom.simDue >= 1) { atom.simDue -= 1; if (w > 0.01) simulate(Math.max(atom.heat, 0.06) * w); }
  }
  atom.drift += sec * w * still;
  // Free float: the whole graph sways, bobs and turns slowly.
  const d = atom.drift;
  atom.group.position.set(0.3 * Math.sin(d * 0.31), 0.25 * Math.sin(d * 0.47 + 1.3), 0.2 * Math.sin(d * 0.23 + 2.1));
  atom.group.rotation.set(0.12 * Math.sin(d * 0.19), 0.4 * Math.sin(d * 0.06), 0.06 * Math.sin(d * 0.27 + 0.7));
  // Scale the layout to fill the space the HUD leaves free, whatever shape it settles into.
  let ex = 1e-3, ey = 1e-3;
  for (let i = 0; i < M; i++) {
    if (i === CORE && atom.counts[0] === N) continue; // an empty core is a speck: don't frame for it
    ex = Math.max(ex, Math.hypot(pos[i * 3], pos[i * 3 + 2]));
    // The camera looks down a little, so depth shows up on screen as height too.
    ey = Math.max(ey, Math.abs(pos[i * 3 + 1]) + 0.35 * Math.abs(pos[i * 3 + 2]));
  }
  const fs = Math.min(atom.fit[0] / ex, atom.fit[1] / ey);
  atom.fitScale = atom.fitScale ? atom.fitScale + (fs - atom.fitScale) * (reduceMotion ? 1 : Math.min(1, k * 0.6)) : fs;
  atom.group.scale.setScalar(atom.fitScale);
  atom.group.updateMatrixWorld();

  for (let i = 0; i < nT; i++) {
    atom.anchorPos[i].fromArray(pos, (N + i) * 3).applyMatrix4(atom.group.matrixWorld); // world space, for the labels
    atom.anchorGlow[i] *= Math.exp(-sec * 6);
  }
  if (atom.moved) {
    atom.moved = false;
    const h = atom.mouse ? pickNode() : -1;
    if (h !== atom.hover) setHover(h);
  }
  if (atom.hover >= 0 && atom.mouse) {
    const tip = $("ntip");
    const W = free ? free.W : canvas.clientWidth, H = free ? free.H : canvas.clientHeight;
    const tx = Math.max(8, Math.min(atom.mouse.x + 16, W - tip.offsetWidth - 8));
    const ty = atom.mouse.y + 18 + tip.offsetHeight > H - 8 ? atom.mouse.y - 12 - tip.offsetHeight : atom.mouse.y + 18;
    tip.style.transform = `translate(${tx}px, ${Math.max(8, ty)}px)`;
  }
  const hl = atom.hl;

  // Nodes: colour eases from red to the amp's colour as a neuron learns; size follows its energy.
  const P = atom.bodies.geometry.attributes;
  P.position.array.set(pos);
  const tint = P.tint.array, size = P.size.array, alpha = P.alpha.array;
  for (let i = 0; i < M; i++) {
    const o = i * 3;
    atom.flash[i] *= Math.exp(-sec * 5);
    if (i < N) {
      atom.grow[i] += (atom.aim.g[i] - atom.grow[i]) * (reduceMotion ? 1 : k * 0.5);
      const gr = atom.grow[i];
      teacherColor.set(TEACHER_COLORS[atom.aim.t[i] % 8]).lerp(WHITE, 0.08);
      atom.color[i].lerp(tmpColor.copy(RED).lerp(teacherColor, smooth(0.15, 0.85, gr)), k);
      atom.size[i] += (0.42 + 0.95 * atom.aim.m[i] * (0.35 + 0.65 * gr) - atom.size[i]) * k;
      size[i] = atom.size[i] * (1 + 0.5 * atom.flash[i]);
      alpha[i] = 0.8 + 0.2 * gr + 0.5 * atom.flash[i];
    } else if (i < CORE) {
      size[i] = HUB_SIZE * (0.9 + 0.2 * atom.anchorGlow[i - N]);
      alpha[i] = 1 + 0.3 * atom.anchorGlow[i - N];
    } else {
      // The core shrinks as it empties.
      const left = 1 - atom.shown[0] / N;
      size[i] = 0.5 + 1.2 * left;
      alpha[i] = 0.6 + 0.4 * left;
    }
    if (hl && !hl[i]) alpha[i] *= 0.18;
    tint[o] = atom.color[i].r; tint[o + 1] = atom.color[i].g; tint[o + 2] = atom.color[i].b;
  }

  // Links: layer links first, then one spoke per neuron to its hub.
  const Eg = atom.edges.geometry.attributes, ep = Eg.position.array, et = Eg.tint.array, ea = Eg.alpha.array;
  const eg = atom.edgeGlow, { links, nLinks } = atom;
  const edge = (e, a, b, base) => {
    eg[e] *= Math.exp(-sec * 3);
    const o = e * 6;
    ep[o] = pos[a * 3]; ep[o + 1] = pos[a * 3 + 1]; ep[o + 2] = pos[a * 3 + 2];
    ep[o + 3] = pos[b * 3]; ep[o + 4] = pos[b * 3 + 1]; ep[o + 5] = pos[b * 3 + 2];
    const ca = atom.color[a], cb = atom.color[b];
    et[o] = ca.r; et[o + 1] = ca.g; et[o + 2] = ca.b; et[o + 3] = cb.r; et[o + 4] = cb.g; et[o + 5] = cb.b;
    let al = base + 0.55 * eg[e];
    if (hl) al = hl[a] && hl[b] && (a === atom.hover || b === atom.hover || atom.hover >= N) ? Math.max(0.5, al) : al * 0.15;
    ea[e * 2] = ea[e * 2 + 1] = al;
  };
  for (let e = 0; e < nLinks; e++) {
    const a = links[e * 2], b = links[e * 2 + 1];
    edge(e, a, b, 0.09 + 0.06 * Math.min(atom.grow[a], atom.grow[b]));
  }
  for (let i = 0; i < N; i++) edge(nLinks + i, i, atom.hubOf[i], atom.hubOf[i] === CORE ? 0.12 : 0.16 + 0.2 * atom.aim.m[i]);

  // Pulses: each amp keeps firing at its neurons. A pulse is a short comet of points; when it
  // reaches a neuron it lights it up, and often carries on down a layer link.
  const pl = atom.pulse, Q = atom.sparks.geometry.attributes;
  const spos = Q.position.array, stint = Q.tint.array, ssize = Q.size.array, salpha = Q.alpha.array;
  if (nT && still) {
    for (let ti = 0; ti < nT; ti++) {
      atom.due[ti] = Math.min(atom.due[ti] + sec * PULSE_RATE * w, 3);
      while (atom.due[ti] >= 1) {
        atom.due[ti] -= 1;
        const slot = pl.u.findIndex((u) => u >= 1);
        if (slot < 0) break;
        const to = sparkTarget(ti);
        pl.ti[slot] = ti; pl.from[slot] = N + ti; pl.to[slot] = to; pl.hop[slot] = 0;
        pl.edge[slot] = atom.hubOf[to] === N + ti ? nLinks + to : -1;
        pl.u[slot] = 0; pl.v[slot] = 0.8 + 0.5 * Math.random();
        atom.anchorGlow[ti] = 1;
      }
    }
  }
  for (let s = 0; s < PULSES; s++) {
    const alive = pl.u[s] < 1;
    if (alive) {
      pl.u[s] += sec * pl.v[s] * (pl.hop[s] ? 1.6 : 1);
      if (pl.edge[s] >= 0) eg[pl.edge[s]] = Math.max(eg[pl.edge[s]], 0.6 * (1 - pl.hop[s] / (HOPS + 1)));
      if (pl.u[s] >= 1) {
        const n = pl.to[s], next = atom.out[n] || [];
        atom.flash[n] = Math.max(atom.flash[n], 1 - pl.hop[s] * 0.25);
        if (still && pl.hop[s] < HOPS && next.length && Math.random() < 0.65) {
          const [j, e] = next[Math.floor(Math.random() * next.length)];
          pl.from[s] = n; pl.to[s] = j; pl.edge[s] = e; pl.hop[s]++; pl.u[s] = 0;
        }
      }
    }
    const a = pl.from[s] * 3, b = pl.to[s] * 3, hop = pl.hop[s];
    teacherColor.set(TEACHER_COLORS[(nT ? pl.ti[s] % nT : 0) % 8]).lerp(WHITE, 0.35);
    // Fades out with the wake easing, so no pulse is left hanging in mid-air when drawing stops.
    const u0 = pl.u[s], fade = pl.u[s] >= 1 ? 0 : Math.min(1, w * 3) * Math.min(1, u0 * 8 + (hop ? 1 : 0)) * (u0 > 0.9 ? (1 - u0) / 0.1 : 1);
    for (let j = 0; j < TRAIL; j++) {
      const o = s * TRAIL + j, u = Math.max(0, Math.min(1, u0 - j * 0.05));
      spos[o * 3] = pos[a] + (pos[b] - pos[a]) * u;
      spos[o * 3 + 1] = pos[a + 1] + (pos[b + 1] - pos[a + 1]) * u;
      spos[o * 3 + 2] = pos[a + 2] + (pos[b + 2] - pos[a + 2]) * u;
      stint[o * 3] = teacherColor.r; stint[o * 3 + 1] = teacherColor.g; stint[o * 3 + 2] = teacherColor.b;
      ssize[o] = (0.55 - 0.1 * j) * (1 - 0.15 * hop);
      salpha[o] = fade * (1 - j * 0.24) * (1 - 0.2 * hop) * (hl ? 0.3 : 1);
    }
  }
  for (const key of ["position", "tint", "size", "alpha"]) {
    P[key].needsUpdate = true;
    Q[key].needsUpdate = true;
  }
  for (const key of ["position", "tint", "alpha"]) Eg[key].needsUpdate = true;
  neuronMaterial.uniforms.scale.value = 300 * renderer.getPixelRatio() * ((free ? free.H : canvas.clientHeight) / 780);
  // The count eases toward the latest snapshot instead of jumping.
  const next = atom.shown[0] + (atom.counts[0] - atom.shown[0]) * k;
  const changed = Math.round(next) !== Math.round(atom.shown[0]);
  atom.shown[0] = Math.abs(atom.counts[0] - next) < 0.5 ? atom.counts[0] : next;
  if (changed || !$("neuronCounts").textContent) {
    $("neuronCounts").textContent = `${atom.N} neurons · ${Math.round(atom.shown[0])} learned`;
  }
}

// Neurons or Waveform. The waterfall, its grid and the teacher arc belong to the waveform
// view; the atom to the neurons view. Remembered per browser.
function readView() { try { return localStorage.getItem("distill-monitor-view") || "atom"; } catch { return "atom"; } }
function setView(v) {
  view = atom ? v : "wave";
  if (atom) { atom.mouse = null; setHover(-1); }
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
// The idle sway turns the view a little while nobody touches it. Input folds the sway shown
// into the angle, so the view never jumps when the mouse arrives; the sway then eases back in.
let swayShown = 0, swayT = 0; // swayT: sway clock, advanced only on drawn frames
const SWAY_AFTER_MS = 4000, SWAY_EASE_MS = 3000;
function noteInput() { az += swayShown; swayShown = 0; lastInput = performance.now(); }
const look = new THREE.Vector3(0, -0.6, -2.5);
canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId);
  noteInput();
  const sx = e.clientX, sy = e.clientY, e0 = el;
  let a0 = az;
  const move = (m) => {
    a0 += swayShown; swayShown = 0; // a still hold long enough for the sway to return: keep it
    az = a0 - (m.clientX - sx) * 0.006;
    el = Math.max(-0.1, Math.min(1.2, e0 + (m.clientY - sy) * 0.005));
    noteInput();
    dirty = true;
  };
  const up = () => { canvas.removeEventListener("pointermove", move); canvas.removeEventListener("pointerup", up); };
  canvas.addEventListener("pointermove", move);
  canvas.addEventListener("pointerup", up);
});
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  zoom = Math.max(0.45, Math.min(2, zoom * (1 + e.deltaY * 0.001)));
  noteInput();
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
  const ext = view === "atom" ? (portrait ? [7.9, 7.4] : [9.4, 6.4]) : teachers.length ? (portrait ? [12.4, 7.2] : [13.4, 7.4]) : [8.2, 4.4];
  const t = Math.tan((38 / 2) * (Math.PI / 180));
  const fh = Math.max(0.2, (bottom - top) / r.height), fw = Math.max(0.2, (right - left) / r.width);
  // The graph's layers run along the screen's long side, and it is scaled to fill the free area.
  if (atom) {
    const axis = portrait ? 1 : 0;
    if (atom.axis !== axis) { atom.axis = axis; atom.heat = Math.max(atom.heat, 0.8); }
    atom.fit = [ext[0] * 0.9, ext[1] * 0.85];
  }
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
  const idle = now - lastInput > SWAY_AFTER_MS && !reduceMotion && awake;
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
  // The sway runs on its own clock that only moves on drawn frames (dt is capped), so a redraw
  // while asleep or a wake by snapshot carries on from where it stopped instead of jumping.
  swayT += dt;
  swayShown = reduceMotion ? 0 : Math.sin(swayT / 9000) * 0.14 * smooth(0, 1, (now - lastInput - SWAY_AFTER_MS) / SWAY_EASE_MS);
  const a = az + swayShown;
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
  if (typeof best === "number" && best > 0) runBest = Math.min(runBest, best);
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
// A background tab checks only the run's status, every 10 s: enough for "Notify me", and far
// fewer requests than once a second from every monitor left open (many users at once).
// Timed by the clock: Chrome slows a long-hidden tab's timers to once a minute.
const HIDDEN_EVERY_MS = 10000;
let hiddenPolledAt = 0;
async function tick() {
  if (busy || gone) return; // a slow response: don't stack requests
  if (finalFetched) { if (live && !livePlaying()) endLive(); return; }
  const hidden = document.hidden;
  if (!hidden) hiddenPolledAt = 0;
  else if (Date.now() - hiddenPolledAt < HIDDEN_EVERY_MS) return;
  else hiddenPolledAt = Date.now();
  busy = true;
  try {
    if (!runName) {
      runName = await pickRun();
      if (!runName) { $("center").textContent = "No runs yet. Start one from the dashboard."; return; }
    }
    const enc = encodeURIComponent(runName);
    if (ticks++ % 3 === 0 || !haveTarget || hidden) {
      const d = await getJSON(`/api/runs/${enc}`);
      renderHud(d);
      renderLog(d.log || "");
      runLive = !!d.summary.live;
      runEnded = !runLive && ENDED.has(d.summary.phase);
    }
    if (hidden && haveTarget && !runEnded) return; // the scene catches up when the tab is shown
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
