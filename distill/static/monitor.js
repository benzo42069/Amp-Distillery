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
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setClearColor(0x000000, 0);
const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0x0d0f13, 18, 44);
const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 200);

const FLOOR = -3.2;
const grid = new THREE.GridHelper(40, 40, 0x2c3546, 0x161a22);
grid.position.set(0, FLOOR, -12);
scene.add(grid);

const world = new THREE.Group();
scene.add(world);

const GOOD = new THREE.Color(0x4cd38a), MID = new THREE.Color(0xf5c04a), BAD = new THREE.Color(0xff6363);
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
function ribbonGeometry(values, z, halfWidth, s = scale) {
  const n = values.length, pos = new Float32Array(n * 6), idx = [];
  const pt = (i) => [xs(i, n), clampY(values[i] * s)];
  for (let i = 0; i < n; i++) {
    const [x0, y0] = pt(Math.max(0, i - 1)), [x1, y1] = pt(Math.min(n - 1, i + 1)), [x, y] = pt(i);
    const dx = x1 - x0, dy = y1 - y0, len = Math.hypot(dx, dy) || 1;
    const nx = (-dy / len) * halfWidth, ny = (dx / len) * halfWidth;
    pos.set([x + nx, y + ny, z, x - nx, y - ny, z], i * 6);
    if (i < n - 1) idx.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2);
  }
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
  targetGroup.add(new THREE.Mesh(ribbonGeometry(t.target, 0.035, 0.14), ribbonMat(0xbcd6ff, 0.12, true)));
  targetGroup.add(new THREE.Mesh(ribbonGeometry(t.target, 0.04, 0.03), ribbonMat(0xffffff)));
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
  targetGroup.add(new THREE.Line(ig, new THREE.LineBasicMaterial({ color: 0x5b6372 })));
  world.add(targetGroup);
  // Difference bars between target and the newest snapshot.
  const rg = new THREE.BufferGeometry();
  rg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(Math.ceil(n / 4) * 6), 3));
  residual = new THREE.LineSegments(rg, new THREE.LineBasicMaterial({ color: 0xff6363, transparent: true, opacity: 0.4 }));
  world.add(residual);
  // The same difference as bars standing on the floor in front of the waves: one quad per bar.
  const nb = Math.ceil(n / BAR_EVERY), bg = new THREE.BufferGeometry(), bidx = [];
  for (let k = 0; k < nb; k++) bidx.push(4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 1, 4 * k + 3, 4 * k + 2);
  bg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(nb * 12), 3));
  bg.setIndex(bidx);
  floorBars = new THREE.Mesh(bg, ribbonMat(0xff6363, 0.8));
  world.add(floorBars);
  dirty = true;
  $("tLabel").textContent = t.label === "blend" ? "the amps mixed" : t.label;
}

function addSnapshot(s) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(linePositions(s.y, 0), 3));
  const mat = new THREE.LineBasicMaterial({ color: esrColor(s.esr), transparent: true, opacity: 1 });
  const line = new THREE.Line(g, mat);
  line.position.z = 0;
  world.add(line);
  // Only the newest output gets a ribbon; it rides along with its line as it slides back.
  if (newest) { newest.parent.remove(newest); newest.geometry.dispose(); newest.material.dispose(); }
  newest = new THREE.Mesh(ribbonGeometry(s.y, 0, 0.022), ribbonMat(esrColor(s.esr)));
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
  // Residual against the newest output.
  const p = residual.geometry.attributes.position.array, n = targetValues.length;
  for (let k = 0, i = 0; i < n; i += 4, k++) {
    const x = xs(i, n);
    p.set([x, clampY(targetValues[i] * scale), 0.02, x, clampY(s.y[i] * scale), 0.02], k * 6);
  }
  residual.geometry.attributes.position.needsUpdate = true;
  const b = floorBars.geometry.attributes.position.array, bw = (W / n) * BAR_EVERY * 0.32;
  for (let k = 0, i = 0; i < n; i += BAR_EVERY, k++) {
    const x = xs(i, n), h = Math.min(1.4, Math.abs(s.y[i] - targetValues[i]) * scale * 2);
    b.set([x - bw, FLOOR, BAR_Z, x + bw, FLOOR, BAR_Z, x - bw, FLOOR + h, BAR_Z, x + bw, FLOOR + h, BAR_Z], k * 12);
  }
  floorBars.geometry.attributes.position.needsUpdate = true;
}

/* ---------- camera: drag to orbit, wheel to zoom, gentle sway ---------- */

let az = -0.5, el = 0.3, radius = 21, fit = 1, lastInput = -1e9;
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
  radius = Math.max(8, Math.min(40, radius * (1 + e.deltaY * 0.001)));
  lastInput = performance.now();
  dirty = true;
}, { passive: false });

function resize() {
  const r = canvas.parentElement.getBoundingClientRect();
  renderer.setSize(r.width, r.height, false);
  camera.aspect = r.width / Math.max(r.height, 1);
  camera.updateProjectionMatrix();
  // Portrait windows (phones) see less width, so pull the camera back until the excerpt fits.
  fit = Math.max(1, 1.1 / camera.aspect);
  scene.fog.near = 18 * fit;
  scene.fog.far = 44 * fit;
}
new ResizeObserver(resize).observe(canvas.parentElement);

// Training shares the GPU, so draw only as often as needed: 60 fps while you drag or
// snapshots slide back, 20 fps for the slow idle sway, nothing when nothing changes.
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
let lastDraw = 0, dirty = true;
new ResizeObserver(() => (dirty = true)).observe(canvas.parentElement);
function frame(now) {
  requestAnimationFrame(frame);
  const interacting = now - lastInput < 600;
  const idle = now - lastInput > 4000 && !reduceMotion;
  const moving = snaps.some((s) => Math.abs(s.goal - s.line.position.z) > 0.002);
  const interval = interacting || moving ? 1000 / 60 : idle ? 1000 / 20 : Infinity;
  if (!dirty && now - lastDraw < interval) return;
  lastDraw = now;
  dirty = false;
  const a = az + (idle ? Math.sin(now / 9000) * 0.14 : 0);
  const R = radius * fit;
  camera.position.set(look.x + R * Math.sin(a) * Math.cos(el), look.y + R * Math.sin(el), look.z + R * Math.cos(a) * Math.cos(el));
  camera.lookAt(look);
  const n = snaps.length;
  snaps.forEach((s, i) => {
    s.line.position.z += (s.goal - s.line.position.z) * (reduceMotion ? 1 : 0.12);
    const age = n - 1 - i;
    s.line.material.opacity = age === 0 ? 1 : Math.max(0.1, 0.75 * Math.pow(0.965, age));
  });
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

function renderHud(d) {
  const s = d.summary, p = d.progress || {};
  document.title = `${s.name}: Distill Monitor`;
  $("title").replaceChildren(s.name, Object.assign(document.createElement("small"), { textContent: d.recipe ? `${d.recipe.mode} · ${d.recipe.student}` : "" }));
  const phase = s.live ? p.phase || "starting" : s.phase;
  $("phase").textContent = { rendering: "Rendering amps", training: "Training", exporting: "Exporting", done: "Finished", stopped: "Stopped", failed: "Failed" }[phase] || phase;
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
    $("center").textContent = p.phase === "rendering" ? `Running the amps through the sweep (${p.rendered || 0} of ${p.teachers || "?"})…` :
      s.live ? "Waiting for the first snapshot…" : "This run has no snapshots (it was trained before the monitor existed).";
  }
}

async function pickRun() {
  if (runName) return runName;
  const j = await getJSON("/api/runs");
  return j.running || (j.runs[0] && j.runs[0].name) || null;
}

async function tick() {
  try {
    if (!runName) {
      runName = await pickRun();
      if (!runName) { $("center").textContent = "No runs yet. Start one from the dashboard."; return; }
    }
    const enc = encodeURIComponent(runName);
    const d = await getJSON(`/api/runs/${enc}`);
    renderHud(d);
    renderLog(d.log || "");
    const sn = await getJSON(`/api/runs/${enc}/snapshots?after=${haveTarget ? lastStep : -1}`);
    if (!haveTarget && sn.target) { buildTarget(sn.target); haveTarget = true; $("center").textContent = ""; }
    if (haveTarget) {
      for (const s of sn.snaps) if (s.step > lastStep) { addSnapshot(s); lastStep = s.step; }
      const last = snaps[snaps.length - 1];
      if (last) {
        $("sSnap").textContent = fmtEsr(last.esr);
        const [q, t] = quality(last.esr);
        $("sSnapQ").className = "q " + q; $("sSnapQ").textContent = t;
      }
    }
  } catch (e) {
    $("center").textContent = "Lost connection to the dashboard. Is it still running?";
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
  if (!window.closed) location.href = "/";
}
$("backBtn").addEventListener("click", backToDashboard);

// The training log lives in a drawer, closed by default so the scene gets the whole window.
const drawer = $("drawer"), logBtn = $("logBtn");
function setLog(open) {
  drawer.classList.toggle("open", open);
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
setInterval(tick, 1500);
