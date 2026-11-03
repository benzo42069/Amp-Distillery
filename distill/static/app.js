"use strict";

const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k !== null && k !== undefined) e.append(k.nodeType ? k : String(k));
  return e;
};
const icon = (name) => el("span", { class: `i i-${name}`, "aria-hidden": "true" });
// Range fills are drawn from --v (and --fill for per-model colour); keep --v in step with the value.
const paintRange = (r) => r.style.setProperty("--v", `${((r.value - (r.min || 0)) / ((r.max || 100) - (r.min || 0))) * 100}%`);
document.addEventListener("input", (e) => { if (e.target.type === "range") paintRange(e.target); });
const COLORS = ["--t1", "--t2", "--t3", "--t4", "--t5", "--t6", "--t7", "--t8"].map((v) => `var(${v})`);

const S = { library: [], picked: [], runs: [], running: null, selected: null, detail: null, nameTouched: false };

async function api(path, body) {
  const opts = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json", "X-Distill": "1" }, body: JSON.stringify(body),
  };
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || `Request failed (${r.status})`);
  return j;
}

function quality(esr) {
  if (esr == null || !isFinite(esr)) return ["", ""];
  if (esr < 0.01) return ["excellent", "Excellent"];
  if (esr < 0.05) return ["close", "Very close"];
  if (esr < 0.1) return ["near", "Close"];
  return ["rough", "Clearly different"];
}
const fmtEsr = (v) => (v == null ? "—" : v < 0.001 ? v.toExponential(1) : v.toFixed(4));
const fmtMin = (s) => (s == null ? "" : s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`);

/* ---------- Library ---------- */

// Words of a file name, without [AMP]-style tags or punctuation: "MESA.MKVII-90W-CH3-MKIIB Pony" -> [MESA, MKVII, 90W, CH3, MKIIB, Pony]
const words = (file) => file.replace(/\[[^\]]*\]/g, " ").split(/[^A-Za-z0-9#]+/).map((w) => w.replace(/#/g, "")).filter(Boolean);

function fitLabel(ws) {
  let s = "";
  for (const w of ws) {
    const next = s ? `${s} ${w}` : w;
    if (next.length > 24) break;
    s = next;
  }
  s = s || (ws[0] || "model").slice(0, 24);
  return /^[A-Za-z0-9]/.test(s) ? s : "m" + s;
}

// Give auto-labelled picks short labels that skip the words they all share,
// so three Mark VII captures read "MKIIB Pony", "MKIIC Bull", "MKIV War".
function relabel() {
  const auto = S.picked.filter((p) => p.auto);
  const lists = S.picked.map((p) => words(p.file));
  let pre = 0, suf = 0;
  if (lists.length > 1) {
    const min = Math.min(...lists.map((l) => l.length));
    while (pre < min - 1 && lists.every((l) => l[pre].toLowerCase() === lists[0][pre].toLowerCase())) pre++;
    while (suf < min - pre - 1 && lists.every((l) => l[l.length - 1 - suf].toLowerCase() === lists[0][lists[0].length - 1 - suf].toLowerCase())) suf++;
  }
  const used = new Set(S.picked.filter((p) => !p.auto).map((p) => p.label));
  for (const p of auto) {
    const l = words(p.file);
    let start = pre;
    // Too short on its own ("1", "2")? Keep a word of the shared context ("RHYTHM 1").
    while (start > 0 && l.slice(start, l.length - suf).join(" ").length < 8) start--;
    let base = fitLabel(l.slice(start, l.length - suf));
    let c = base;
    for (let i = 2; used.has(c); i++) c = `${base.slice(0, 24)} ${i}`;
    p.label = c;
    used.add(c);
  }
}

const openPacks = new Set();
function renderLibrary() {
  const q = $("#search").value.trim().toLowerCase();
  const gear = $("#gearFilter").value;
  const words = q.split(/\s+/).filter(Boolean);
  const rows = S.library.filter((r) => {
    if (gear && r.gear_type !== gear) return false;
    const hay = `${r.path} ${r.modeled_by || ""}`.toLowerCase();
    return words.every((w) => hay.includes(w));
  });
  const groups = new Map();
  for (const r of rows) {
    if (!groups.has(r.pack)) groups.set(r.pack, []);
    groups.get(r.pack).push(r);
  }
  const pickedPaths = new Set(S.picked.map((p) => p.path));
  const list = $("#libList");
  list.replaceChildren();
  for (const [pack, items] of groups) {
    const isOpen = words.length > 0 || openPacks.has(pack);
    const wrap = el("div", { class: "pack" + (isOpen ? " open" : "") });
    wrap.append(
      el("button", {
        type: "button", "aria-expanded": String(isOpen),
        onclick: () => { openPacks.has(pack) ? openPacks.delete(pack) : openPacks.add(pack); renderLibrary(); },
      }, el("span", { style: "flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" }, pack), el("span", { class: "n" }, items.length), icon("chevron")),
    );
    const box = el("div", { class: "pack-items" });
    if (isOpen) {
      for (const r of items) {
        const on = pickedPaths.has(r.path);
        box.append(el("button", {
          type: "button", class: "model" + (on ? " picked" : ""), title: `${r.path}\n${r.modeled_by || ""} · ${r.gear_type || ""}`,
          onclick: () => togglePick(r),
        }, el("span", { class: "nm" }, r.file),
           el("span", { class: "tag" }, r.gear_type === "amp_cab" ? "+cab" : ""), icon(on ? "check" : "add")));
      }
    }
    wrap.append(box);
    list.append(wrap);
  }
  if (!rows.length) list.append(el("div", { class: "empty" }, "No models match."));
  $("#libCount").textContent = `${rows.length} of ${S.library.length}`;
}

function togglePick(r) {
  const i = S.picked.findIndex((p) => p.path === r.path);
  if (i >= 0) S.picked.splice(i, 1);
  else S.picked.push({ path: r.path, file: r.file, label: "", auto: true, weight: 50 });
  relabel();
  renderLibrary();
  renderBlend();
}

/* ---------- Builder ---------- */

function autoName() {
  if (S.nameTouched) return;
  const lists = S.picked.slice(0, 3).map((p) => p.label.split(" ").filter(Boolean));
  let pre = 0;
  if (lists.length > 1) {
    const min = Math.min(...lists.map((l) => l.length));
    while (pre < min - 1 && lists.every((l) => l[pre] === lists[0][pre])) pre++;
  }
  const shared = lists.length > 1 ? lists[0].slice(0, pre).join(" ") : "";
  const parts = lists.map((l) => (l[pre] || "").slice(0, 14));
  let n = (shared ? shared + " " : "") + parts.join(" x ") + (S.picked.length > 3 ? " +" : "");
  n = n.replace(/[^A-Za-z0-9 _.\-]/g, "").slice(0, 60).trim();
  const used = new Set(S.runs.map((r) => r.name));
  let c = n, i = 2;
  while (used.has(c)) c = `${n} ${i++}`;
  $("#runName").value = c;
}

function renderBlend() {
  const list = $("#blendList");
  list.replaceChildren();
  $("#blendEmpty").hidden = S.picked.length > 0;
  $("#pickHint").textContent = S.picked.length ? `${S.picked.length} model${S.picked.length > 1 ? "s" : ""}` : "Click models in the library to add them";
  const total = S.picked.reduce((a, p) => a + p.weight, 0) || 1;
  S.picked.forEach((p, i) => {
    const color = COLORS[i % COLORS.length];
    const pct = el("span", { class: "pct" }, `${Math.round((100 * p.weight) / total)}%`);
    const label = el("input", {
      type: "text", value: p.label, maxlength: "32", "aria-label": "Label",
      oninput: (e) => { p.label = e.target.value; p.auto = false; autoName(); validate(); },
    });
    const slider = el("input", {
      type: "range", min: "0", max: "100", value: String(p.weight), "aria-label": `Weight for ${p.label}`, style: `--fill:${color}`,
      oninput: (e) => { p.weight = +e.target.value; renderBar(); updatePcts(); validate(); },
    });
    paintRange(slider);
    list.append(el("div", { class: "blend-row" },
      el("span", { class: "dot", style: `background:${color};color:${color}` }), label,
      el("span", { class: "file", title: p.path }, p.path), slider, pct,
      el("button", { type: "button", class: "rm", "aria-label": `Remove ${p.label}`, onclick: () => togglePick(p) }, icon("remove"))));
  });
  renderBar();
  autoName();
  validate();
}
function updatePcts() {
  const total = S.picked.reduce((a, p) => a + p.weight, 0) || 1;
  document.querySelectorAll(".blend-row .pct").forEach((e, i) => {
    e.textContent = `${Math.round((100 * S.picked[i].weight) / total)}%`;
  });
}
function renderBar() {
  const bar = $("#blendBar");
  bar.hidden = S.picked.length < 2;
  bar.replaceChildren(...S.picked.map((p, i) => el("div", { style: `flex-grow:${p.weight};background:${COLORS[i % COLORS.length]}`, title: p.label })));
}

function validate() {
  const msg = $("#trainMsg");
  let problem = "";
  const labels = S.picked.map((p) => p.label.trim());
  if (!S.picked.length) problem = "";
  else if (labels.some((l) => !/^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,31}$/.test(l))) problem = "Labels: letters, numbers, spaces, - _ . only.";
  else if (new Set(labels).size !== labels.length) problem = "Each label must be different.";
  else if (S.picked.every((p) => p.weight === 0)) problem = "Turn at least one slider up.";
  else if (!/^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,63}$/.test($("#runName").value.trim())) problem = "Give the run a name.";
  else if (S.runs.some((r) => r.name === $("#runName").value.trim())) problem = "That name is already used.";
  else if (S.running) problem = `Waiting for “${S.running}” to finish.`;
  $("#trainBtn").disabled = !S.picked.length || !!problem;
  if (!msg.classList.contains("ok") || problem) {
    msg.textContent = problem;
    msg.className = "msg" + (problem && S.picked.length ? " err" : "");
  }
}

const MONITOR_FEATURES = "popup,width=1280,height=780";
function openMonitor(name) {
  return window.open(`/monitor?run=${encodeURIComponent(name)}`, "distill-monitor", MONITOR_FEATURES);
}

async function train() {
  const btn = $("#trainBtn");
  btn.disabled = true;
  // Open the window inside the click so popup blockers allow it; point it at the run once started.
  const mon = $("#autoMonitor").checked ? window.open("about:blank", "distill-monitor", MONITOR_FEATURES) : null;
  const body = {
    name: $("#runName").value.trim(), mode: "mix", student: $("#student").value, steps: +$("#steps").value,
    teachers: S.picked.map((p) => ({ path: p.path, label: p.label.trim(), weight: p.weight })),
    input: $("#input").value.trim(), validation_input: $("#valInput").value.trim(),
    calibrate_input_dbu: $("#calib").value.trim(),
  };
  try {
    await api("/api/train", body);
    if (mon) mon.location.href = `/monitor?run=${encodeURIComponent(body.name)}`;
    const m = $("#trainMsg");
    m.textContent = `Started “${body.name}”.`;
    m.className = "msg ok";
    S.selected = body.name;
    S.nameTouched = false;
    await refreshRuns();
    await refreshDetail();
  } catch (e) {
    if (mon) mon.close();
    $("#trainMsg").textContent = e.message;
    $("#trainMsg").className = "msg err";
  } finally {
    validate();
  }
}

/* ---------- Runs ---------- */

async function refreshRuns() {
  try {
    const j = await api("/api/runs");
    S.runs = j.runs;
    S.running = j.running;
  } catch { return; }
  // Pick the newest run before drawing the list, so it is highlighted on the first draw.
  const pickFirst = !S.selected && S.runs.length > 0;
  if (pickFirst) S.selected = S.runs[0].name;
  const list = $("#runList");
  list.replaceChildren();
  if (!S.runs.length) list.append(el("div", { class: "empty" }, "No runs yet."));
  for (const r of S.runs) {
    const cls = r.live ? "live" : r.phase === "done" ? "done" : r.phase === "failed" ? "failed" : "";
    const text = r.live ? r.phase : r.phase === "done" ? "done" : r.phase;
    list.append(el("button", {
      type: "button", class: "run-item" + (r.name === S.selected ? " sel" : ""),
      onclick: () => { S.selected = r.name; refreshRuns(); refreshDetail(); },
    }, el("span", { class: "rn" }, r.name),
       el("span", { class: "rm2" }, el("span", {}, `${r.mode || ""} · ${r.teachers.length} model${r.teachers.length === 1 ? "" : "s"}`),
         el("span", { class: "pill " + cls }, text))));
  }
  if (pickFirst) refreshDetail();
  if (S.picked.length) autoName();
  validate();
}

let lastDetailKey = "";
async function refreshDetail() {
  if (!S.selected) return;
  let d;
  try { d = await api(`/api/runs/${encodeURIComponent(S.selected)}`); } catch { return; }
  const key = JSON.stringify([d.summary.phase, d.summary.live, d.files, d.progress && d.progress.step, d.progress && d.progress.rendered, d.log.length]);
  if (key === lastDetailKey && S.detail && S.detail.summary.name === d.summary.name) return;
  lastDetailKey = key;
  const keepBlender = S.detail && S.detail.summary.name === d.summary.name ? captureBlender() : null;
  S.detail = d;
  renderDetail(d, keepBlender);
}

function renderDetail(d, keepBlender) {
  const box = $("#runDetail");
  const s = d.summary, p = d.progress || {}, recipe = d.recipe || {};
  const labels = (recipe.teachers || []).map((t) => t.label);
  const kids = [];

  const head = el("div", { class: "rd-head" },
    el("div", {}, el("h3", {}, s.name),
      el("div", { class: "meta" }, `${recipe.mode === "morph" ? "Morph" : "Mix"} · ${recipe.student || "standard"} · ${labels.join(", ")}`)));
  const btns = el("div", { class: "files" });
  btns.append(el("button", { type: "button", class: "ghost accent", onclick: () => openMonitor(s.name) }, icon("monitor"), "Open monitor", icon("external")));
  if (s.live && p.phase === "training") {
    btns.append(el("button", { type: "button", class: "ghost", onclick: () => stop(false) }, icon("stop"), "Stop and keep best"));
  }
  if (s.live) btns.append(el("button", { type: "button", class: "ghost danger", onclick: () => stop(true) }, icon("cancel"), "Cancel"));
  if (!s.live) btns.append(el("button", { type: "button", class: "ghost", onclick: reveal }, icon("folder"), "Show in Finder"));
  head.append(btns);
  kids.push(head);

  // Progress
  if (s.live || s.phase !== "done") {
    let frac = 0, left = "", right = "";
    if (p.phase === "rendering") {
      frac = p.teachers ? p.rendered / p.teachers : 0;
      left = `Rendering the amps through the sweep: ${p.rendered || 0} of ${p.teachers || "?"}`;
    } else if (p.phase === "training") {
      frac = p.step / p.steps;
      left = `Training: step ${(p.step || 0).toLocaleString()} of ${(p.steps || 0).toLocaleString()} on ${p.device || "?"}`;
      right = p.eta != null ? `about ${fmtMin(p.eta)} left` : "";
    } else if (p.phase === "exporting") {
      frac = 1; left = "Writing previews and .nam files…";
    } else if (s.phase === "failed") {
      left = "This run failed. See the log below.";
    } else if (s.phase === "stopped") {
      left = "This run was stopped before it finished.";
    } else {
      left = "Starting…";
    }
    kids.push(el("div", { class: "progress" },
      el("div", { class: "bar" }, el("div", { style: `width:${Math.round(frac * 100)}%` })),
      el("div", { class: "line" }, el("span", {}, left), el("span", {}, right))));
  }

  // Stats + chart
  const log = (d.report && d.report.log) || p.log || [];
  const best = d.report ? d.report.best_mean_val_esr : p.best;
  if (log.length) {
    const [qc, qt] = quality(best);
    const lastScores = log[log.length - 1].val_esr || [];
    const stats = el("div", { class: "stats" },
      el("div", { class: "stat" }, el("div", { class: "k" }, "Best error (ESR)"), el("div", { class: "v" }, fmtEsr(best)), el("div", { class: "q " + qc }, qt)));
    if (recipe.mode === "morph") {
      lastScores.forEach((v, i) => {
        const [c, t] = quality(v);
        stats.append(el("div", { class: "stat" }, el("div", { class: "k" }, labels[i] || `tone ${i + 1}`), el("div", { class: "v" }, fmtEsr(v)), el("div", { class: "q " + c }, t)));
      });
    }
    if (p.elapsed != null) stats.append(el("div", { class: "stat" }, el("div", { class: "k" }, "Training time"), el("div", { class: "v" }, fmtMin(p.elapsed))));
    kids.push(stats);
    kids.push(el("div", {}, el("h4", {}, "Error on held-out audio (lower is better)"), chart(log, p.steps || recipe.steps, labels, recipe.mode)));
  }

  // Listen
  const wavs = new Set(d.files.filter((f) => f.endsWith(".wav")));
  if (wavs.size) {
    const url = (f) => `/files/${encodeURIComponent(s.name)}/${encodeURIComponent(f)}`;
    const listen = el("div", { class: "listen" });
    if (wavs.has("preview-input.wav")) {
      listen.append(el("div", { class: "ab" }, el("span", { class: "lab" }, "Dry input"), player(url("preview-input.wav"), "Your DI, unprocessed"), el("span")));
    }
    const names = recipe.mode === "morph" ? labels : ["blend"];
    for (const n of names) {
      const safe = n.replace(/[^A-Za-z0-9\-_. ]/g, "_").trim();
      const t = `preview-${safe}-teacher.wav`, st = `preview-${safe}-student.wav`;
      if (!wavs.has(t)) continue;
      listen.append(el("div", { class: "ab" },
        el("span", { class: "lab" }, recipe.mode === "morph" ? n : "Blend"),
        player(url(t), recipe.mode === "morph" ? "A · Original" : "A · Target"),
        player(url(st), "B · New model", true)));
    }
    kids.push(el("div", {}, el("h4", {}, "Listen · A is the target, B is your new model, same level, held-out audio"), listen));
  }

  // Downloads
  const nams = d.files.filter((f) => f.endsWith(".nam"));
  if (nams.length) {
    kids.push(el("div", {}, el("h4", {}, "Download .nam"),
      el("div", { class: "files" }, nams.map((f) => el("a", { href: `/files/${encodeURIComponent(s.name)}/${encodeURIComponent(f)}`, download: f }, icon("download"), f)))));
  }

  // Morph blender
  if (recipe.mode === "morph" && s.phase === "done" && !s.live) kids.push(blender(labels, keepBlender));

  // Log
  if (d.log) {
    kids.push(el("details", { open: s.phase === "failed" ? true : undefined }, el("summary", { class: "explain", style: "cursor:pointer" }, icon("log"), "Log"), el("pre", { class: "log" }, d.log)));
  }
  stopPlayers();
  box.replaceChildren(...kids);
  box.querySelectorAll("input[type=range]").forEach(paintRange);
}

/* Glass A/B players. Starting one pauses the others, so A/B switching is one tap. */
const players = new Set();
function stopPlayers() { for (const a of players) a.pause(); players.clear(); }
const fmtT = (t) => (isFinite(t) ? `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}` : "0:00");
function player(src, cap, isB) {
  const audio = new Audio();
  audio.preload = "none";
  audio.src = src;
  players.add(audio);
  const ic = icon("play");
  const fill = el("div");
  const time = el("span", { class: "t" }, "0:00");
  const btn = el("button", {
    type: "button", class: "pb", "aria-label": `Play ${cap}`,
    onclick: () => {
      if (audio.paused) { for (const a of players) if (a !== audio) a.pause(); audio.play().catch(() => {}); }
      else audio.pause();
    },
  }, ic);
  const sync = () => {
    ic.className = `i i-${audio.paused ? "play" : "pause"}`;
    btn.setAttribute("aria-label", `${audio.paused ? "Play" : "Pause"} ${cap}`);
  };
  audio.addEventListener("play", sync);
  audio.addEventListener("pause", sync);
  audio.addEventListener("ended", () => { audio.currentTime = 0; sync(); });
  audio.addEventListener("timeupdate", () => {
    fill.style.width = audio.duration ? `${(100 * audio.currentTime) / audio.duration}%` : "0";
    time.textContent = fmtT(audio.currentTime);
  });
  const scrub = el("div", {
    class: "scrub", "aria-hidden": "true",
    onclick: (e) => {
      const r = e.currentTarget.getBoundingClientRect();
      const go = () => { audio.currentTime = ((e.clientX - r.left) / r.width) * audio.duration; };
      if (audio.duration) go(); else { audio.addEventListener("loadedmetadata", go, { once: true }); audio.load(); }
    },
  }, fill);
  return el("div", { class: "player" + (isB ? " b" : "") }, btn, el("div", { class: "pm" }, el("span", { class: "cap" }, cap), scrub), time);
}

function chart(log, steps, labels, mode) {
  // Narrow screens get a narrower drawing, so its labels stay readable when scaled to fit.
  const W = matchMedia("(max-width: 900px)").matches ? 360 : 640, H = 190, L = 44, R = 12, T = 10, B = 24;
  const series = mode === "morph" && log[0].val_esr.length > 1
    ? log[0].val_esr.map((_, i) => ({ name: labels[i], pts: log.map((r) => [r.step, r.val_esr[i]]) }))
    : [{ name: "blend", pts: log.map((r) => [r.step, r.val_esr.reduce((a, b) => a + b, 0) / r.val_esr.length]) }];
  const all = series.flatMap((s) => s.pts.map((p) => p[1])).filter((v) => v > 0);
  // Whole decades top and bottom, so every point sits between labelled gridlines.
  const lo = Math.floor(Math.log10(Math.min(0.005, ...all))), hi = Math.ceil(Math.log10(Math.max(0.2, ...all)));
  const x = (s) => L + ((W - L - R) * s) / Math.max(steps, 1);
  const y = (v) => T + ((H - T - B) * (hi - Math.log10(Math.max(v, 1e-6)))) / (hi - lo);
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "chart");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Validation error over training steps");
  const add = (tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text != null) e.textContent = text;
    svg.append(e);
    return e;
  };
  const defs = add("defs", {});
  const grad = document.createElementNS(NS, "linearGradient");
  for (const [k, v] of Object.entries({ id: "chartFill", x1: 0, y1: 0, x2: 0, y2: 1 })) grad.setAttribute(k, v);
  for (const [o, op] of [[0, 0.32], [1, 0]]) {
    const st = document.createElementNS(NS, "stop");
    st.setAttribute("offset", o); st.setAttribute("stop-color", "var(--chart)"); st.setAttribute("stop-opacity", op);
    st.style.stopColor = "var(--chart)";
    grad.append(st);
  }
  defs.append(grad);
  for (let e = Math.ceil(lo); e <= Math.floor(hi); e++) {
    const v = 10 ** e;
    add("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid" });
    add("text", { x: L - 6, y: y(v) + 3, "text-anchor": "end" }, v >= 1 ? v : v.toString());
  }
  for (const [v, t] of [[0.01, "excellent"], [0.05, "very close"]]) {
    if (Math.log10(v) > lo && Math.log10(v) < hi) {
      add("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "band" });
      add("text", { x: W - R - 2, y: y(v) - 3, "text-anchor": "end" }, t);
    }
  }
  add("text", { x: L, y: H - 6 }, "0");
  add("text", { x: W - R, y: H - 6, "text-anchor": "end" }, `${Number(steps).toLocaleString()} steps`);
  series.forEach((s, i) => {
    const color = series.length > 1 ? COLORS[i % COLORS.length] : "var(--chart)";
    const d = s.pts.map((p, j) => `${j ? "L" : "M"}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join("");
    const last = s.pts[s.pts.length - 1];
    if (series.length === 1 && s.pts.length > 1) {
      add("path", { d: `${d}L${x(last[0]).toFixed(1)},${H - B}L${x(s.pts[0][0]).toFixed(1)},${H - B}Z`, fill: "url(#chartFill)" });
    }
    add("path", { d, class: "ln", stroke: color });
    add("circle", { cx: x(last[0]), cy: y(last[1]), r: 4.5, fill: color, stroke: "var(--bg)", "stroke-width": 2 });
  });
  return svg;
}

function captureBlender() {
  const b = document.querySelector(".blender");
  if (!b) return null;
  return { values: [...b.querySelectorAll("input[type=range]")].map((i) => +i.value), name: b.querySelector("input[type=text]").value };
}

function blender(labels, keep) {
  const vals = keep && keep.values.length === labels.length ? keep.values : labels.map(() => 50);
  const box = el("div", { class: "blender" }, el("h4", { style: "margin:0" }, "Make a new blend point"),
    el("p", { class: "explain" }, "Set the sliders and export. Each point becomes its own .nam. No retraining needed."));
  const pcts = [];
  const update = () => {
    const tot = vals.reduce((a, b) => a + b, 0) || 1;
    pcts.forEach((p, i) => (p.textContent = `${Math.round((100 * vals[i]) / tot)}%`));
  };
  labels.forEach((l, i) => {
    const pct = el("span", { class: "pct" });
    pcts.push(pct);
    box.append(el("div", { class: "row" }, el("span", {}, l),
      el("input", { type: "range", min: "0", max: "100", value: String(vals[i]), "aria-label": `Amount of ${l}`, style: `--fill:${COLORS[i % COLORS.length]}`, oninput: (e) => { vals[i] = +e.target.value; update(); } }), pct));
  });
  update();
  const name = el("input", { type: "text", maxlength: "32", placeholder: "blend name", value: keep ? keep.name : "" });
  const last = S.exportMsg && S.exportMsg.run === S.detail.summary.name ? S.exportMsg : null;
  const msg = el("span", { class: last ? last.cls : "msg" }, last ? last.text : "");
  const say = (text, cls) => {
    S.exportMsg = { run: S.detail.summary.name, text, cls };
    msg.textContent = text;
    msg.className = cls;
  };
  const go = el("button", {
    type: "button", class: "primary",
    onclick: async () => {
      const weights = {};
      labels.forEach((l, i) => (weights[l] = vals[i]));
      go.disabled = true;
      say("Exporting…", "msg");
      try {
        const r = await api("/api/export", { run: S.detail.summary.name, name: name.value.trim(), weights });
        say(`Saved ${r.file}. It's in the download list above.`, "msg ok");
        name.value = "";
        lastDetailKey = "";
        await refreshDetail();
      } catch (e) {
        say(e.message, "msg err");
      } finally { go.disabled = false; }
    },
  }, "Export .nam");
  box.append(el("div", { class: "go" }, name, go, msg));
  return box;
}

async function stop(force) {
  if (force && !confirm("Cancel this run? Nothing will be saved.")) return;
  try { await api("/api/stop", { run: S.selected, force }); } catch (e) { alert(e.message); }
  lastDetailKey = "";
  refreshDetail();
}
async function reveal() {
  try {
    const r = await api("/api/reveal", { run: S.selected });
    if (!r.ok && r.path) alert(`Files are in:\n${r.path}`);
  } catch (e) { alert(e.message); }
}

/* ---------- Boot ---------- */

async function boot() {
  $("#search").addEventListener("input", renderLibrary);
  $("#gearFilter").addEventListener("change", renderLibrary);
  $("#runName").addEventListener("input", () => { S.nameTouched = true; validate(); });
  $("#trainBtn").addEventListener("click", train);
  renderBlend();
  try {
    const sig = await api("/api/signals");
    $("#input").placeholder = sig.default.split("/").slice(-1)[0] + " (bundled)";
  } catch {}
  S.library = await api("/api/library");
  renderLibrary();
  await refreshRuns();
  setInterval(async () => {
    await refreshRuns();
    if (S.selected && (S.running === S.selected || (S.detail && S.detail.summary.live))) refreshDetail();
  }, 2500);
}
boot();
