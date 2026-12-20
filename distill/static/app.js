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
const MAX_MODELS = 8; // same cap as the server and train.py
// The hosted site (server/routes_runs.py) serves this same page with hosted-boot.js. There,
// runs queue on cloud GPUs and cost credits: 1 per step plus 1,000 per model.
const HOSTED = !!window.DISTILL_HOSTED;
// Hosted file links last an hour; a finished run left open gets new ones before then.
const LINK_REFRESH_MS = 45 * 60 * 1000;
// What each model size is for (the size menu's hint and the run details). The ids are
// distill/validate.py STUDENTS; "a2" is NAM's official A2 layout, both A2 sizes in one file;
// "a2-full" / "a2-lite" are one A2 size on its own.
const STUDENT_NAMES = { a2: "A2 (plugins)", standard: "A1 Standard", lite: "A1 Lite", feather: "A1 Feather", nano: "A1 Nano",
  "a2-lite": "A2-Lite only", "a2-full": "A2-Full only" };
const STUDENT_HINTS = {
  a2: "A2 (plugins): one .nam with A2-Lite and A2-Full inside, like NAM's official A2 releases. This is the A2 that works with the NAM plugin's Slim knob: below halfway (including its default) plays Lite, from halfway Full. Takes longer to train: it trains both sizes.",
  "a2-full": "A2-Full only: just the full A2 size in one .nam, for the best sound. Faster to train than A2 (plugins), but the Slim knob does nothing.",
  "a2-lite": "A2-Lite only: just the small A2 size in one .nam, lightest on the computer. The fastest A2 to train; the Slim knob does nothing.",
  standard: "A1: a single model that plays in any NAM player, including older plugins.",
  lite: "A1: a single, smaller model that plays in any NAM player.",
  feather: "A1: a single, small model for lighter hardware.",
  nano: "A1: the smallest single model, for pedals and other hardware players.",
};
const studentName = (s) => STUDENT_NAMES[s || "standard"] || s;
const showStudentHint = () => { $("#studentHint").textContent = STUDENT_HINTS[$("#student").value] || ""; };
const runCost = (steps, models) => Math.min(Math.max(steps, 100), 60000) + 1000 * models;

async function api(path, body) {
  const opts = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json", "X-Distill": "1" }, body: JSON.stringify(body),
  };
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || j.detail || `Request failed (${r.status})`);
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
const deviceName = (d) => ({ mps: "Apple GPU", cuda: "NVIDIA GPU", cpu: "CPU" })[d] || d || "?";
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
    const hay = `${HOSTED ? r.upload_name : r.path} ${r.modeled_by || ""}`.toLowerCase();
    return words.every((w) => hay.includes(w));
  });
  const groups = new Map();
  for (const r of rows) {
    if (!groups.has(r.pack)) groups.set(r.pack, []);
    groups.get(r.pack).push(r);
  }
  const pickedPaths = new Set(S.picked.map((p) => p.path));
  const list = $("#libList");
  const focused = [...list.querySelectorAll("button")].indexOf(document.activeElement);
  list.replaceChildren();
  for (const [pack, items] of groups) {
    // A single folder (the hosted site's "Your uploads") starts open, so new uploads are visible.
    const isOpen = words.length > 0 || openPacks.has(pack) || (groups.size === 1 && !openPacks.has("\0closed:" + pack));
    const wrap = el("div", { class: "pack" + (isOpen ? " open" : "") });
    wrap.append(
      el("button", {
        type: "button", "aria-expanded": String(isOpen),
        onclick: () => {
          if (groups.size === 1) { const k = "\0closed:" + pack; openPacks.has(k) ? openPacks.delete(k) : openPacks.add(k); }
          else openPacks.has(pack) ? openPacks.delete(pack) : openPacks.add(pack);
          renderLibrary();
        },
      }, el("span", { style: "flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" }, pack), el("span", { class: "n" }, items.length), icon("chevron")),
    );
    const box = el("div", { class: "pack-items" });
    if (isOpen) {
      // Show what tells the models apart: "[AMP] MESA.MKVII-90W-CH1-CLN Factory" in a pack of
      // MESA.MKVII-90W-... files reads "CH1-CLN Factory", with AMP as a small tag.
      const split = (f) => { const m = f.match(/^\[([^\]]+)\]\s*/); return m ? [m[1], f.slice(m[0].length)] : ["", f]; };
      const bodies = items.map((r) => split(r.file)[1]);
      let stem = bodies.length > 1 ? bodies.reduce((a, b) => { let i = 0; while (i < a.length && a[i] === b[i]) i++; return a.slice(0, i); }) : "";
      stem = stem.slice(0, Math.max(0, stem.search(/[-_. ][^-_. ]*$/) + 1));
      for (const r of items) {
        const on = pickedPaths.has(r.path);
        const full = !on && S.picked.length >= MAX_MODELS;
        box.append(el("button", {
          type: "button", "aria-pressed": String(on), class: "model" + (on ? " picked" : "") + (full ? " full" : ""), title: `${HOSTED ? r.upload_name : r.path}\n${r.modeled_by || ""} · ${r.gear_type || ""}`,
          onclick: () => togglePick(r),
        }, el("span", { class: "nm" }, (() => { const b = split(r.file)[1]; return stem.length >= 4 && b.length > stem.length ? b.slice(stem.length) : b; })()),
           el("span", { class: "tag" }, [split(r.file)[0], r.gear_type === "amp_cab" ? "+cab" : ""].filter(Boolean).join(" ")), icon(on ? "check" : "add")));
      }
    }
    wrap.append(box);
    list.append(wrap);
  }
  if (!S.library.length) {
    list.append(el("div", { class: "empty" },
      HOSTED ? "No models yet. Upload .nam captures you own above." :
      `No models yet. Put your .nam files in ${S.libraryFolder || "~/NAM"} (one folder per pack), then reload.`));
  } else if (!rows.length) list.append(el("div", { class: "empty" }, "No models match."));
  if (focused >= 0) list.querySelectorAll("button")[focused]?.focus({ preventScroll: true });
  $("#libCount").textContent = `${rows.length} of ${S.library.length}`;
}

function togglePick(r) {
  const i = S.picked.findIndex((p) => p.path === r.path);
  if (i >= 0) S.picked.splice(i, 1);
  else if (S.picked.length >= MAX_MODELS) {
    const m = $("#trainMsg");
    m.textContent = `A blend can use up to ${MAX_MODELS} models. Remove one to add another.`;
    m.className = "msg err";
    return;
  } else S.picked.push({ path: r.path, file: r.file, label: "", auto: true, weight: 50 });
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
  $("#equalize").hidden = S.picked.length < 2;
  $("#pickHint").textContent = `${S.picked.length} of ${MAX_MODELS} models`;
  $("#trainBarText").textContent = `${S.picked.length} picked`;
  $("#trainBar").classList.toggle("has-picks", S.picked.length > 0);
  const total = S.picked.reduce((a, p) => a + p.weight, 0) || 1;
  S.picked.forEach((p, i) => {
    const color = COLORS[i % COLORS.length];
    const pct = el("span", { class: "pct" }, `${Math.round((100 * p.weight) / total)}%`);
    const label = el("input", {
      type: "text", value: p.label, maxlength: "32", "aria-label": "Label",
      oninput: (e) => { p.label = e.target.value; p.auto = false; autoName(); renderBandLabels(); validate(); },
    });
    const slider = el("input", {
      type: "range", min: "0", max: "100", value: String(p.weight), "aria-label": `Weight for ${p.label}`, style: `--fill:${color}`,
      oninput: (e) => { p.weight = +e.target.value; renderBar(); updatePcts(); validate(); },
    });
    paintRange(slider);
    list.append(el("div", { class: "blend-row" },
      el("span", { class: "dot", style: `background:${color};color:${color}` }), label,
      el("span", { class: "file", title: HOSTED ? p.file : p.path }, HOSTED ? p.file : p.path.split("/")[0]), slider, pct,
      el("button", { type: "button", class: "rm", "aria-label": `Remove ${p.label}`, onclick: () => togglePick(p) }, icon("remove"))));
  });
  renderBands();
  renderBar();
  autoName();
  validate();
}

// Tone bands (train.py band_weights): with two or more models, each model can get its own share
// of the Low / Mid / High bands (crossovers at 300 Hz and 2 kHz, distill/shaping.py). Then the
// bands decide the blend and the overall sliders are off.
const BANDS = [{ name: "Low", range: "under 300 Hz" }, { name: "Mid", range: "300 Hz–2 kHz" }, { name: "High", range: "over 2 kHz" }];
const bandsActive = () => S.bandsOn && S.picked.length >= 2;
const bandMean = (p) => Math.round((10 * p.bands.reduce((a, v) => a + v, 0)) / BANDS.length) / 10;
function renderBands() {
  const box = $("#bandsBox"), grid = $("#bandGrid");
  if (!box) return;
  box.hidden = S.picked.length < 2;
  $("#bandsOn").checked = !!S.bandsOn;
  grid.hidden = !bandsActive();
  grid.replaceChildren();
  document.querySelectorAll(".blend-row").forEach((r) => {
    r.classList.toggle("by-band", bandsActive());
    const s = r.querySelector("input[type=range]");
    if (s) {
      s.disabled = bandsActive();
      if (bandsActive()) s.title = "Set by Tone bands below"; else s.removeAttribute("title");
    }
  });
  if (!bandsActive()) { updatePcts(); return; }
  grid.append(el("div", { class: "band-head" }, el("span"), ...BANDS.map((b) => el("span", {}, el("b", {}, b.name), ` ${b.range}`))));
  S.picked.forEach((p, i) => {
    if (!p.bands) p.bands = BANDS.map(() => p.weight);
    const color = COLORS[i % COLORS.length];
    grid.append(el("div", { class: "band-row" },
      el("span", { class: "bl", title: p.label }, el("span", { class: "dot", style: `background:${color}` }), p.label),
      ...BANDS.map((b, k) => {
        const s = el("input", {
          type: "range", min: "0", max: "100", value: String(p.bands[k]), "aria-label": `${b.name} share for ${p.label}`, style: `--fill:${color}`,
          oninput: (e) => { p.bands[k] = +e.target.value; updateBandPcts(); renderBar(); validate(); },
        });
        paintRange(s);
        return el("span", { class: "bcell", "data-band": b.name }, s, el("span", { class: "pct" }));
      })));
  });
  updateBandPcts();
}
function updateBandPcts() {
  const totals = BANDS.map((_, k) => S.picked.reduce((a, p) => a + (p.bands ? p.bands[k] : 0), 0));
  document.querySelectorAll("#bandGrid .band-row").forEach((row, i) => {
    row.querySelectorAll(".pct").forEach((e, k) => {
      e.textContent = totals[k] ? `${Math.round((100 * S.picked[i].bands[k]) / totals[k])}%` : "0%";
    });
  });
  document.querySelectorAll(".blend-row .pct").forEach((e) => { if (bandsActive()) e.textContent = "bands"; });
  if (!bandsActive()) updatePcts();
}
function renderBandLabels() {
  document.querySelectorAll("#bandGrid .band-row .bl").forEach((e, i) => {
    const p = S.picked[i];
    if (!p) return;
    e.title = p.label;
    e.lastChild.textContent = p.label;
    e.parentElement.querySelectorAll("input[type=range]").forEach((s, k) => s.setAttribute("aria-label", `${BANDS[k].name} share for ${p.label}`));
  });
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
  const share = (p) => (bandsActive() ? bandMean(p) : p.weight);
  bar.replaceChildren(...S.picked.map((p, i) => el("div", { style: `flex-grow:${share(p)};background:${COLORS[i % COLORS.length]}`, title: p.label })));
}

function validate() {
  const msg = $("#trainMsg");
  let problem = "";
  const labels = S.picked.map((p) => p.label.trim());
  if (!S.picked.length) problem = "";
  else if (labels.some((l) => !/^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,31}$/.test(l))) problem = "Labels: letters, numbers, spaces, - _ . only.";
  else if (new Set(labels).size !== labels.length) problem = "Each label must be different.";
  else if (!bandsActive() && S.picked.every((p) => p.weight === 0)) problem = "Turn at least one slider up.";
  else if (bandsActive() && BANDS.some((_, k) => S.picked.every((p) => !p.bands[k]))) {
    problem = `Turn up at least one model in the ${BANDS.find((_, k) => S.picked.every((p) => !p.bands[k])).name} band.`;
  }
  else if (!/^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,63}$/.test($("#runName").value.trim())) problem = "Give the run a name.";
  else if (S.runs.some((r) => r.name === $("#runName").value.trim())) problem = `That name is already used. Try “${freeName($("#runName").value.trim())}”.`;
  else if (S.running && !HOSTED) problem = `“${S.running}” is training. Train unlocks when it ends.`;
  else if (HOSTED && S.runs.filter((r) => r.status === "queued").length >= 2) problem = "Two runs are already waiting. Train unlocks when one starts.";
  else if (HOSTED && window.distillBalance && window.distillBalance() != null && window.distillBalance() < runCost(+$("#steps").value, S.picked.length)) problem = "Not enough credits for this run. Buy more, or use fewer steps or models.";
  $("#trainBtn").disabled = !S.picked.length || !!problem;
  if (HOSTED) $("#trainBtn").textContent = S.picked.length ? `Train · ${runCost(+$("#steps").value, S.picked.length).toLocaleString("en-US")} credits` : "Train";
  // Waiting for another run is a normal state (amber), not an error (red).
  const waiting = !!problem && !!S.running && problem.startsWith("“");
  const nameBad = /name/.test(problem);
  $("#runName").setAttribute("aria-invalid", String(nameBad));
  $("#trainBarBtn").textContent = waiting ? "See status" : "Go to Train";
  if (!msg.classList.contains("ok") || problem) {
    msg.textContent = problem;
    msg.className = "msg" + (problem && S.picked.length ? (waiting ? " wait" : " err") : "");
    // Hosted: say what the balance will be, so the cost on the button isn't a surprise.
    const bal = HOSTED && window.distillBalance ? window.distillBalance() : null;
    if (!problem && S.picked.length && bal != null) {
      const left = bal - runCost(+$("#steps").value, S.picked.length);
      msg.textContent = `You'll have ${left.toLocaleString("en-US")} credits left. Unused steps come back.`;
    }
  }
}

// A run that ends while the dashboard is in the background says so in the tab title (U8),
// until the tab is looked at again.
const baseTitle = document.title;
function noteFinished(before, after) {
  if (!before.length) return;
  const was = new Map(before.map((r) => [r.name, r.live]));
  const ended = after.find((r) => was.get(r.name) && !r.live);
  if (!ended || !document.hidden) return;
  document.title = ended.phase === "done" ? `✓ ${ended.name} is done` : `${ended.name}: ${ended.phase}`;
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) document.title = baseTitle; });

// The run name with " 2", " 3"… added until it's free.
function freeName(n) {
  const used = new Set(S.runs.map((r) => r.name));
  const base = n.replace(/ \d+$/, "").slice(0, 60);
  let c = n, i = 2;
  while (used.has(c)) c = `${base} ${i++}`;
  return c;
}

// U7: load a finished run's recipe back into the builder, with a new name.
function trainAgain(d) {
  const recipe = d.recipe || {};
  const picked = [];
  for (const t of recipe.teachers || []) {
    const id = t.file || t.path;
    const row = S.library.find((r) => r.path === id || r.path === t.path);
    if (row) picked.push({ path: row.path, file: row.file, label: t.label, auto: false, weight: Math.max(0, Number(t.weight ?? 50)),
      bands: Array.isArray(t.band_weights) && t.band_weights.length === BANDS.length ? t.band_weights.map((v) => Math.max(0, Number(v))) : null });
  }
  // Recipe files can use weights and band shares up to 1,000, or a 0-1 scale. Put every weight and
  // share on the 0-100 sliders with one scale, so the blend stays the same, and never round a
  // non-zero value down to 0 (that would drop an amp from a band).
  const top = Math.max(0, ...picked.flatMap((p) => [p.weight, ...(p.bands || [])]));
  const k = top > 100 || (top > 0 && top <= 1) ? 100 / top : 1;
  const fit = (v) => (v > 0 ? Math.min(100, Math.max(1, Math.round(v * k))) : 0);
  for (const p of picked) { p.weight = fit(p.weight); if (p.bands) p.bands = p.bands.map(fit); }
  S.bandsOn = picked.some((p) => p.bands);
  if (S.bandsOn) for (const p of picked) if (!p.bands) p.bands = BANDS.map(() => p.weight);
  const m = $("#trainMsg");
  if (!picked.length) { m.textContent = "The models from that run aren't in your library any more."; m.className = "msg err"; return; }
  S.picked = picked.slice(0, MAX_MODELS);
  if ($("#calib")) $("#calib").value = recipe.calibrate_input_dbu ?? "";
  for (const [id, v] of [["student", recipe.student], ["steps", recipe.steps], ["input", recipe.input], ["valInput", recipe.validation_input]]) {
    const e = document.getElementById(id);
    if (e && v != null && [...(e.options || [{ value: String(v) }])].some((o) => o.value === String(v))) e.value = String(v);
  }
  showStudentHint();
  $("#runName").value = freeName(`${d.summary.name} 2`);
  S.nameTouched = true;
  renderLibrary();
  renderBlend();
  if (S.bandsOn && S.picked.length >= 2) $("#bandsBox").open = true;
  validate();
  if (picked.length < (recipe.teachers || []).length) { m.textContent = "Some models from that run aren't in your library any more; the rest are loaded."; m.className = "msg wait"; }
  document.getElementById("runName")?.scrollIntoView({ behavior: "smooth", block: "center" });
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
    teachers: S.picked.map((p) => (bandsActive()
      ? { path: p.path, label: p.label.trim(), weight: bandMean(p), band_weights: p.bands.slice() }
      : { path: p.path, label: p.label.trim(), weight: p.weight })),
    input: $("#input").value.trim(), validation_input: $("#valInput").value.trim(),
    calibrate_input_dbu: $("#calib").value.trim(),
  };
  try {
    const res = await api("/api/train", body);
    if (mon) mon.location.href = `/monitor?run=${encodeURIComponent(body.name)}`;
    const m = $("#trainMsg");
    m.textContent = HOSTED ? `Queued “${body.name}”. ${res.cost.toLocaleString("en-US")} credits are held; unused steps come back.` : `Started “${body.name}”.`;
    if (HOSTED && window.distillRefreshMe) window.distillRefreshMe();
    m.className = "msg ok";
    S.selected = body.name;
    S.nameTouched = false;
    await refreshRuns();
    autoName();  // the name just used is taken now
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
    noteFinished(S.runs, j.runs);
    S.runs = j.runs;
    S.running = j.running;
  } catch { return; }
  // Pick the newest run before drawing the list, so it is highlighted on the first draw.
  const pickFirst = !S.selected && S.runs.length > 0;
  if (pickFirst) S.selected = S.runs[0].name;
  // The list is only rebuilt when something in it changed, and keyboard focus survives a rebuild.
  const listKey = JSON.stringify([S.runs.map((r) => [r.name, r.phase, r.live, r.best]), S.selected]);
  const list = $("#runList");
  if (listKey !== runListKey) {
    runListKey = listKey;
    const focused = document.activeElement && document.activeElement.dataset ? document.activeElement.dataset.run : null;
    list.replaceChildren();
    if (!S.runs.length) list.append(el("div", { class: "empty" }, "No runs yet."));
    for (const r of S.runs) {
      const cls = r.live ? "live" : r.phase === "done" ? "done" : r.phase === "failed" ? "failed" : "";
      const text = r.live ? r.phase : r.phase === "done" ? "done" : r.phase;
      const amps = r.teachers.length ? r.teachers.slice(0, 2).join(" + ") + (r.teachers.length > 2 ? ` +${r.teachers.length - 2}` : "") : (r.mode || "");
      const btn = el("button", {
        type: "button", class: "run-item" + (r.name === S.selected ? " sel" : ""), "data-run": r.name,
        "aria-current": r.name === S.selected ? "true" : undefined,
        onclick: () => { S.selected = r.name; refreshRuns(); refreshDetail(); },
      }, el("span", { class: "rn" }, r.name),
         el("span", { class: "rm2" }, el("span", { class: "amps", title: r.teachers.join(", ") }, amps),
           el("span", { class: "pill " + cls }, text)),
         el("span", { class: "rbest" }, r.best != null ? `best ${fmtEsr(r.best)}` : r.phase === "queued" ? (r.waiting_on ? "after your other run" : `#${r.queue_position || 1} in line`) : r.live ? "starting…" : "no score"));
      list.append(btn);
      if (focused === r.name) btn.focus({ preventScroll: true });
    }
    // Keep the selected run in view inside the list (vertical on phones, horizontal at laptop
    // widths) by scrolling only the list, never the page.
    const sel = list.querySelector(".run-item.sel");
    if (sel) {
      const a = sel.getBoundingClientRect(), b = list.getBoundingClientRect();
      if (a.top < b.top || a.bottom > b.bottom) list.scrollTop += a.top - b.top - 8;
      if (a.left < b.left || a.right > b.right) list.scrollLeft += a.left - b.left - 8;
    }
  }
  if (pickFirst) refreshDetail();
  if (S.picked.length) autoName();
  validate();
}

let lastDetailKey = "", runListKey = "", lastChartArgs = null;
async function refreshDetail() {
  if (!S.selected) return;
  let d;
  try { d = await api(`/api/runs/${encodeURIComponent(S.selected)}`); } catch { return; }
  const key = JSON.stringify([d.summary.phase, d.summary.live, d.summary.queue_position, d.summary.stop_requested, d.summary.gpu_busy, d.files, d.progress && d.progress.step, d.progress && d.progress.rendered, d.log.length]);
  if (key === lastDetailKey && S.detail && S.detail.summary.name === d.summary.name) return;
  // Redrawing replaces the players, which stops whatever is playing. While a preview plays and
  // only progress moved (same files, phase and stop state), the redraw waits: the next refresh
  // after it stops does it. A stop request or a finished run still redraws at once.
  const same = (k) => JSON.stringify(S.detail.summary[k]) === JSON.stringify(d.summary[k]);
  if ([...players].some((a) => !a.paused) && S.detail && S.detail.summary.name === d.summary.name
      && ["phase", "live", "stop_requested"].every(same)
      && JSON.stringify(S.detail.files) === JSON.stringify(d.files)) return;
  lastDetailKey = key;
  S.detailAt = Date.now();
  const keepBlender = S.detail && S.detail.summary.name === d.summary.name ? captureBlender() : null;
  S.detail = d;
  renderDetail(d, keepBlender);
}

function renderDetail(d, keepBlender) {
  stopPlayers(); // before the new players register, so A/B switching pauses the other one
  const box = $("#runDetail");
  const s = d.summary, p = d.progress || {}, recipe = d.recipe || {};
  const labels = (recipe.teachers || []).map((t) => t.label);
  const kids = [];

  const head = el("div", { class: "rd-head" },
    el("div", {}, el("h3", {}, s.name),
      el("div", { class: "meta" }, `${recipe.mode === "morph" ? "Morph" : "Mix"} · ${studentName(recipe.student)} · ${labels.join(", ")}${recipe.mode !== "morph" && (recipe.teachers || []).some((t) => t.band_weights) ? " · by tone band" : ""}`)));
  const btns = el("div", { class: "acts" });
  btns.append(el("button", { type: "button", class: "ghost accent", onclick: () => openMonitor(s.name) }, icon("monitor"), "Open monitor", icon("external")));
  if (s.live && p.phase === "training" && !s.stop_requested) {
    btns.append(el("button", { type: "button", class: "ghost", onclick: () => stop(false) }, icon("stop"), "Stop and keep best"));
  }
  // Hosted: only a queued run can be cancelled (its credits all come back); a running one stops.
  if (s.live && (!HOSTED || s.status === "queued")) btns.append(el("button", { type: "button", class: "ghost danger", onclick: () => stop(true) }, icon("cancel"), "Cancel"));
  const nams = d.files.filter((f) => f.endsWith(".nam"));
  const fileUrl = (f) => HOSTED ? (d.urls || {})[f] : `/files/${encodeURIComponent(s.name)}/${encodeURIComponent(f)}`;
  // The point of the whole flow: when a run has a .nam, downloading it is the primary action.
  if (!s.live && nams.length) btns.prepend(el("a", { class: "primary", href: fileUrl(nams[0]), download: nams[0] }, icon("download"), `Download ${nams[0]}`));
  if (!s.live && (recipe.teachers || []).length) btns.append(el("button", { type: "button", class: "ghost", onclick: () => trainAgain(d) }, icon("blend"), "Train again"));
  if (!s.live && !HOSTED) btns.append(el("button", { type: "button", class: "ghost", onclick: reveal }, icon("folder"), "Show in Finder"));
  head.append(btns);
  kids.push(head);

  // Progress
  if (s.live || s.phase !== "done") {
    let frac = 0, left = "", right = "";
    if (p.phase === "rendering") {
      frac = p.teachers ? p.rendered / p.teachers : 0;
      left = `Rendering the amps through the training signal: ${p.rendered || 0} of ${p.teachers || "?"}`;
    } else if (p.phase === "training") {
      frac = p.step / p.steps;
      left = `Training: step ${(p.step || 0).toLocaleString()} of ${(p.steps || 0).toLocaleString()} on ${deviceName(p.device)}`;
      right = p.eta != null ? `about ${fmtMin(p.eta)} left` : "";
    } else if (p.phase === "exporting") {
      frac = 1; left = "Writing previews and .nam files…";
    } else if (s.phase === "queued" && s.waiting_on) {
      left = `Waiting for your run "${s.waiting_on}" to finish. This one starts right after.`;
      right = `${(s.credits || 0).toLocaleString("en-US")} credits held`;
    } else if (s.phase === "queued" && s.gpu_busy) {
      left = "GPUs are busy right now. We'll keep trying; your credits stay held, not spent.";
      right = `${(s.credits || 0).toLocaleString("en-US")} credits held`;
    } else if (s.phase === "queued") {
      left = `Waiting for a GPU: number ${s.queue_position || 1} in line` + (s.wait_s ? `, about ${fmtMin(s.wait_s)}` : "");
      right = `${(s.credits || 0).toLocaleString("en-US")} credits held`;
    } else if (s.phase === "cancelled") {
      left = "Cancelled before it started. Your credits were returned.";
    } else if (HOSTED && s.phase === "failed") {
      left = s.error || "This run failed. Your credits were returned.";
    } else if (s.phase === "failed") {
      left = "This run failed. See the log below.";
    } else if (s.phase === "stopped") {
      left = "This run was stopped before it finished.";
    } else {
      left = HOSTED ? "Getting a GPU (usually under 2 minutes). Credits are only charged for steps trained." : "Starting…";
    }
    kids.push(el("div", { class: "progress" },
      el("div", { class: "bar" }, el("div", { style: `width:${Math.round(frac * 100)}%` })),
      el("div", { class: "line" }, el("span", {}, left), el("span", {}, right))));
  }

  if (s.phase === "done" && s.timed_out) {
    kids.push(el("div", { class: "msg wait" }, `Hit its time limit at ${(s.steps_done || 0).toLocaleString()} of ${(s.steps || recipe.steps || 0).toLocaleString()} steps (a slower GPU than usual). The unused steps were refunded.`));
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
    lastChartArgs = [log, p.steps || recipe.steps, labels, recipe.mode];
    kids.push(el("div", {}, el("h4", {}, "Error on held-out audio (lower is better)"), chart(...lastChartArgs)));
  }

  // Listen
  const wavs = new Set(d.files.filter((f) => f.endsWith(".wav")));
  const clips = ((d.report && Array.isArray(d.report.listen)) ? d.report.listen : [])
    .filter((c) => c && wavs.has(c.input) && Array.isArray(c.tones));
  if (clips.length) {
    kids.push(listenSection(clips, wavs, fileUrl, recipe.mode === "morph", labels));
  } else if (wavs.size) { // runs from before the clip menu: one preview, on the run's validation audio
    const url = fileUrl;
    const listen = el("div", { class: "listen" });
    if (wavs.has("preview-input.wav")) {
      listen.append(el("div", { class: "ab" }, el("span", { class: "lab" }, "Dry input"), player(url("preview-input.wav"), "Your DI, unprocessed", false, true), el("span")));
    }
    const names = recipe.mode === "morph" ? labels : ["blend"];
    for (const n of names) {
      const safe = n.replace(/[^A-Za-z0-9\-_. ]/g, "_").trim();
      const t = `preview-${safe}-teacher.wav`, st = `preview-${safe}-student.wav`;
      if (!wavs.has(t)) continue;
      listen.append(el("div", { class: "ab" + (recipe.mode === "morph" ? "" : " single") },
        recipe.mode === "morph" ? el("span", { class: "lab" }, n) : null,
        player(url(t), recipe.mode === "morph" ? "A · Original" : "A · Target"),
        player(url(st), "B · New model", true)));
    }
    kids.push(el("div", {}, el("h4", {}, "Listen · A is the target, B is your new model, same level, held-out audio"),
      el("p", { class: "explain", style: "margin-bottom:10px" }, "This run is from before the clip menu, so it has one "
        + "preview. Train again to hear it on your DIs and the built-in clips."),
      el("div", { class: "listen-pick" }, cabPicker()),
      listen));
  }

  // Further .nam files (morph runs export one per tone and per blend point).
  if (nams.length > 1) {
    kids.push(el("div", {}, el("h4", {}, "More .nam files"),
      el("div", { class: "files" }, nams.slice(1).map((f) => el("a", { href: fileUrl(f), download: f }, icon("download"), f)))));
  }

  // Morph blender
  if (recipe.mode === "morph" && s.phase === "done" && !s.live) kids.push(blender(labels, keepBlender));

  // Log
  if (d.log) {
    kids.push(el("details", { open: s.phase === "failed" ? true : undefined }, el("summary", { class: "explain", style: "cursor:pointer" }, icon("log"), "Log"), el("pre", { class: "log" }, d.log)));
  }
  box.replaceChildren(...kids);
  box.querySelectorAll("input[type=range]").forEach(paintRange);
}

/* Listen: a menu of DI clips (the user's own, then the built-in ones), and players for the chosen
   clip. Mix runs list every amp that went in, one row each, then the new model, so you can step
   down the list; morph runs pair each original amp (A) with the new model (B). Switching rows
   mid-play picks up at the same point. The choices are kept by name, so they carry over. */
function listenSection(clips, wavs, url, morph, labels) {
  const opt = (c) => el("option", { value: String(clips.indexOf(c)) }, c.name);
  const own = clips.filter((c) => c.own), builtIn = clips.filter((c) => !c.own);
  const sel = el("select", { id: "listenClip" },
    own.length ? el("optgroup", { label: "Your DIs" }, own.map(opt)) : null,
    builtIn.length ? el("optgroup", { label: "Built-in clips" }, builtIn.map(opt)) : null);
  const at = clips.findIndex((c) => c.name === S.listenClip);
  sel.value = String(at >= 0 ? at : 0);
  const rows = el("div", { class: "listen" });
  const cab = cabPicker();
  const row = (lab, p) => el("div", { class: "ab" }, el("span", { class: "lab" }, lab), p, el("span"));
  const show = () => {
    const c = clips[Number(sel.value)] || clips[0];
    S.listenClip = c.name;
    stopPlayers();
    const tones = c.tones.filter((t) => wavs.has(t.teacher) && wavs.has(t.student));
    const dry = row("Dry", player(url(c.input), `${c.name}, unprocessed`, false, true));
    if (morph) {
      rows.replaceChildren(dry, ...tones.map((t) => el("div", { class: "ab" }, el("span", { class: "lab" }, t.label),
        player(url(t.teacher), "A · Original"), player(url(t.student), "B · New model", true))));
    } else {
      const sources = (c.sources || []).filter((x) => wavs.has(x.file));
      // No amps alone (one-amp runs, or clips past the file budget): the blend itself stands in.
      const amps = sources.length ? sources.map((x) => row(x.label, player(url(x.file), x.label)))
        : tones.map((t) => row(labels.length === 1 ? labels[0] : "Blend", player(url(t.teacher), labels.length === 1 ? labels[0] : "The blend it learned")));
      rows.replaceChildren(dry, ...amps, ...tones.map((t) => row("New model", player(url(t.student), "Your new model", true))));
    }
    rows.querySelectorAll("input[type=range]").forEach(paintRange);
  };
  sel.addEventListener("change", show);
  show();
  return el("div", {},
    el("h4", {}, morph ? "Listen · A is the original amp, B is your new model, same level"
      : "Listen · each amp that went in, then your new model, same level"),
    el("div", { class: "listen-pick" }, el("label", { for: "listenClip" }, "Play"), el("span", { class: "select" }, sel), cab),
    rows);
}

/* Cabs. Most captures are of an amp head alone, which sounds harsh without a speaker, so A and
   B can play through a cab impulse response: a stock cab or (hosted) one of the user's own.
   It runs in the browser (Web Audio): A and B go through the same cab at the same level, the
   dry clip never does, and changing cab is instant, on old runs too. Kept by URL. */
const CAB = { list: null, ctx: null, bus: null, chain: null, buffers: new Map(), url: "", turn: 0 };
// After normalising the IR to unit energy (at 48 kHz), -12 dB lands near the dry level. A cab
// with a big low resonance can still go over full scale, so a limiter sits at the end.
const CAB_TRIM = 0.25;
try { CAB.url = localStorage.getItem("distill.cabUrl") || ""; } catch { /* storage blocked */ }
const keepCab = (url) => { CAB.url = url; try { localStorage.setItem("distill.cabUrl", url); } catch { /* blocked */ } };
const routed = new WeakSet();
// Hosted: a cab was deleted from Manage uploads. Reload the list and redraw, so a deleted cab
// that was playing comes off at once.
window.distillCabsChanged = async () => {
  try { CAB.list = await api("/api/cabs"); } catch { CAB.list = null; }
  applyCab();
  if (S.detail) renderDetail(S.detail);
};

function cabContext() {
  if (!CAB.ctx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    CAB.ctx = new AC();
    CAB.bus = CAB.ctx.createGain(); // every A and B player feeds this; it goes to the cab or straight out
    CAB.bus.connect(CAB.ctx.destination);
  }
  return CAB.ctx;
}

/* Route a player through Web Audio (once; an element can't be unrouted). Called on play. */
function routePlayer(audio, dry) {
  const ctx = cabContext();
  if (!ctx) return;
  if (ctx.state === "suspended") ctx.resume().catch(() => {});
  if (routed.has(audio)) return;
  routed.add(audio);
  audio.webAudio = ctx.createMediaElementSource(audio);
  audio.webAudio.connect(dry ? ctx.destination : CAB.bus);
}

async function cabBuffer(c) {
  if (!CAB.buffers.has(c.url)) {
    const job = (async () => {
      const r = await fetch(c.url);
      if (!r.ok) throw new Error(`Couldn't load the cab ${c.name}.`);
      const b = await CAB.ctx.decodeAudioData(await r.arrayBuffer());
      let e = 0;
      for (let ch = 0; ch < b.numberOfChannels; ch++) for (const v of b.getChannelData(ch)) e += v * v;
      // Unit energy per channel, corrected to 48 kHz so the level doesn't depend on the device's rate.
      const k = e > 0 ? Math.sqrt(48000 / b.sampleRate) / Math.sqrt(e / b.numberOfChannels) : 0;
      for (let ch = 0; ch < b.numberOfChannels; ch++) { const d = b.getChannelData(ch); for (let i = 0; i < d.length; i++) d[i] *= k; }
      return b;
    })();
    CAB.buffers.set(c.url, job);
    job.catch(() => CAB.buffers.delete(c.url));
  }
  return CAB.buffers.get(c.url);
}

const allCabs = () => CAB.list ? [...CAB.list.stock, ...CAB.list.uploads] : [];

/* Point the bus at the chosen cab (or straight out). The newest choice wins a slow load. */
async function applyCab() {
  const turn = ++CAB.turn;
  const c = allCabs().find((x) => x.url === CAB.url);
  if (!c && !CAB.ctx) return; // nothing routed yet and nothing to do
  if (!cabContext()) return;
  let buffer = null;
  if (c) {
    try { buffer = await cabBuffer(c); } catch (e) { cabMsg(e.message); }
  }
  if (turn !== CAB.turn) return;
  CAB.bus.disconnect();
  if (CAB.chain) for (const n of CAB.chain) n.disconnect();
  CAB.chain = null;
  if (!buffer) { CAB.bus.connect(CAB.ctx.destination); return; }
  const conv = CAB.ctx.createConvolver();
  conv.normalize = false;
  conv.buffer = buffer;
  const trim = CAB.ctx.createGain();
  trim.gain.value = CAB_TRIM;
  const limit = CAB.ctx.createDynamicsCompressor(); // a limiter: idle until about -1 dBFS
  limit.threshold.value = -1; limit.knee.value = 0; limit.ratio.value = 20;
  limit.attack.value = 0.002; limit.release.value = 0.1;
  CAB.bus.connect(conv); conv.connect(trim); trim.connect(limit); limit.connect(CAB.ctx.destination);
  CAB.chain = [conv, trim, limit];
}

function cabMsg(text) { const m = $("#cabMsg"); if (m) m.textContent = text || ""; }

function cabPicker() {
  const sel = el("select", { id: "listenCab" }, el("option", { value: "" }, "None (amp only)"));
  const fill = () => {
    const opt = (c) => el("option", { value: c.url }, c.name);
    const { stock = [], uploads = [] } = CAB.list || {};
    sel.replaceChildren(el("option", { value: "" }, "None (amp only)"),
      stock.length ? el("optgroup", { label: "Stock cabs" }, stock.map(opt)) : null,
      uploads.length ? el("optgroup", { label: "Your cabs" }, uploads.map(opt)) : null);
    sel.value = allCabs().some((c) => c.url === CAB.url) ? CAB.url : "";
  };
  const load = async () => {
    try { CAB.list = await api("/api/cabs"); } catch { CAB.list = CAB.list || { stock: [], uploads: [] }; }
    fill();
    applyCab();
  };
  if (CAB.list) fill(); else load();
  sel.addEventListener("change", () => {
    keepCab(sel.value);
    cabMsg("");
    applyCab();
  });
  const kids = [el("label", { for: "listenCab" }, "Cab"), el("span", { class: "select" }, sel)];
  if (HOSTED) {
    const picker = el("input", { type: "file", accept: ".wav", hidden: true });
    picker.addEventListener("change", async () => {
      const f = picker.files[0];
      picker.value = "";
      if (!f) return;
      cabMsg(`Uploading ${f.name}…`);
      const body = new FormData();
      body.append("kind", "cab");
      body.append("file", f);
      try {
        const r = await fetch("/api/uploads", { method: "POST", body });
        const j = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(j.error || j.detail || `Upload failed (${r.status})`);
        CAB.list = await api("/api/cabs");
        const mine = CAB.list.uploads.find((c) => c.id === j.id);
        if (mine) keepCab(mine.url);
        fill();
        applyCab();
        cabMsg(j.duplicate ? `${f.name} was already uploaded.` : "");
      } catch (e) { cabMsg(e.message); }
    });
    kids.push(picker, el("button", { type: "button", class: "ghost", onclick: () => picker.click(),
      title: "A speaker cabinet impulse response (WAV, up to 3 s)" }, icon("add"), "Upload a cab IR"));
  }
  kids.push(el("span", { id: "cabMsg", class: "explain", role: "status" }));
  return el("span", { class: "cab-pick" }, kids);
}

/* Glass A/B players. Starting one pauses the others, so A/B switching is one tap. */
const players = new Set();
function stopPlayers() {
  for (const a of players) { a.pause(); if (a.webAudio) a.webAudio.disconnect(); } // let a dropped player go
  players.clear();
}
const fmtT = (t) => (isFinite(t) ? `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}` : "0:00");
function player(src, cap, isB, dry) {
  const audio = new Audio();
  audio.preload = "metadata"; // local files: just enough to show the length
  audio.crossOrigin = "anonymous"; // hosted previews come from storage; Web Audio needs them CORS-clean
  audio.src = src;
  players.add(audio);
  const ic = icon("play");
  const time = el("span", { class: "t" }, "0:00");
  const showTime = () => { time.textContent = `${fmtT(audio.currentTime)} / ${fmtT(audio.duration)}`; };
  audio.addEventListener("loadedmetadata", showTime);
  const btn = el("button", {
    type: "button", class: "pb", "aria-label": `Play ${cap}`,
    onclick: () => {
      if (audio.paused) {
        // Switching to another row mid-play carries on from the same point in the clip.
        const was = [...players].find((a) => a !== audio && !a.paused);
        if (was && isFinite(was.currentTime)) audio.currentTime = was.currentTime;
        for (const a of players) if (a !== audio) a.pause();
        try { routePlayer(audio, dry); } catch { /* plays without the cab */ }
        audio.play().catch(() => {});
      }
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
  // Seek bar: a real range input, so it works with the keyboard (arrows step 1%).
  const seek = el("input", { type: "range", class: "seek", min: "0", max: "1000", value: "0", step: "10", "aria-label": `Position in ${cap}`, style: isB ? "" : "--fill:var(--text)" });
  seek.addEventListener("input", () => {
    const go = () => { audio.currentTime = (seek.value / 1000) * audio.duration; };
    if (audio.duration) go(); else audio.addEventListener("loadedmetadata", go, { once: true });
  });
  audio.addEventListener("timeupdate", () => {
    if (audio.duration && document.activeElement !== seek) { seek.value = String(Math.round((1000 * audio.currentTime) / audio.duration)); paintRange(seek); }
    showTime();
  });
  paintRange(seek);
  return el("div", { class: "player" + (isB ? " b" : "") }, btn, el("div", { class: "pm" }, el("div", { class: "prow" }, el("span", { class: "cap" }, cap), time), seek));
}

function chart(log, steps, labels, mode) {
  // Drawn at the width it is shown at, so 1 SVG unit = 1 CSS px and labels stay 10 px.
  const W = Math.max(300, Math.round($("#runDetail").clientWidth || 640)), H = 190, L = 44, R = 74, T = 10, B = 24;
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
  // Quality regions: tinted bands below 0.01 ("excellent") and 0.01-0.05 ("very close"),
  // each named outside the plot, beside its own region.
  const yb = y(10 ** lo);
  for (const [top, bot, t, op] of [[0.01, null, "excellent", 0.06], [0.05, 0.01, "very close", 0.03]]) {
    if (Math.log10(top) <= lo || Math.log10(top) >= hi) continue;
    const y0 = y(top), y1 = bot ? y(bot) : yb;
    add("rect", { x: L, y: y0, width: W - R - L, height: Math.max(0, y1 - y0), fill: "#59d9a0", "fill-opacity": op });
    add("line", { x1: L, x2: W - R, y1: y0, y2: y0, class: "band" });
    add("text", { x: W - R + 6, y: (y0 + y1) / 2 + 3, class: t === "excellent" ? "bandlab ex" : "bandlab" }, t);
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
  if (force && !confirm(HOSTED ? "Cancel this run? It hasn't started, so all its credits come back." : "Cancel this run? Nothing will be saved.")) return;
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

// Phones: the sticky "N picked · Train" bar shows only while the Train button is off screen.
new IntersectionObserver(([e]) => $("#trainBar").classList.toggle("away", !e.isIntersecting)).observe($("#trainBtn"));
$("#trainBarBtn").addEventListener("click", () => {
  // While another run trains, Train is disabled: take the user to the status message instead.
  const target = $("#trainBtn").disabled ? $("#trainMsg") : $("#trainBtn");
  target.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "center" });
  target.focus({ preventScroll: true });
});
// The chart is drawn at its real width; redraw when that width changes (debounced).
let chartW = 0, chartTimer = 0;
addEventListener("resize", () => {
  clearTimeout(chartTimer);
  chartTimer = setTimeout(() => {
    const w = Math.round($("#runDetail").clientWidth / 24);
    // Swap only the chart, so audio that is playing keeps playing.
    const old = $("#runDetail svg.chart");
    if (w !== chartW && old && lastChartArgs) { chartW = w; old.replaceWith(chart(...lastChartArgs)); }
  }, 200);
});

async function boot() {
  $("#browse").onclick = () => {
    $(".library").scrollIntoView({ block: "start" });
    $("#search").focus({ preventScroll: true });
  };
  $("#equalize").onclick = () => {
    for (const model of S.picked) {
      if (bandsActive()) model.bands = BANDS.map(() => 50);
      else model.weight = 50;
    }
    renderBlend();
  };
  $("#search").addEventListener("input", renderLibrary);
  $("#gearFilter").addEventListener("change", renderLibrary);
  $("#runName").addEventListener("input", () => { S.nameTouched = true; validate(); });
  $("#trainBtn").addEventListener("click", train);
  $("#bandsOn").addEventListener("change", (e) => { S.bandsOn = e.target.checked; renderBands(); renderBar(); validate(); });
  renderBlend();
  try {
    const sig = await api("/api/signals");
    $("#input").placeholder = sig.default.split("/").slice(-1)[0] + " (default)";
  } catch {}
  S.library = await api("/api/library");
  S.libraryFolder = (await api("/api/library-folder")).folder;
  window.distillReloadLibrary = async () => {
    S.library = await api("/api/library");
    const have = new Set(S.library.map((r) => r.path));
    S.picked = S.picked.filter((p) => have.has(p.path));
    renderLibrary();
    renderBlend();
  };
  if (HOSTED) {
    $("#steps").addEventListener("change", validate);
    addEventListener("distill:me", validate);
  }
  $("#student").addEventListener("change", showStudentHint);
  showStudentHint();
  $("#search").placeholder = "Search captures…"; // the count is in the header
  renderLibrary();
  await refreshRuns();
  // A background tab checks only the run list, every 15 s: enough to put a finished run in the
  // tab title (noteFinished), and far fewer requests from every dashboard left open. Timed by
  // the clock: Chrome slows a long-hidden tab's timers to once a minute.
  let hiddenPolledAt = 0;
  setInterval(async () => {
    if (document.hidden) {
      if (Date.now() - hiddenPolledAt < 15000) return;
      hiddenPolledAt = Date.now();
      await refreshRuns();
      return;
    }
    hiddenPolledAt = 0;
    await refreshRuns();
    if (S.selected && (S.running === S.selected || (S.detail && S.detail.summary.live))) {
      const wasLive = S.detail && S.detail.summary.live;
      await refreshDetail();
      // A run just ended: its unused credits came back.
      if (HOSTED && wasLive && S.detail && !S.detail.summary.live && window.distillRefreshMe) window.distillRefreshMe();
    } else if (HOSTED && S.selected && S.detail && Date.now() - (S.detailAt || 0) > LINK_REFRESH_MS
               && ![...players].some((a) => !a.paused)) {
      lastDetailKey = null; // same run, fresh links: redraw even though nothing else changed
      S.detailAt = Date.now(); // if the fetch fails, try again next period, not every tick
      await refreshDetail();
    }
  }, 2500);
}
boot();
