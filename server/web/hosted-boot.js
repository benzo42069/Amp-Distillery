// Runs before the dashboard's app.js / monitor.js on the hosted site (/app, /monitor).
// - Every /api/ call gets the signed-in user's token; no session sends them to sign in.
// - Adds the credits pill, sign-out, an upload area, and DI pickers in place of file paths.
// It is a classic script so fetch is wrapped before the dashboard's first request.
window.DISTILL_HOSTED = true;  // read by app.js and monitor.js, which load after this script
(function () {
  "use strict";
  const realFetch = window.fetch.bind(window);
  let authMod = null;
  const version = document.currentScript ? new URL(document.currentScript.src).search : "";
  const auth = () => authMod || (authMod = import(`/auth.js${version}`));
  const never = () => new Promise(() => {});

  async function toSignIn(a) {
    try { await (await a.supa()).auth.signOut({ scope: "local" }); } catch (e) {}
    location.href = "/#signin";
  }

  window.fetch = async function (input, init) {
    const url = typeof input === "string" ? input : input.url;
    const path = url.startsWith(location.origin) ? url.slice(location.origin.length) : url;
    if (!path.startsWith("/api/") || path === "/api/config") return realFetch(input, init);
    const a = await auth();
    let s = null;
    try { s = await a.session(); } catch (e) {}
    if (!s) { location.href = "/#signin"; return never(); }
    const opts = Object.assign({}, init);
    opts.headers = new Headers((init && init.headers) || {});
    opts.headers.set("Authorization", `Bearer ${s.access_token}`);
    const bid = a.browserId();
    if (bid) opts.headers.set("X-Browser-Id", bid);
    const r = await realFetch(input, opts);
    if (r.status === 401) { await toSignIn(a); return never(); }
    return r;
  };

  const $ = (s) => document.querySelector(s);
  const h = (tag, attrs = {}, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") e.className = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else if (v != null && v !== false) e.setAttribute(k, v === true ? "" : v);
    }
    for (const k of kids.flat()) if (k != null) e.append(k.nodeType ? k : String(k));
    return e;
  };
  const getJSON = async (path, opts) => {
    const r = await fetch(path, opts);
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || j.detail || `Request failed (${r.status})`);
    return j;
  };
  const mb = (n) => `${(n / 1048576).toFixed(n < 10485760 ? 1 : 0)} MB`;

  // ---------- the signed-in bar ----------

  let lastBalance = null;
  async function refreshMe() {
    const me = await getJSON("/api/me");
    lastBalance = me.balance;
    const pill = $("#credits");
    if (pill) pill.textContent = `${me.balance.toLocaleString("en-US")} credits`;
    window.dispatchEvent(new CustomEvent("distill:me", { detail: me }));
    return me;
  }
  window.distillRefreshMe = () => refreshMe().catch(() => {});
  window.distillBalance = () => lastBalance;

  function topBar() {
    const bar = $("header.brandbar");
    if (!bar) return;
    bar.classList.add("hosted");
    bar.append(h("span", { class: "who" },
      h("a", { id: "who", class: "account-pill", href: "/account.html", title: "Your account" }, "Account"),
      h("a", { class: "credits-pill", id: "credits", href: "/credits.html", title: "Buy credits" }, "…"),
      h("button", { class: "ghost", type: "button", onclick: async () => (await auth()).signOut() }, "Sign out")));
  }

  function notice(text, cls) {
    const main = $("main.layout");
    if (!main) return;
    const n = h("div", { class: `hosted-notice ${cls || ""}`, role: "status" }, h("span", {}, text),
      h("button", { type: "button", class: "ghost", "aria-label": "Dismiss", onclick: () => n.remove() }, "OK"));
    main.before(n);
  }

  // ---------- uploads ----------

  let dis = [];
  function fillDiSelect(sel, emptyText) {
    const keep = sel.value;
    sel.replaceChildren(h("option", { value: "" }, emptyText),
      ...dis.map((d) => h("option", { value: d.id }, `${d.upload_name}${d.duration_s ? ` · ${Math.round(d.duration_s)} s` : ""}`)));
    sel.value = dis.some((d) => d.id === keep) ? keep : "";
  }
  // Opens the same file picker as the upload zone, from next to a DI picker.
  const diButton = (text = "Upload a DI") => h("button", { type: "button", class: "ghost", onclick: () => $("#uploadPicker")?.click() }, text);
  function diPickers() {
    for (const [id, empty] of [["input", "Training Signal (recommended)"], ["valInput", "None"]]) {
      const old = document.getElementById(id);
      if (!old || old.tagName === "SELECT") continue;
      const sel = h("select", { id });
      old.replaceWith(h("span", { class: "select" }, sel));
      fillDiSelect(sel, empty);
    }
    const help = document.querySelector("#valInput")?.closest(".field")?.querySelector(".explain");
    if (help) help.replaceChildren("A DI is a dry recording of your guitar, straight from the interface (WAV, 44.1 to 192 kHz). "
      + "The scores then use your playing. After the run, the Listen menu has the built-in clips and your "
      + "newest DIs (up to 4, this one first). The model never trains on them. ", diButton("Upload your playing (WAV)"));
    const sig = document.querySelector("#input")?.closest(".field")?.querySelector(".explain");
    if (sig) sig.replaceChildren("Or use your own reamp signal (WAV, 44.1 to 192 kHz). ", diButton());
  }
  async function refreshUploads() {
    const u = await getJSON("/api/uploads");
    dis = u.dis;
    for (const [id, empty] of [["input", "Training Signal (recommended)"], ["valInput", "None"]]) {
      const sel = document.getElementById(id);
      if (sel && sel.tagName === "SELECT") fillDiSelect(sel, empty);
    }
    const used = $("#uploadUsed");
    if (used) used.textContent = `${mb(u.used_bytes)} of ${mb(u.quota_bytes)} used`;
    renderManage(u);
    return u;
  }

  function renderManage(u) {
    const box = $("#uploadList");
    if (!box) return;
    const rows = [...u.teachers.map((r) => [r, "model"]), ...u.dis.map((r) => [r, "DI"]), ...(u.cabs || []).map((r) => [r, "cab"])];
    box.replaceChildren(...rows.map(([r, kind]) => h("div", { class: "upload-row" },
      h("span", { class: "nm", title: r.upload_name }, r.upload_name), h("span", { class: "tag" }, `${kind} · ${mb(r.size)}`),
      h("button", { type: "button", class: "rm", "aria-label": `Delete ${r.upload_name}`, onclick: () => remove(r) },
        h("span", { class: "i i-remove", "aria-hidden": "true" })))));
    if (!rows.length) box.append(h("div", { class: "empty" }, "Nothing uploaded yet."));
  }

  async function remove(r) {
    if (!confirm(`Delete ${r.upload_name}? Runs you already finished keep their results.`)) return;
    try {
      await getJSON(`/api/uploads/${r.id}`, { method: "DELETE" });
      if (window.distillCabsChanged) window.distillCabsChanged();
      await refreshUploads();
      if (window.distillReloadLibrary) await window.distillReloadLibrary();
    } catch (e) { say(e.message, "err"); }
  }

  function say(text, cls) {
    const m = $("#uploadMsg");
    if (m) { m.textContent = text; m.className = "msg" + (cls ? " " + cls : ""); }
  }

  // Every file is tried, even after one is refused; the summary says what happened to each.
  async function uploadFiles(files) {
    const list = [...files];
    const done = [], same = [], refused = [];
    for (const [i, f] of list.entries()) {
      const ext = f.name.toLowerCase().split(".").pop();
      if (ext !== "nam" && ext !== "wav") { refused.push(`${f.name}: only .nam captures and .wav DIs`); continue; }
      say(`Uploading ${i + 1} of ${list.length}: ${f.name}…`);
      const body = new FormData();
      body.append("kind", ext === "nam" ? "teacher" : "di");
      body.append("file", f);
      try {
        const r = await getJSON("/api/uploads", { method: "POST", body });
        if (r.duplicate) same.push(r.existing_name && r.existing_name !== f.name
          ? `${f.name} is already in your library as ${r.existing_name}` : `${f.name} was already uploaded`);
        else done.push(f.name);
      } catch (e) { refused.push(e.message.replace(/\.$/, "")); }
    }
    await refreshUploads().catch(() => {});
    if (window.distillReloadLibrary) await window.distillReloadLibrary();
    const parts = [];
    if (done.length) parts.push(`Uploaded ${done.length} file${done.length === 1 ? "" : "s"}.`);
    if (same.length) parts.push(same.join("; ") + ".");
    if (refused.length) parts.push(`${refused.length} refused: ${refused.join("; ")}.`);
    say(parts.join(" "), refused.length ? "err" : "ok");
  }

  function uploadZone() {
    const lib = $("section.library");
    if (!lib) return;
    const picker = h("input", { id: "uploadPicker", type: "file", accept: ".nam,.wav", multiple: true, hidden: true,
      onchange: (e) => { uploadFiles(e.target.files); e.target.value = ""; } });
    const zone = h("div", { class: "upload-zone", tabindex: "0", role: "button",
      "aria-label": "Upload .nam captures or DI .wav files",
      onclick: () => picker.click(), onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); picker.click(); } },
      ondragover: (e) => { e.preventDefault(); zone.classList.add("over"); },
      ondragleave: () => zone.classList.remove("over"),
      ondrop: (e) => { e.preventDefault(); zone.classList.remove("over"); uploadFiles(e.dataTransfer.files); } },
      h("span", { class: "i i-add", "aria-hidden": "true" }),
      h("span", {}, h("b", {}, "Upload captures or DIs"), h("br"), ".nam files you own, or a DI .wav (a dry recording of your guitar, used to preview the blend)"));
    const manage = h("details", { class: "upload-manage" }, h("summary", {}, h("span", { id: "uploadUsed" }, ""), " · manage"),
      h("div", { id: "uploadList", class: "upload-list" }));
    lib.querySelector(".lib-controls").before(h("div", { class: "uploads" }, zone, picker,
      h("p", { id: "uploadMsg", class: "msg", role: "status" }), manage));
  }

  // ---------- start ----------

  function start() {
    const isApp = !!$("#libList");
    if (!isApp) return; // the monitor needs only the token
    topBar();
    // The 2,000-step quick test is for development; customers get Normal and Long only.
    document.querySelector('#steps option[value="2000"]')?.remove();
    uploadZone();
    diPickers();
    refreshUploads().catch(() => {});
    refreshMe().then((me) => {
      if (me.granted_now) notice(`Welcome! You have ${me.balance.toLocaleString("en-US")} free credits. Upload a few captures you own and blend them.`, "ok");
      else if (me.grant_note && !me.free_grant_given) notice(me.grant_note);
    }).catch(() => {});
  }
  start(); // injected at the end of <body>, so the page's elements already exist
})();
