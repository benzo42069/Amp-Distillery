// The credits page (server/web/credits.html). A file, not inline: the CSP allows no inline script.
import { api, session } from "/auth.js";
const $ = (s) => document.querySelector(s);
const n = (v) => v.toLocaleString("en-US");
const say = (t, cls = "") => { $("#msg").textContent = t; $("#msg").className = "msg " + cls; };
const KIND = { free_grant: "Free credits", purchase: "Bought", hold: "Held for a run", release: "Returned from a run",
               charge: "Run cost", refund: "Refunded payment", admin: "Adjustment" };

async function me() {
  const m = await api("/api/me");
  $("#credits").textContent = `${n(m.balance)} credits`;
  return m;
}

// One line per run: its hold, return and charge rows read like three charges otherwise.
function group(entries) {
  const out = [], runs = new Map();
  for (const e of entries) {
    if (!e.run || !["hold", "release", "charge"].includes(e.kind)) { out.push(e); continue; }
    let g = runs.get(e.run);
    if (!g) { g = { at: e.at, kind: "run", run: e.run, amount: 0, held: 0, back: 0, cost: 0, charged: false }; runs.set(e.run, g); out.push(g); }
    g.amount += e.amount;
    if (e.kind === "hold") g.held += -e.amount;
    else if (e.kind === "release") g.back += e.amount;
    else { g.charged = true; g.cost += -e.amount; }
  }
  // A hold older than the entries shown would leave a release with no hold to net against
  // (a "+" for a run that cost credits): show what the run cost instead.
  for (const g of runs.values()) if (!g.held) g.amount = -g.cost;
  return out;
}

function describe(e) {
  if (e.kind !== "run") {
    const what = KIND[e.kind] || e.kind;
    const detail = e.run ? `“${e.run}”` : (e.note || "");
    return detail ? `${what} · ${detail}` : what;
  }
  if (e.held && e.back >= e.held && !e.charged) return `Run “${e.run}” · nothing charged, all ${n(e.held)} returned`;
  if (e.held && !e.back && !e.charged) return `Run “${e.run}” · ${n(e.held)} held while it runs`;
  // The hold can sit outside the entries shown (older history): then just say what it cost.
  return e.held ? `Run “${e.run}” · ${n(-e.amount)} of the ${n(e.held)} held` : `Run “${e.run}” · ${n(e.cost)} charged`;
}

async function ledger() {
  const { entries } = await api("/api/ledger");
  const box = $("#ledger");
  box.replaceChildren();
  if (!entries.length) { box.innerHTML = '<p class="explain">Nothing yet.</p>'; return; }
  for (const e of group(entries)) {
    const row = document.createElement("div");
    row.className = "ledger-row";
    row.innerHTML = `<span class="when"></span><span class="what"></span><span class="amt ${e.amount < 0 ? "neg" : "pos"}"></span>`;
    row.children[0].textContent = new Date(e.at).toLocaleString();
    row.children[1].textContent = describe(e);
    row.children[2].textContent = `${e.amount > 0 ? "+" : ""}${n(e.amount)}`;
    box.append(row);
  }
}

async function packs() {
  const r = await api("/api/packs");  // with the token: in test mode only test buyers see packs on sale
  const box = $("#packs");
  box.replaceChildren();
  for (const p of r.packs) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "pack-card primary";
    b.disabled = !(r.on_sale && p.available);
    b.innerHTML = `<b></b><span></span>`;
    b.children[0].textContent = `${n(p.credits)} credits`;
    b.children[1].textContent = p.price || "";
    b.onclick = async () => {
      b.disabled = true;
      say("Opening the payment page…");
      try { location.href = (await api("/api/checkout", { method: "POST", json: { pack: p.key } })).url; }
      catch (e) { say(e.message, "err"); b.disabled = false; }
    };
    box.append(b);
  }
  if (!r.on_sale) say("Buying credits opens soon. Your free credits are ready to use in the meantime.", "wait");
}

async function boot() {
  if (!(await session())) { location.href = "/#signin"; return; }
  const start = await me();
  packs().catch((e) => say(e.message, "err"));
  ledger().catch(() => {});
  if (new URLSearchParams(location.search).has("thanks")) {
    // The webhook usually lands within seconds; watch for the balance to change.
    const t = $("#thanks");
    t.hidden = false;
    t.textContent = "Thanks! Your credits will appear here in a moment.";
    for (let i = 0; i < 20; i++) {
      await new Promise((ok) => setTimeout(ok, 3000));
      const m = await me();
      if (m.balance !== start.balance) { t.textContent = "Thanks! Your credits are in."; ledger(); break; }
    }
  }
}
boot().catch((e) => say(e.message, "err"));
