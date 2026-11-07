// The account page (server/web/account.html). A file, not inline: the CSP allows no inline script.
import { api, session, signOut } from "/auth.js";
const $ = (s) => document.querySelector(s);
const n = (v) => v.toLocaleString("en-US");
const say = (t, cls = "") => { $("#msg").textContent = t; $("#msg").className = "msg " + cls; };
const mb = (b) => `${(b / 1048576).toFixed(1)} MB`;

async function boot() {
  if (!(await session())) { location.href = "/#signin"; return; }
  const a = await api("/api/account");
  $("#credits").textContent = `${n(a.balance)} credits`;
  const facts = $("#facts");
  facts.replaceChildren();
  const rows = [["Joined", a.created_at ? new Date(a.created_at).toLocaleDateString() : "–"],
                ["Credits", n(a.balance)], ["Uploads", `${n(a.uploads)} files, ${mb(a.storage_bytes)}`], ["Runs", n(a.runs)]];
  for (const [k, v] of rows) {
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = v;
    facts.append(dt, dd);
  }
  const want = "delete";
  $("#confirm").oninput = () => { $("#delete").disabled = $("#confirm").value.trim().toLowerCase() !== want; };
  if (a.active_runs) say("A run is training. Stop it, or wait for it to finish, before deleting your account.", "wait");
  $("#delete").onclick = async () => {
    $("#delete").disabled = true;
    say("Deleting…");
    try {
      await api("/api/account", { method: "DELETE", json: { confirm: $("#confirm").value } });
      try { await signOut(); } catch (e) {}
      location.href = "/?deleted=1";
    } catch (e) { say(e.message, "err"); $("#delete").disabled = false; }
  };
  $("#signout").onclick = async () => { await signOut(); location.href = "/"; };
}
boot().catch((e) => say(e.message, "err"));
