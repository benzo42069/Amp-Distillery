// The landing page's sign-in panel: Create account / Sign in, each with Google, Apple, or email
// and password. A one-time email code is offered as a fallback on the Sign in tab.
import { session, signInWith, googleButton, signUp, signInPassword, resetPassword, resendConfirm, emailLink, emailCode, config } from "/auth.js";

const $ = (s) => document.querySelector(s);
const say = (t, cls = "") => { $("#msg").textContent = t; $("#msg").className = "msg " + cls; };
const HAS_ACCOUNT = "distill-has-account";
let mode = "up", pending = "";  // "up" (create account) or "in" (sign in); pending: email awaiting confirmation

function remember() { try { localStorage.setItem(HAS_ACCOUNT, "1"); } catch (e) {} }

function setMode(m) {
  mode = m;
  $("#tabUp").setAttribute("aria-selected", String(m === "up"));
  $("#tabIn").setAttribute("aria-selected", String(m === "in"));
  $("#pwSubmit").textContent = m === "up" ? "Create account" : "Sign in";
  $("#password").autocomplete = m === "up" ? "new-password" : "current-password";
  $("#password").placeholder = m === "up" ? "At least 8 characters" : "";
  $("#forgot").hidden = m === "up";
  $("#useCode").hidden = m === "up";
  $("#agree").firstChild.textContent = m === "up" ? "By creating an account you agree to the " : "By signing in you agree to the ";
  show("#authMain");
  say("");
}

function show(id) {
  for (const s of ["#authMain", "#codeForm", "#checkEmail"]) $(s).hidden = s !== id;
}

// Supabase's messages, in our words.
function friendly(e) {
  const m = (e && e.message) || String(e);
  if (/invalid login credentials/i.test(m)) return "That email and password don't match. Try again, or use Forgot password.";
  if (/email not confirmed/i.test(m)) return "Confirm your email first: open the link we sent you.";
  if (/already registered|already exists/i.test(m)) return "There's already an account with this email. Sign in instead.";
  if (/rate limit|too many/i.test(m)) return "Too many tries. Wait a minute and try again.";
  if (/pwned|leaked|breach|compromised/i.test(m)) return "That password has shown up in a data breach. Pick a different one.";
  if (/password.*(short|least)/i.test(m)) return "Pick a longer password: at least 8 characters.";
  if (/weak/i.test(m)) return "That password is too easy to guess. Pick a longer or less common one.";
  if (/audience|nonce|id_token/i.test(m)) return "Google sign-in isn't working right now. Use email, or try again later.";
  if (/captcha/i.test(m)) return "We couldn't confirm you're not a bot. Reload the page and try again; if it keeps happening, turn off ad or script blockers for this site.";
  if (/token has expired|invalid.*otp|otp.*invalid/i.test(m)) return "That code didn't work. Check it, or ask for a new one.";
  return m;
}

// "Check your email". canResend: a sign-up confirmation can be sent again; a reset is re-sent
// from Forgot password.
function checkEmail(email, text, canResend = true) {
  pending = canResend ? email : "";
  $("#resend").hidden = !canResend;
  $("#checkText").replaceChildren(text.before, Object.assign(document.createElement("b"), { textContent: email }), text.after);
  show("#checkEmail");
  say("");
}

// Google and Apple show only when switched on (AUTH_PROVIDERS); otherwise email is the only way in.
config().then((c) => {
  $("#grant").textContent = c.free_grant.toLocaleString("en-US");
  const on = new Set(c.providers || []);
  $("#google").hidden = !on.has("google");
  if (on.has("google") && c.google_client_id) {
    // Google's own button. No redirect fallback: once Google's consent screen is branded, the
    // Supabase callback is no longer an allowed redirect, so that button would only show an error.
    const box = $("#googleGsi"), fallback = () => {
      box.hidden = true;
      $("#orEmail").hidden = !on.has("apple");
      say("Google sign-in didn't load (an ad or tracker blocker can stop it). Reload to try again, or use email.", "err");
    };
    box.hidden = false;
    $("#google").hidden = true;
    // false: not usable here (local dev login), so quietly no Google; a throw: Google's script didn't load.
    googleButton(box, () => { remember(); location.href = "/app.html"; }, (e) => say(friendly(e), "err"))
      .then((ok) => { if (!ok) { box.hidden = true; $("#orEmail").hidden = !on.has("apple"); } }).catch(fallback);
  }
  $("#apple").hidden = !on.has("apple");
  $("#orEmail").hidden = !on.size;
}).catch(() => {});

// Arriving from an email link opened in another browser: the link worked (or can be re-sent),
// but this browser has no session yet.
const arrived = new URLSearchParams(location.search).get("from");
const linkError = new URLSearchParams(location.hash.slice(1)).get("error_description") ||
  new URLSearchParams(location.search).get("error_description");
if (arrived === "confirm") queueMicrotask(() => {
  setMode(linkError ? "up" : "in");
  if (linkError) say(`That confirmation link didn't work (${linkError}). Create the account again, or sign in if you already confirmed.`, "err");
  else say("Your email is confirmed. Sign in to continue.", "ok");
});
session().then((s) => { if (s) location.href = "/app.html"; }).catch((e) => say(friendly(e), "err"));

let returning = false;
try { returning = !!localStorage.getItem(HAS_ACCOUNT); } catch (e) {}
setMode(location.hash === "#signin" || returning ? "in" : "up");
$("#tabUp").onclick = () => setMode("up");
$("#tabIn").onclick = () => setMode("in");
for (const b of document.querySelectorAll(".back")) b.onclick = () => setMode(mode);

$("#google").onclick = () => { remember(); signInWith("google").catch((e) => say(friendly(e), "err")); };
$("#apple").onclick = () => { remember(); signInWith("apple").catch((e) => say(friendly(e), "err")); };

$("#showPw").onclick = () => {
  const on = $("#password").type === "password";
  $("#password").type = on ? "text" : "password";
  $("#showPw").textContent = on ? "Hide" : "Show";
  $("#showPw").setAttribute("aria-pressed", String(on));
};

$("#pwForm").onsubmit = async (ev) => {
  ev.preventDefault();
  const email = $("#email").value.trim(), pw = $("#password").value;
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) { say("Enter your email address.", "err"); $("#email").focus(); return; }
  if (mode === "up" && pw.length < 8) { say("Pick a password of at least 8 characters.", "err"); $("#password").focus(); return; }
  if (!pw) { say("Enter your password.", "err"); $("#password").focus(); return; }
  say(mode === "up" ? "Creating your account…" : "Signing in…", "wait");
  try {
    if (mode === "up") {
      const { session: s } = await signUp(email, pw);
      remember();
      if (s) { location.href = "/app.html"; return; }
      checkEmail(email, { before: "We sent a confirmation link to ", after: ". Open it to finish creating your account. It can take a minute; check spam too." });
    } else {
      await signInPassword(email, pw);
      remember();
      location.href = "/app.html";
    }
  } catch (e) { say(friendly(e), "err"); }
};

$("#forgot").onclick = async () => {
  const email = $("#email").value.trim();
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) { say("Type your email above first, then press Forgot password.", "err"); $("#email").focus(); return; }
  say("Sending…", "wait");
  try {
    await resetPassword(email);
    checkEmail(email, { before: "If there's an account for ", after: ", we've sent it a link to choose a new password." }, false);
  } catch (e) { say(friendly(e), "err"); }
};

$("#resend").onclick = async () => {
  if (!pending) return;
  say("Sending…", "wait");
  try { await resendConfirm(pending); say("Sent again.", "ok"); } catch (e) { say(friendly(e), "err"); }
};

$("#useCode").onclick = async () => {
  const email = $("#email").value.trim();
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) { say("Type your email above first.", "err"); $("#email").focus(); return; }
  say("Sending…", "wait");
  try {
    await emailLink(email);
    $("#codeTo").textContent = email; show("#codeForm"); say("");
    $("#code").focus();
  } catch (e) { say(friendly(e), "err"); }
};

$("#codeForm").onsubmit = async (ev) => {
  ev.preventDefault();
  say("Checking…", "wait");
  try { await emailCode($("#email").value.trim(), $("#code").value.trim()); remember(); location.href = "/app.html"; }
  catch (e) { say(friendly(e), "err"); }
};


$(".login-jump").onclick = (event) => {
  event.preventDefault();
  setMode("in");
  $("#signin").scrollIntoView({ block: "start" });
  $("#email").focus({ preventScroll: true });
};
