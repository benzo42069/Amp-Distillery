// The page the "Forgot password" email links to. supabase-js turns the link's code into a short
// recovery session (detectSessionInUrl); with that, the new password is saved with updateUser.
// The form appears only once supabase-js reports PASSWORD_RECOVERY, which it does only after
// exchanging a real recovery link (a made-up ?code= is ignored), so an ordinary signed-in
// session doesn't get a password form here. (The server-side control is Supabase's "Secure
// password change" setting.)
import { supa, updatePassword } from "/auth.js";

const $ = (s) => document.querySelector(s);
const say = (t, cls = "") => { $("#msg").textContent = t; $("#msg").className = "msg " + cls; };
const fromLink = /[?&#](code|token_hash|access_token)=/.test(location.search + location.hash);
const linkError = new URLSearchParams(location.hash.slice(1) || location.search).get("error_description");

// Resolves true when supabase-js has turned this visit's link into a recovery session.
async function recovered() {
  const client = await supa();
  return new Promise((resolve) => {
    const { data } = client.auth.onAuthStateChange((event) => {
      if (event === "PASSWORD_RECOVERY") { data.subscription.unsubscribe(); resolve(true); }
    });
    setTimeout(() => { data.subscription.unsubscribe(); resolve(false); }, 8000);
  });
}

if (!fromLink) {
  say(linkError ? `This link didn't work (${linkError}). Ask for a new one from Forgot password on the sign-in page.`
    : "Open the link in your password reset email to choose a new password. To get one, use Forgot password on the sign-in page.", "err");
} else {
  recovered().then((ok) => {
    if (!ok) {
      say("We couldn't open this link here. Open it in the same browser where you asked for it, " +
          "or ask for a new one from Forgot password on the sign-in page. Links expire after an hour.", "err");
      return;
    }
    history.replaceState(null, "", "/reset.html");  // the code is single-use; keep it out of history
    $("#resetForm").hidden = false; say(""); $("#password").focus();
  }).catch((e) => say(e.message, "err"));
}

$("#resetForm").onsubmit = async (ev) => {
  ev.preventDefault();
  const a = $("#password").value, b = $("#password2").value;
  if (a.length < 8) { say("Pick a password of at least 8 characters.", "err"); return; }
  if (a !== b) { say("The two passwords don't match.", "err"); return; }
  say("Saving…", "wait");
  try {
    await updatePassword(a);
    try { localStorage.setItem("distill-has-account", "1"); } catch (e) {}
    say("Saved. Taking you to the app…", "ok");
    setTimeout(() => { location.href = "/app.html"; }, 800);
  } catch (e) {
    const m = e.message || "";
    say(/same.*password|different from the old/i.test(m) ? "That's your current password. Pick a new one."
      : /pwned|leaked|breach/i.test(m) ? "That password has shown up in a data breach. Pick a different one."
      : /weak|short|least/i.test(m) ? "That password is too easy to guess. Pick a longer one." : m, "err");
  }
};
