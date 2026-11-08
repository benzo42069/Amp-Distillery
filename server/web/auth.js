// Sign-in for the hosted site. Supabase Auth runs Google, Apple, email + password and the emailed code;
// our API only ever sees the session token, sent as a Bearer header on every call.
// Served from our own origin (no CDN): the CSP allows scripts from this site only.
const SUPABASE_JS = "/static/vendor/supabase-2.45.4.min.js";

let _client = null, _config = null;

async function loadScript(src) {
  await new Promise((ok, fail) => {
    const s = document.createElement("script");
    s.src = src; s.onload = ok; s.onerror = () => fail(new Error("Could not load the sign-in library."));
    document.head.appendChild(s);
  });
}

export async function config() {
  if (!_config) _config = await (await fetch("/api/config")).json();
  return _config;
}

// Local development without a Supabase project (server.dev): sign in as dev@localhost.
function devClient() {
  const KEY = "distill-dev-session";
  return { auth: {
    async getSession() {
      let s = null;
      try { s = JSON.parse(localStorage.getItem(KEY)); } catch (e) {}
      if (!s) {
        const r = await fetch("/dev/sign-in", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
        s = await r.json();
        try { localStorage.setItem(KEY, JSON.stringify(s)); } catch (e) {}
      }
      return { data: { session: s } };
    },
    async signOut() { try { localStorage.removeItem(KEY); } catch (e) {} return {}; },
  } };
}

export async function supa() {
  if (_client) return _client;
  const c = await config();
  if (c.dev_login) return (_client = devClient());
  if (!c.supabase_url || !c.supabase_anon_key) throw new Error("Sign-in isn't set up on this server yet.");
  if (!window.supabase) await loadScript(SUPABASE_JS);
  _client = window.supabase.createClient(c.supabase_url, c.supabase_anon_key, {
    auth: { flowType: "pkce", persistSession: true, autoRefreshToken: true, detectSessionInUrl: true },
  });
  return _client;
}

// A random id kept in this browser. The API uses it only to give free credits once per browser;
// clearing site data makes a new one, which is fine: it stops casual repeat sign-ups, nothing more.
const BROWSER_KEY = "distill-browser";
export function browserId() {
  try {
    let id = localStorage.getItem(BROWSER_KEY);
    if (!id || !/^[A-Za-z0-9_-]{16,64}$/.test(id)) {
      id = Array.from(crypto.getRandomValues(new Uint8Array(18)), (b) => b.toString(16).padStart(2, "0")).join("");
      localStorage.setItem(BROWSER_KEY, id);
    }
    return id;
  } catch (e) { return ""; }  // storage blocked: the API just skips this check
}

// Cloudflare Turnstile: a bot check before every sign-up, password sign-in, code request and
// reset email (the calls Supabase checks; Google's ID-token sign-in and code checking are not
// checked, so they skip it). Usually invisible. When Cloudflare wants a click, a panel asks for
// it and the person gets two minutes instead of the usual 20 s. Each token works once, so every
// call gets a fresh one. It never throws: if the check can't run (script blocked, Cloudflare
// down, no answer in time) the call goes ahead without a token, Supabase refuses it, and
// index.js friendly() explains.
const TURNSTILE = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
const CAPTCHA_WAIT_MS = 20000;         // load Cloudflare's script and run the invisible check
const CAPTCHA_CLICK_WAIT_MS = 120000;  // once Cloudflare asks for a click
export async function captcha() {
  let c;
  try { c = await config(); } catch (e) { return undefined; }
  if (!c.turnstile_site_key || c.dev_login) return undefined;
  const box = document.createElement("div");
  box.className = "captcha";
  const note = document.createElement("p");
  note.className = "captcha-note";
  note.setAttribute("role", "status");
  const slot = document.createElement("div");
  box.append(note, slot);
  let id = null, timer = null, settled = false;
  const token = new Promise((ok) => {
    const done = (t) => { settled = true; ok(t); };
    timer = setTimeout(() => done(undefined), CAPTCHA_WAIT_MS);
    (async () => {
      if (!window.turnstile) await loadScript(TURNSTILE);
      if (settled) return;  // gave up while the script loaded: don't leave a widget behind
      document.body.appendChild(box);
      id = window.turnstile.render(slot, {
        sitekey: c.turnstile_site_key, appearance: "interaction-only", action: "sign-in",
        callback: (t) => done(t),
        "error-callback": () => done(undefined),
        "timeout-callback": () => done(undefined),
        "before-interactive-callback": () => {
          box.classList.add("asking");
          note.textContent = "One more step: tick the box below to confirm you're human.";  // set now so screen readers announce it
          clearTimeout(timer);
          timer = setTimeout(() => done(undefined), CAPTCHA_CLICK_WAIT_MS);
        },
        "after-interactive-callback": () => box.classList.remove("asking"),
      });
    })().catch(() => done(undefined));
  });
  const t = await token;
  clearTimeout(timer);
  try { if (id !== null) window.turnstile.remove(id); } catch (e) {}
  box.remove();
  return t;
}

export async function session() {
  const { data } = await (await supa()).auth.getSession();
  return data.session;
}

// Google's own button (Google Identity Services). Its ID token goes straight to Supabase, so
// Google shows this site, not the Supabase project's address. Returns false when not set up.
const GSI = "https://accounts.google.com/gsi/client";
export async function googleButton(box, done, failed) {
  const c = await config();
  if (!c.google_client_id || c.dev_login) return false;
  if (!window.google?.accounts?.id) await loadScript(GSI);
  const raw = Array.from(crypto.getRandomValues(new Uint8Array(24)), (b) => b.toString(16).padStart(2, "0")).join("");
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(raw)));
  const hashed = Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
  window.google.accounts.id.initialize({
    client_id: c.google_client_id, nonce: hashed, ux_mode: "popup", auto_select: false, itp_support: true,
    callback: async (r) => {
      try {
        const { error } = await (await supa()).auth.signInWithIdToken({
          provider: "google", token: r.credential, nonce: raw });
        if (error) throw error;
        done();
      } catch (e) { failed(e); }
    },
  });
  window.google.accounts.id.renderButton(box, {
    type: "standard", theme: "filled_black", size: "large", shape: "pill", text: "continue_with",
    logo_alignment: "center", width: Math.max(200, Math.min(400, Math.round(box.getBoundingClientRect().width) || 320)),
  });
  return true;
}

export async function signInWith(provider) {  // "google" | "apple"
  const { error } = await (await supa()).auth.signInWithOAuth({
    provider, options: { redirectTo: location.origin + "/app.html" },
  });
  if (error) throw error;
}

// Email and password. With "Confirm email" on in Supabase, signUp returns no session until the
// emailed link is opened; the caller shows "Check your email" in that case.
export async function signUp(email, password) {
  // The link lands on the sign-in page: in this browser it signs straight in (and moves on to
  // the app); opened in another browser it says the email is confirmed and asks to sign in.
  const { data, error } = await (await supa()).auth.signUp({
    email, password, options: { emailRedirectTo: location.origin + "/?from=confirm", captchaToken: await captcha() },
  });
  if (error) throw error;
  // An existing, confirmed address comes back as a user with no identities (Supabase hides
  // whether the address is registered). Treat it as "sign in instead".
  if (data.user && Array.isArray(data.user.identities) && data.user.identities.length === 0) {
    throw new Error("User already registered");
  }
  return { session: data.session };
}

export async function signInPassword(email, password) {
  const { error } = await (await supa()).auth.signInWithPassword({ email, password, options: { captchaToken: await captcha() } });
  if (error) throw error;
}

export async function resendConfirm(email) {
  const { error } = await (await supa()).auth.resend({
    type: "signup", email, options: { emailRedirectTo: location.origin + "/?from=confirm", captchaToken: await captcha() },
  });
  if (error) throw error;
}

export async function resetPassword(email) {
  const { error } = await (await supa()).auth.resetPasswordForEmail(email, { redirectTo: location.origin + "/reset.html", captchaToken: await captcha() });
  if (error) throw error;
}

export async function updatePassword(password) {
  const { error } = await (await supa()).auth.updateUser({ password });
  if (error) throw error;
}

// A one-time code (and link) by email: the fallback for people who'd rather not use a password.
export async function emailLink(email) {
  const { error } = await (await supa()).auth.signInWithOtp({
    email, options: { emailRedirectTo: location.origin + "/app.html", shouldCreateUser: true, captchaToken: await captcha() },
  });
  if (error) throw error;
}

export async function emailCode(email, token) {
  const { error } = await (await supa()).auth.verifyOtp({ email, token, type: "email" });
  if (error) throw error;
}

export async function signOut() {
  await (await supa()).auth.signOut();
  location.href = "/";
}

// fetch() for our API with the session token. Sends people to sign in when it has expired.
export async function api(path, opts = {}) {
  const s = await session();
  if (!s) { location.href = "/#signin"; throw new Error("Please sign in."); }
  const headers = Object.assign({ Authorization: `Bearer ${s.access_token}`, "X-Browser-Id": browserId() }, opts.headers || {});
  if (opts.json !== undefined) { headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(opts.json); }
  const r = await fetch(path, Object.assign({}, opts, { headers }));
  if (r.status === 401) {
    // Drop the local session first, or the sign-in page sends us straight back here.
    try { await (await supa()).auth.signOut({ scope: "local" }); } catch (e) {}
    location.href = "/#signin"; throw new Error("Please sign in again.");
  }
  const data = r.headers.get("content-type")?.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error((data && (data.error || data.detail)) || `Request failed (${r.status})`);
  return data;
}
