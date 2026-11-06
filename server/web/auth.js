// Sign-in for the hosted site. Supabase Auth runs Google, Apple and the emailed link + code;
// our API only ever sees the session token, sent as a Bearer header on every call.
const SUPABASE_JS = "https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2.45.4/dist/umd/supabase.min.js";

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

export async function session() {
  const { data } = await (await supa()).auth.getSession();
  return data.session;
}

export async function signInWith(provider) {  // "google" | "apple"
  const { error } = await (await supa()).auth.signInWithOAuth({
    provider, options: { redirectTo: location.origin + "/app.html" },
  });
  if (error) throw error;
}

export async function emailLink(email) {
  const { error } = await (await supa()).auth.signInWithOtp({
    email, options: { emailRedirectTo: location.origin + "/app.html", shouldCreateUser: true },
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
  const headers = Object.assign({ Authorization: `Bearer ${s.access_token}` }, opts.headers || {});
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
