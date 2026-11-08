"""M5 routes: the account page's API, the health report, rate limits and security headers.

  GET    /api/account               what we hold for the signed-in user
  DELETE /api/account {confirm}     delete it all (confirm = DELETE)
  GET    /healthz                   database, dispatcher heartbeat, queue; 503 when unhealthy
"""
from __future__ import annotations

import hmac
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException, Request
from fastapi.responses import JSONResponse

from . import ops as O
from .auth import User
from .ratelimit import client_ip

# Largest body each path may send, checked from Content-Length before anything reads it, so
# an unauthenticated caller can't make the 1 GB box buffer and parse 100 MB (Cloudflare's limit).
# Uploads have their own limit (routes_runs.cap_upload_size); /_storage/ is local development only.
BODY_LIMITS = (("/api/uploads", None), ("/worker/", 4 * 1024 * 1024), ("/webhooks/", 1024 * 1024),
               ("/api/", 64 * 1024), ("/_storage/", None))
PUBLIC_API = ("/api/config", "/api/packs")  # every other /api/ and /worker/ call needs a Bearer token

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "X-Frame-Options": "DENY",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=()",
}


def body_refusal(request: Request) -> JSONResponse | None:
    """A 401/411/413 for a request we won't read, or None."""
    path = request.url.path
    limit = next((n for prefix, n in BODY_LIMITS if path == prefix or path.startswith(prefix)), "none")
    if limit == "none":
        return None
    if path.startswith(("/api/", "/worker/")) and path not in PUBLIC_API and \
            not request.headers.get("authorization", "").lower().startswith("bearer "):
        msg = "job token needed" if path.startswith("/worker/") else "Please sign in."
        return JSONResponse({"detail": msg, "error": msg}, status_code=401)
    if limit is None:
        return None
    raw = request.headers.get("content-length")
    if raw is None:
        if "transfer-encoding" in request.headers:  # a streamed body of unknown size
            return JSONResponse({"detail": "Send a Content-Length."}, status_code=411)
        return None
    try:
        n = int(raw)
    except ValueError:
        return JSONResponse({"detail": "Bad Content-Length."}, status_code=400)
    if n > limit:
        return JSONResponse({"detail": "Request too large."}, status_code=413)
    return None


def content_security_policy(supabase_url: str, public_url: str = "", google: bool = False,
                            turnstile: bool = False) -> str:
    """Scripts only from this site (supabase-js is served from /static/vendor). Supabase is
    reached for sign-in (fetch) and preview audio (signed storage links). Cloudflare injects
    its Web Analytics beacon into every page, so its two hosts are allowed too. public_url is
    where local storage's signed links point (development), which may not be the page's origin
    (127.0.0.1 vs localhost). google: allow Google's sign-in script and its button frame.
    turnstile: allow Cloudflare Turnstile's script and its challenge frame."""
    origins = []
    for u in (supabase_url, public_url):
        parts = urlsplit(u.strip())
        if parts.scheme in ("http", "https") and parts.netloc:
            o = f"{parts.scheme}://{parts.netloc}"
            if o not in origins:
                origins.append(o)
    supa = " ".join(origins)
    beacon_js, beacon_api = "https://static.cloudflareinsights.com", "https://cloudflareinsights.com"
    gsi = "https://accounts.google.com/gsi/"
    ts = "https://challenges.cloudflare.com"
    frames = ([gsi] if google else []) + ([ts] if turnstile else [])
    return "; ".join([
        "default-src 'self'",
        f"script-src 'self' {beacon_js}" + (f" {gsi}client" if google else "") + (f" {ts}" if turnstile else ""),
        f"connect-src 'self' {supa} {beacon_api}".rstrip() + (f" {gsi}" if google else ""),
        *([f"frame-src {' '.join(frames)}"] if frames else []),
        f"media-src 'self' blob: {supa}".rstrip(),
        "img-src 'self' data: blob:",
        "style-src 'self' 'unsafe-inline'" + (f" {gsi}style" if google else ""),  # inline styles: the dashboard
        "font-src 'self'",
        "frame-ancestors 'none'",
        "object-src 'none'",
        "base-uri 'none'",
        "form-action 'self'",
    ])


def register(app, s, current_user) -> None:
    https = s.settings.public_url.startswith("https://")
    csp = content_security_policy(s.settings.supabase_url, s.settings.public_url,
                                  google=bool(s.settings.google_client_id) and "google" in s.settings.auth_providers,
                                  turnstile=bool(s.settings.turnstile_site_key))

    @app.middleware("http")
    async def limits_and_headers(request: Request, call_next):
        path = request.url.path
        try:
            if s.limiter is not None and path.startswith(("/api/", "/worker/", "/webhooks/")):
                s.limiter.hit("worker" if path.startswith("/worker/") else "api", client_ip(request))
        except HTTPException as e:
            return JSONResponse({"detail": e.detail}, status_code=e.status_code, headers=e.headers)
        response = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            response.headers.setdefault(k, v)
        response.headers.setdefault("Content-Security-Policy", csp)
        if https:
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        if path.startswith(("/api/", "/worker/")):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.middleware("http")
    async def refuse_unread_bodies(request: Request, call_next):
        # Registered last, so it runs first: before the rate limits, routing and body parsing.
        return body_refusal(request) or await call_next(request)

    @app.exception_handler(O.AccountBusy)
    async def busy(_, e):
        return JSONResponse({"detail": str(e)}, status_code=409)

    @app.get("/api/account")
    def get_account(user: User = Depends(current_user)):
        return O.account(s.db, user.id)

    @app.delete("/api/account")
    def delete_account(body: dict, user: User = Depends(current_user)):
        s.limit("account", user.id)
        # DELETE, not the email: the site never shows the email (an Apple relay address is unguessable).
        if str(body.get("confirm") or "").strip().lower() != "delete":
            raise ValueError("Type DELETE to confirm.")
        try:
            did = O.delete_account(s.db, s.storage, s.auth_admin, user.id)
        except O.AccountBusy:
            raise
        except Exception as e:
            print(f"ALERT account delete {user.id} failed: {e!r}", flush=True)
            raise HTTPException(502, "Your account couldn't be fully deleted. Try again in a minute; "
                                     "if it keeps failing, email support.") from None
        print(f"account deleted {user.id}: {did}", flush=True)
        return dict(ok=True)

    @app.get("/healthz")
    def healthz(request: Request):
        report, ok = O.health(s)
        key = s.settings.health_key
        if not (key and hmac.compare_digest(request.headers.get("x-health-key", ""), key)):
            # Public: whether it's up, never how busy it is.
            report = {k: report[k] for k in ("ok", "database", "dispatcher") if k in report}
        return JSONResponse(report, status_code=200 if ok else 503, headers={"Cache-Control": "no-store"})
