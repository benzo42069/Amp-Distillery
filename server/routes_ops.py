"""M5 routes: the account page's API, the health report, rate limits and security headers.

  GET    /api/account               what we hold for the signed-in user
  DELETE /api/account {confirm}     delete it all (confirm = the account's email, or DELETE)
  GET    /healthz                   database, dispatcher heartbeat, queue; 503 when unhealthy
"""
from __future__ import annotations

from fastapi import Depends, HTTPException, Request
from fastapi.responses import JSONResponse

from . import ops as O
from .auth import User
from .ratelimit import client_ip

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "X-Frame-Options": "DENY",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=()",
}


def register(app, s, current_user) -> None:
    https = s.settings.public_url.startswith("https://")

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
        if https:
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        if path.startswith(("/api/", "/worker/")):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.exception_handler(O.AccountBusy)
    async def busy(_, e):
        return JSONResponse({"detail": str(e)}, status_code=409)

    @app.get("/api/account")
    def get_account(user: User = Depends(current_user)):
        return O.account(s.db, user.id)

    @app.delete("/api/account")
    def delete_account(body: dict, user: User = Depends(current_user)):
        s.limit("account", user.id)
        # The page shows the profile email; the token's email is accepted too in case they differ.
        prof = s.db.one("select email from profiles where user_id = %s", (user.id,))
        wants = {e.strip().lower() for e in (user.email, prof["email"] if prof else None) if e} or {"delete"}
        if str(body.get("confirm") or "").strip().lower() not in wants:
            raise ValueError("Type your email address to confirm." if user.email else "Type DELETE to confirm.")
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
    def healthz():
        report, ok = O.health(s)
        return JSONResponse(report, status_code=200 if ok else 503)
