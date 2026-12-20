"""FastAPI app: the only thing that holds the service keys (hosting plan, section 1).

    uvicorn server.app:app --port 8780          # settings from the environment

Routes:
  GET  /api/config          public settings the browser needs (Supabase URL, anon key, packs)
  GET  /api/me              the signed-in user's profile and balance; pays the free grant
  ...                       account, /healthz, rate limits, security headers: routes_ops.py
  ...                       uploads, runs, the worker protocol and the dashboard: routes_runs.py
  ...                       packs, checkout, the payment webhook, credit history: routes_pay.py
  /                         the website (server/web)
"""
from __future__ import annotations

from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse

from . import credits as C
from .assets import VersionedFiles, version as asset_version
from .auth import User, Verifier, bearer
from .config import Settings
from .db import Db
from .gpu import from_settings as gpu_from_settings
from .ops import auth_admin_from_settings
from .ratelimit import Limiter, browser_id, client_ip
from .routes_ops import register as register_ops
from .routes_pay import register as register_pay
from .routes_runs import Loops, register as register_runs
from .storage import from_settings as storage_from_settings

WEB = Path(__file__).resolve().parent / "web"
DASHBOARD_STATIC = Path(__file__).resolve().parent.parent / "distill" / "static"  # styles, fonts, art


class Services:
    """Everything a request handler needs; tests build one with fakes."""

    def __init__(self, settings: Settings, db: Db, verifier: Verifier, storage=None, gpu=None, auth_admin=None):
        self.settings, self.db, self.verifier = settings, db, verifier
        self.auth_admin = auth_admin if auth_admin is not None else auth_admin_from_settings(settings, db)
        self.limiter = None  # made per app in create_app (server/ratelimit.py)
        self.storage = storage if storage is not None else storage_from_settings(settings)
        self.gpu = gpu if gpu is not None else gpu_from_settings(settings)
        self.loops = None
        self.payments = None  # the payment provider adapter, made on first use (routes_pay.py)

    def limit(self, rule: str, key: str) -> None:
        """Count one request against a per-user rate limit; 429 when over."""
        if self.limiter is not None:
            self.limiter.hit(rule, key)

    def kick(self) -> None:
        """Wake the dispatcher (a no-op when the background loops are off, as in tests)."""
        if self.loops is not None:
            self.loops.kick()


def create_app(services: Services) -> FastAPI:
    app = FastAPI(title="The Amp Distillery", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.services = services
    s = services
    s.limiter = Limiter() if s.settings.rate_limits else None
    s.asset_version = asset_version(WEB, DASHBOARD_STATIC)  # cache-busting, server/assets.py

    def current_user(request: Request) -> User:
        return s.verifier.verify(bearer(request))

    @app.exception_handler(ValueError)
    async def bad_request(_, e: ValueError):
        return JSONResponse({"detail": str(e)}, status_code=400)

    @app.exception_handler(PermissionError)
    async def gone(_, e: PermissionError):
        return JSONResponse({"detail": "Please sign in again."}, status_code=401)

    @app.get("/api/config")
    def config():
        return dict(supabase_url=s.settings.supabase_url, supabase_anon_key=s.settings.supabase_anon_key,
                    free_grant=C.FREE_GRANT, credits_per_teacher=C.CREDITS_PER_TEACHER,
                    min_steps=C.MIN_STEPS, max_steps=C.MAX_STEPS, dev_login=s.settings.dev_login,
                    providers=sorted(s.settings.auth_providers),
                    google_client_id=s.settings.google_client_id if "google" in s.settings.auth_providers else "",
                    turnstile_site_key=s.settings.turnstile_site_key)

    if s.settings.dev_login:
        import time as _time
        import uuid as _uuid

        import jwt as _jwt

        # The legacy development harness already provides its own local session.
        @app.get("/")
        @app.get("/index.html")
        def dev_home():
            return RedirectResponse("/app")

        @app.post("/dev/sign-in")
        def dev_sign_in(body: dict):
            """Local development only (see Settings.check): a confirmed user and a 12-hour token."""
            email = str(body.get("email") or "dev@localhost")[:200]
            row = s.db.one("select id from auth.users where email = %s", (email,))
            uid = str(row["id"]) if row else str(_uuid.uuid4())
            if not row:
                s.db.one("insert into auth.users (id, email, email_confirmed_at) values (%s, %s, now()) returning id",
                         (uid, email))
            token = _jwt.encode(dict(sub=uid, email=email, aud="authenticated", role="authenticated",
                                     exp=int(_time.time()) + 12 * 3600), s.settings.supabase_jwt_secret, algorithm="HS256")
            return dict(access_token=token, email=email)

    @app.get("/api/me")
    def me(request: Request, user: User = Depends(current_user)):
        r = C.ensure_profile(s.db, user.id, user.email, client_ip(request), browser_id(request))
        p = r["profile"]
        return dict(user_id=user.id, display_name=p["display_name"],  # no email: the pages never show it
                    balance=r["balance"], free_grant_given=p["free_grant_given"],
                    granted_now=r["granted_now"], grant_note=r["grant_note"],
                    storage_bytes=p["storage_bytes"])

    register_runs(app, s, current_user)
    register_pay(app, s, current_user)
    register_ops(app, s, current_user)  # last, so its middleware runs first

    if s.settings.background:
        def start_loops():
            s.loops = Loops(s)
            s.loops.start()

        def stop_loops():
            if s.loops is not None:
                s.loops.stop()
        app.router.on_startup.append(start_loops)
        app.router.on_shutdown.append(stop_loops)

    app.mount("/static", VersionedFiles(directory=DASHBOARD_STATIC, asset_version=s.asset_version), name="static")
    app.mount("/", VersionedFiles(directory=WEB, html=True, asset_version=s.asset_version), name="web")
    return app


def build_from_env() -> FastAPI:
    settings = Settings()
    settings.check()
    return create_app(Services(settings, Db(settings.database_url),
                               Verifier(settings.supabase_url, settings.supabase_jwt_secret)))


def __getattr__(name):  # `uvicorn server.app:app` builds from the environment on first use
    if name == "app":
        return build_from_env()
    raise AttributeError(name)
