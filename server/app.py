"""FastAPI app: the only thing that holds the service keys (hosting plan, section 1).

    uvicorn server.app:app --port 8780          # settings from the environment

Routes:
  GET  /api/config          public settings the browser needs (Supabase URL, anon key, packs)
  GET  /api/me              the signed-in user's profile and balance; pays the free grant
  /                         the website (server/web)
"""
from __future__ import annotations

from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import credits as C
from .auth import User, Verifier, bearer
from .config import Settings
from .db import Db

WEB = Path(__file__).resolve().parent / "web"
DASHBOARD_STATIC = Path(__file__).resolve().parent.parent / "distill" / "static"  # styles, fonts, art


class Services:
    """Everything a request handler needs; tests build one with fakes."""

    def __init__(self, settings: Settings, db: Db, verifier: Verifier):
        self.settings, self.db, self.verifier = settings, db, verifier


def create_app(services: Services) -> FastAPI:
    app = FastAPI(title="The Amp Distillery", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.services = services
    s = services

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
                    min_steps=C.MIN_STEPS, max_steps=C.MAX_STEPS)

    @app.get("/api/me")
    def me(user: User = Depends(current_user)):
        r = C.ensure_profile(s.db, user.id, user.email)
        p = r["profile"]
        return dict(user_id=user.id, email=p["email"] or user.email, display_name=p["display_name"],
                    balance=r["balance"], free_grant_given=p["free_grant_given"],
                    granted_now=r["granted_now"], grant_note=r["grant_note"],
                    storage_bytes=p["storage_bytes"])

    @app.get("/healthz")
    def healthz():
        try:
            s.db.one("select 1")
        except Exception:
            raise HTTPException(503, "database unreachable") from None
        return dict(ok=True)

    app.mount("/static", StaticFiles(directory=DASHBOARD_STATIC), name="static")
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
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
