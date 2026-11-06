"""Settings, all from the environment (the API host's secret store in production).

Secrets never live in the repo, the browser or the GPU workers (hosting plan, section 10).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass
class Settings:
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL"))
    public_url: str = field(default_factory=lambda: _env("PUBLIC_URL", "http://127.0.0.1:8780").rstrip("/"))

    # Supabase. The anon key is public (it goes to the browser); the service key is not.
    supabase_url: str = field(default_factory=lambda: _env("SUPABASE_URL").rstrip("/"))
    supabase_anon_key: str = field(default_factory=lambda: _env("SUPABASE_ANON_KEY"))
    supabase_service_key: str = field(default_factory=lambda: _env("SUPABASE_SERVICE_KEY"))
    # Only for projects still on the legacy shared-secret JWTs; new projects use the key set.
    supabase_jwt_secret: str = field(default_factory=lambda: _env("SUPABASE_JWT_SECRET"))

    # Storage: "supabase" in production; "local" for development and tests.
    storage: str = field(default_factory=lambda: _env("STORAGE", "supabase"))
    local_storage_dir: str = field(default_factory=lambda: _env("LOCAL_STORAGE_DIR", "./local-storage"))
    link_secret: str = field(default_factory=lambda: _env("LINK_SECRET"))  # signs local-storage links

    # RunPod: "runpod" in production; "fake" runs the worker in-process (tests and development).
    gpu: str = field(default_factory=lambda: _env("GPU", "runpod"))
    runpod_api_key: str = field(default_factory=lambda: _env("RUNPOD_API_KEY"))
    runpod_endpoint_id: str = field(default_factory=lambda: _env("RUNPOD_ENDPOINT_ID"))
    max_in_flight: int = field(default_factory=lambda: int(_env("MAX_IN_FLIGHT", "10")))
    background: bool = field(default_factory=lambda: _env("BACKGROUND_LOOPS", "1") == "1")

    # Lemon Squeezy.
    lemonsqueezy_api_key: str = field(default_factory=lambda: _env("LEMONSQUEEZY_API_KEY"))
    lemonsqueezy_store_id: str = field(default_factory=lambda: _env("LEMONSQUEEZY_STORE_ID"))
    lemonsqueezy_signing_secret: str = field(default_factory=lambda: _env("LEMONSQUEEZY_SIGNING_SECRET"))
    # Packs as "key:variant_id:credits:price_label", comma separated.
    packs: str = field(default_factory=lambda: _env("CREDIT_PACKS", "starter::50000:$5"))
    # 1 while testing: checkouts are made in test mode and test-mode orders add credits.
    # Leave unset in production, where test-mode orders are stored but add nothing.
    lemonsqueezy_test_mode: bool = field(default_factory=lambda: _env("LEMONSQUEEZY_TEST_MODE") == "1")

    # Development only: /dev/sign-in hands out tokens with no email check. Never with a real project.
    rate_limits: bool = field(default_factory=lambda: _env("RATE_LIMITS", "1") == "1")
    dev_login: bool = field(default_factory=lambda: _env("DEV_LOGIN") == "1")

    def check(self) -> None:
        if self.dev_login and (self.supabase_url or self.storage != "local" or self.gpu != "fake"):
            raise RuntimeError("DEV_LOGIN is only for local development (no SUPABASE_URL, local storage, fake GPU)")
        if not self.database_url:
            raise RuntimeError("DATABASE_URL is not set")
        if not self.supabase_url and not self.supabase_jwt_secret:
            raise RuntimeError("SUPABASE_URL (or SUPABASE_JWT_SECRET) is needed to check sign-ins")
        if self.storage == "local" and not self.link_secret:
            raise RuntimeError("LINK_SECRET is needed for local storage")
