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
    # In test mode only these user ids (comma separated) see the packs, get test checkouts and
    # are credited for test orders; for anyone else buying stays off. Empty means nobody.
    test_buyers: frozenset = field(default_factory=lambda: frozenset(
        u.strip() for u in _env("TEST_BUYERS").split(",") if u.strip()))
    # Social sign-in buttons to show ("google,apple"); only list providers switched on in Supabase.
    auth_providers: frozenset = field(default_factory=lambda: frozenset(
        p.strip().lower() for p in _env("AUTH_PROVIDERS").split(",") if p.strip() in ("google", "apple")))
    # The Google OAuth web client id (public). Set, the Google button signs in with Google's own
    # script and hands the ID token to Supabase, so Google never shows Supabase's address.
    google_client_id: str = field(default_factory=lambda: _env("GOOGLE_CLIENT_ID"))
    # Cloudflare Turnstile site key (public). Set, the sign-in page gets a bot check token before
    # every Supabase sign-up, sign-in and reset; Supabase checks it once its own CAPTCHA protection
    # is switched on with the matching secret. Set this, deploy and test before switching that on.
    turnstile_site_key: str = field(default_factory=lambda: _env("TURNSTILE_SITE_KEY"))
    # The training lengths customers may pick (steps). The page offers Normal and Long; the API
    # refuses anything else, so a request sent around the page can't start a 2,000-step test run.
    # Empty: any length from MIN_STEPS to MAX_STEPS (tests, local servers).
    step_choices: tuple = field(default_factory=lambda: tuple(
        int(v) for v in _env("STEP_CHOICES", "12000,30000").split(",") if v.strip()))
    # The RunPod endpoint's execution timeout in seconds; runs that couldn't finish inside it are
    # refused. 0 = not checked. Keep it equal to the endpoint's setting.
    runpod_timeout_s: int = field(default_factory=lambda: int(_env("RUNPOD_TIMEOUT_S", "0")))
    # /healthz shows its counts only to a caller sending this in X-Health-Key (empty: never).
    health_key: str = field(default_factory=lambda: _env("HEALTH_KEY"))
    # GPU spend brake: no new run is dispatched once runs started in the last 24 hours add up to
    # this many steps (about 28 steps/s, so 1,000,000 is ~10 GPU hours). 0 turns it off.
    max_daily_steps: int = field(default_factory=lambda: int(_env("MAX_DAILY_STEPS", "1000000")))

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
