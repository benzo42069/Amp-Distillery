"""Small in-memory rate limits (hosting plan, section 10).

Token buckets per (rule, key), where the key is the user id or the client IP. In memory, so
they hold for one API process, which is how the service runs (the dispatcher is also
single-process). Sign-up and login emails are limited by Supabase Auth itself (server/README.md).
"""
from __future__ import annotations

import threading
import time

from fastapi import HTTPException, Request

# rule: (burst, refill per minute)
RULES = {
    "upload": (30, 30),      # per user
    "train": (10, 10),       # per user
    "checkout": (10, 5),     # per user
    "account": (5, 2),       # per user
    "api": (300, 600),       # per IP, every /api/ call
    "worker": (600, 1200),   # per run token, /worker/*
}


class Limiter:
    def __init__(self, rules=None, clock=time.monotonic):
        self.rules = dict(rules or RULES)
        self.clock = clock
        self.buckets: dict[tuple[str, str], tuple[float, float]] = {}
        self.lock = threading.Lock()

    def hit(self, rule: str, key: str) -> None:
        burst, per_min = self.rules[rule]
        now = self.clock()
        with self.lock:
            tokens, last = self.buckets.get((rule, key), (float(burst), now))
            tokens = min(burst, tokens + (now - last) * per_min / 60.0)
            if tokens < 1:
                wait = int((1 - tokens) * 60 / per_min) + 1
                raise HTTPException(429, f"Too many requests. Try again in {wait} s.", headers={"Retry-After": str(wait)})
            self.buckets[(rule, key)] = (tokens - 1, now)
            if len(self.buckets) > 100_000:  # forget idle keys
                cutoff = now - 3600
                self.buckets = {k: v for k, v in self.buckets.items() if v[1] > cutoff}


def client_ip(request: Request) -> str:
    """The caller's IP. Behind Cloudflare the real one is in CF-Connecting-IP."""
    return (request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "") or "?").strip()
