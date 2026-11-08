"""Small in-memory rate limits (hosting plan, section 10).

Token buckets per (rule, key), where the key is the user id or the client IP (IPv6 addresses by
their /64, since one connection usually gets a whole /64). The table is capped: past MAX_KEYS the
least recently used bucket is dropped, so memory is bounded and every request is O(1). In memory,
so the limits hold per API process. Sign-up and login emails are limited by Supabase Auth itself.

The client IP comes from CF-Connecting-IP, which is only trustworthy when the API accepts traffic
from Cloudflare alone (server/LAUNCH.md says how).
"""
from __future__ import annotations

import ipaddress
import threading
import time
from collections import OrderedDict

from fastapi import HTTPException, Request

# rule: (burst, refill per minute)
RULES = {
    "upload": (30, 60),      # per user: a 30-file drop goes through, then one a second (UPLOAD_SLOTS caps memory)
    "train": (10, 10),       # per user
    "checkout": (10, 5),     # per user
    "account": (5, 2),       # per user
    "api": (600, 1500),      # per IP, every /api/ and /webhooks/ call (a dashboard + live monitor is ~100/min)
    "worker": (1200, 3000),  # per IP, /worker/* (a worker posts once a second; workers may share RunPod egress IPs)
}
MAX_KEYS = 50_000


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host in ("testclient", "localhost")  # Starlette's test client


class Limiter:
    def __init__(self, rules=None, clock=time.monotonic, max_keys: int = MAX_KEYS):
        self.rules = dict(rules or RULES)
        self.clock, self.max_keys = clock, max_keys
        self.buckets: OrderedDict[tuple[str, str], tuple[float, float]] = OrderedDict()
        self.lock = threading.Lock()

    def hit(self, rule: str, key: str) -> None:
        burst, per_min = self.rules[rule]
        now = self.clock()
        k = (rule, key)
        with self.lock:
            tokens, last = self.buckets.pop(k, (float(burst), now))
            tokens = min(burst, tokens + (now - last) * per_min / 60.0)
            if tokens < 1:
                self.buckets[k] = (tokens, now)
                wait = int((1 - tokens) * 60 / per_min) + 1
                raise HTTPException(429, f"Too many requests. Try again in {wait} s.", headers={"Retry-After": str(wait)})
            self.buckets[k] = (tokens - 1, now)
            while len(self.buckets) > self.max_keys:
                self.buckets.popitem(last=False)


def client_ip(request: Request) -> str:
    """The caller's IP; IPv6 as its /64. CF-Connecting-IP is only believed when the connection
    comes from this machine (cloudflared), so a direct caller can't pick its own IP."""
    peer = request.client.host if request.client else ""
    cf = request.headers.get("cf-connecting-ip") if _is_loopback(peer) else None
    raw = (cf or peer or "?").strip()
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        return raw[:64]
    if ip.version == 6:
        if ip.ipv4_mapped:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network(f"{ip}/64", strict=False))
    return str(ip)


def browser_id(request: Request) -> str | None:
    """The random id the site keeps in this browser (X-Browser-Id), used only for the
    one-free-grant-per-browser brake. Anyone can change it; it stops casual repeat sign-ups."""
    return request.headers.get("x-browser-id") or None
