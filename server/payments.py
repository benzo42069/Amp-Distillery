"""Credit packs, checkout and the payment webhook (hosting plan, section 8).

Everything that knows about Lemon Squeezy is in `LemonSqueezy`; the rest works on a plain
`Event`. Switching provider (Lemon Squeezy is moving sellers to Stripe Managed Payments)
means writing one more adapter with `checkout`, `verify` and `parse`.

Ledger keys (credits.py): `purchase:{order}` once per order, and `refund:{order}:{refunded}`
for each cumulative refunded amount. Refunds are worked out from the cumulative refunded share
of the order, minus what was already taken back, so partial refunds, repeats and out-of-order
deliveries all land on the right total.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from dataclasses import dataclass

import httpx

from . import credits as C

API = "https://api.lemonsqueezy.com/v1"


@dataclass
class Pack:
    key: str
    variant_id: str
    credits: int
    price: str

    @property
    def available(self) -> bool:
        return bool(self.variant_id)


def parse_packs(spec: str) -> list[Pack]:
    """CREDIT_PACKS: "key:variant_id:credits:price_label", comma separated."""
    out = []
    for item in filter(None, (x.strip() for x in (spec or "").split(","))):
        key, variant, credits, price = (item.split(":", 3) + ["", "", "", ""])[:4]
        if not key or not credits.isdigit() or int(credits) <= 0:
            raise ValueError(f"bad CREDIT_PACKS entry {item!r}")
        out.append(Pack(key, variant, int(credits), price))
    return out


@dataclass
class Event:
    name: str            # order_created | order_refunded | anything else (ignored)
    event_key: str       # unique per delivery that changes something
    order_id: str | None
    user_id: str | None  # from the checkout's custom data
    variant_id: str | None
    status: str | None   # paid | refunded | partial_refund | pending | failed | fraudulent
    total: int           # cents
    refunded: int        # cents, cumulative
    test_mode: bool
    email: str | None


class LemonSqueezy:
    def __init__(self, api_key: str, store_id: str, signing_secret: str, test_mode: bool,
                 client: httpx.Client | None = None):
        self.store_id, self.secret, self.test_mode = store_id, signing_secret.encode(), test_mode
        self.headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/vnd.api+json",
                        "Content-Type": "application/vnd.api+json"}
        self.http = client or httpx.Client(timeout=20)

    def checkout(self, user_id: str, email: str | None, variant_id: str, redirect_url: str) -> str:
        checkout_data = {"custom": {"user_id": user_id}}
        if email:
            checkout_data["email"] = email
        body = {"data": {
            "type": "checkouts",
            "attributes": {"checkout_data": checkout_data, "test_mode": self.test_mode,
                           "product_options": {"redirect_url": redirect_url}},
            "relationships": {"store": {"data": {"type": "stores", "id": str(self.store_id)}},
                              "variant": {"data": {"type": "variants", "id": str(variant_id)}}}}}
        r = self.http.post(f"{API}/checkouts", content=json.dumps(body), headers=self.headers)
        r.raise_for_status()
        return r.json()["data"]["attributes"]["url"]

    def verify(self, raw: bytes, signature: str | None) -> bool:
        if not self.secret or not signature:
            return False
        good = hmac.new(self.secret, raw, hashlib.sha256).hexdigest()
        return hmac.compare_digest(good, signature.strip().lower())

    def parse(self, payload: dict) -> Event:
        meta = payload.get("meta") or {}
        data = payload.get("data") or {}
        a = data.get("attributes") or {}
        name = str(meta.get("event_name") or "")
        order_id = str(data.get("id")) if data.get("type") == "orders" and data.get("id") is not None else None
        uid = str((meta.get("custom_data") or {}).get("user_id") or "") or None
        item = a.get("first_order_item") or {}
        refunded = _cents(a.get("refunded_amount"))
        # No unique event id in Lemon Squeezy webhooks: a refund event is new when its status or
        # cumulative refunded amount is.
        key = f"{name}:{order_id}" + (f":{a.get('status')}:{refunded}" if name == "order_refunded" else "")
        return Event(name=name, event_key=key, order_id=order_id, user_id=uid,
                     variant_id=str(item["variant_id"]) if item.get("variant_id") is not None else None,
                     status=a.get("status"), total=_cents(a.get("total")), refunded=refunded,
                     test_mode=bool(meta.get("test_mode") or a.get("test_mode")), email=a.get("user_email"))


def _cents(v) -> int:
    try:
        return max(0, int(v or 0))
    except (TypeError, ValueError):
        return 0


def from_settings(s):
    return LemonSqueezy(s.lemonsqueezy_api_key, s.lemonsqueezy_store_id, s.lemonsqueezy_signing_secret,
                        s.lemonsqueezy_test_mode)


# ---------- applying events to the ledger ----------

def _valid_user(c, uid: str | None) -> str | None:
    try:
        uid = str(uuid.UUID(uid or ""))
    except ValueError:
        return None
    return uid if c.execute("select 1 from auth.users where id = %s", (uid,)).fetchone() else None


def apply(db, packs: list[Pack], ev: Event, raw: dict, accept_test: bool) -> str:
    """Store the event once and change the ledger if it calls for it. Returns what happened."""
    if ev.name not in ("order_created", "order_refunded") or not ev.order_id:
        return "ignored"
    pack = next((p for p in packs if p.available and p.variant_id == ev.variant_id), None)
    with db.tx() as c:
        uid = _valid_user(c, ev.user_id)
        pay = c.execute(
            "insert into payments (event_key, event_name, order_id, user_id, product, credits, status, raw) "
            "values (%s, %s, %s, %s, %s, %s, %s, %s) on conflict (event_key) do nothing returning id",
            (ev.event_key, ev.name, ev.order_id, uid, pack.key if pack else ev.variant_id,
             pack.credits if pack else None, ev.status, json.dumps(raw))).fetchone()
        if pay is None:
            return "duplicate"
        if ev.test_mode and not accept_test:
            return "test event ignored"
        if uid is None:
            return "no such user"

        if ev.name == "order_created":
            if ev.status != "paid":
                return f"not paid ({ev.status})"
            if pack is None:
                return f"unknown variant {ev.variant_id}"
            c.execute("insert into profiles (user_id) values (%s) on conflict do nothing", (uid,))
            C.lock_profile(c, uid)
            added = C.add_entry(c, uid, pack.credits, "purchase", f"purchase:{ev.order_id}",
                                payment_id=pay["id"], note=f"{pack.key}: {pack.credits:,} credits")
            return "credited" if added else "duplicate"

        # order_refunded: take back the refunded share of what this order bought.
        bought = c.execute("select user_id, amount from credit_ledger where idempotency_key = %s",
                           (f"purchase:{ev.order_id}",)).fetchone()
        if bought is None or bought["user_id"] is None:
            return "no purchase for this order"
        owner = str(bought["user_id"])
        C.lock_profile(c, owner)
        if ev.status == "refunded" or (ev.total and ev.refunded >= ev.total):
            target = bought["amount"]
        elif ev.total:
            target = round(bought["amount"] * ev.refunded / ev.total)
        else:
            return "refund without a total"
        taken = -(c.execute("select coalesce(sum(amount), 0) as s from credit_ledger where kind = 'refund' "
                            "and idempotency_key like %s", (f"refund:{ev.order_id}:%",)).fetchone()["s"])
        delta = target - taken
        if delta <= 0:
            return "nothing more to refund"
        C.add_entry(c, owner, -delta, "refund", f"refund:{ev.order_id}:{ev.status}:{ev.refunded}", payment_id=pay["id"],
                    note=f"refund of order {ev.order_id}")
        return f"refunded {delta}"
