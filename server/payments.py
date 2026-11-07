"""Credit packs, checkout and the payment webhook (hosting plan, section 8).

Everything that knows about Lemon Squeezy is in `LemonSqueezy`; the rest works on a plain
`Event`. Switching provider (Lemon Squeezy is moving sellers to Stripe Managed Payments)
means writing one more adapter with `checkout`, `verify` and `parse`.

Ledger keys (credits.py): `purchase:{order}` once per order, and `refund:{order}:{status}:{refunded}`
for each refund event; test-mode events get a `test:` prefix on every key. Refunds are worked
out from the cumulative refunded share of the order, minus what was already taken back, so
partial refunds, repeats and out-of-order deliveries all land on the right total. A refund that
arrives before its purchase is stored and applied when the purchase lands.

Events that can't be processed yet (unknown user or variant, not paid, a partial refund without
an amount) are stored with outcome 'retry', so resending them later works.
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
    quantity: int = 1
    refunded_known: bool = True

    @property
    def key_prefix(self) -> str:
        return "test:" if self.test_mode else ""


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
        return hmac.compare_digest(good.encode(), signature.strip().lower().encode("utf-8", "replace"))

    def parse(self, payload: dict) -> Event:
        return parse_event(payload)


def parse_event(payload: dict) -> Event:
    """A Lemon Squeezy order webhook as an Event."""
    meta = payload.get("meta") or {}
    data = payload.get("data") or {}
    a = data.get("attributes") or {}
    name = str(meta.get("event_name") or "")
    order_id = str(data.get("id")) if data.get("type") == "orders" and data.get("id") is not None else None
    uid = str((meta.get("custom_data") or {}).get("user_id") or "") or None
    item = a.get("first_order_item") or {}
    refunded = _cents(a.get("refunded_amount"))
    test = bool(meta.get("test_mode") or a.get("test_mode"))
    # No unique event id in Lemon Squeezy webhooks: a refund event is new when its status or
    # cumulative refunded amount is.
    key = ("test:" if test else "") + f"{name}:{order_id}" + (
        f":{a.get('status')}:{refunded}" if name == "order_refunded" else "")
    return Event(name=name, event_key=key, order_id=order_id, user_id=uid,
                 variant_id=str(item["variant_id"]) if item.get("variant_id") is not None else None,
                 status=a.get("status"), total=_cents(a.get("total")), refunded=refunded,
                 test_mode=test, email=a.get("user_email"),
                 quantity=max(1, _cents(item.get("quantity") or 1)),
                 refunded_known=a.get("refunded_amount") is not None)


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


RETRY = ("no such user", "unknown variant", "not paid", "refund without", "partial refund without")


def apply(db, packs: list[Pack], ev: Event, raw: dict, accept_test: bool, testers=frozenset()) -> str:
    """Store the event once and change the ledger if it calls for it. Returns what happened."""
    if ev.name not in ("order_created", "order_refunded") or not ev.order_id:
        return "ignored"
    pack = next((p for p in packs if p.available and p.variant_id == ev.variant_id), None)
    credits = pack.credits * ev.quantity if pack else None
    with db.tx() as c:
        # One order at a time, so a purchase and its refund handled by two processes at once can't
        # each miss the other (transaction-scoped, so it works through Supabase's pooler).
        c.execute("select pg_advisory_xact_lock(hashtext(%s))", (f"order:{ev.order_id}",))
        uid = _valid_user(c, ev.user_id)
        # A stored event is a duplicate unless it was left to be retried.
        pay = c.execute(
            "insert into payments (event_key, event_name, order_id, user_id, product, credits, status, raw, outcome) "
            "values (%s, %s, %s, %s, %s, %s, %s, %s, 'done') on conflict (event_key) do update set "
            "user_id = excluded.user_id, product = excluded.product, credits = excluded.credits, "
            "status = excluded.status, raw = excluded.raw, outcome = 'done' "
            "where payments.outcome = 'retry' returning id",
            (ev.event_key, ev.name, ev.order_id, uid, pack.key if pack else ev.variant_id,
             credits, ev.status, json.dumps(raw))).fetchone()
        if pay is None:
            return "duplicate"
        result = _apply(c, pack, credits, ev, uid, pay["id"], accept_test, testers)
        retry = result.startswith(RETRY)
        c.execute("update payments set outcome = %s, result = %s where id = %s",
                  ("retry" if retry else "done", result, pay["id"]))
        return result


def _apply(c, pack, credits, ev: Event, uid, pay_id, accept_test, testers=frozenset()) -> str:
    if ev.test_mode and not accept_test:
        return "test event ignored"
    if uid is None:
        return "no such user"
    if ev.test_mode and uid not in testers:
        # Lemon Squeezy's test card is public: a test order only counts for the owner's test accounts.
        return "test event from a non-tester ignored"
    kp = ev.key_prefix
    if ev.name == "order_created":
        if ev.status != "paid":
            return f"not paid ({ev.status})"
        if pack is None:
            return f"unknown variant {ev.variant_id}"
        c.execute("insert into profiles (user_id) values (%s) on conflict do nothing", (uid,))
        C.lock_profile(c, uid)
        each = f" × {ev.quantity}" if ev.quantity > 1 else ""
        added = C.add_entry(c, uid, credits, "purchase", f"{kp}purchase:{ev.order_id}",
                            payment_id=pay_id, note=f"{pack.key}{each}: {credits:,} credits")
        if not added:
            return "duplicate"
        # Refunds that arrived before this purchase (e.g. order_created resent after a refund).
        earlier = [parse_event(r["raw"]) for r in c.execute(
            "select raw from payments where order_id = %s and event_name = 'order_refunded' and id <> %s",
            (ev.order_id, pay_id)).fetchall()]
        earlier = [e for e in earlier if e.test_mode == ev.test_mode]
        took = [_take_back(c, e, pay_id) for e in sorted(earlier, key=lambda e: (e.status == "refunded", e.refunded))]
        return "credited" + "".join(f"; {t}" for t in took if t.startswith("refunded"))

    if ev.status == "partial_refund" and not ev.refunded_known:
        print(f"ALERT payment {ev.event_key}: partial refund without refunded_amount", flush=True)
        return "partial refund without an amount"
    return _take_back(c, ev, pay_id)


def _take_back(c, ev: Event, pay_id) -> str:
    """Take back the refunded share of what this order bought, less what was already taken."""
    kp = ev.key_prefix
    bought = c.execute("select user_id, amount from credit_ledger where idempotency_key = %s",
                       (f"{kp}purchase:{ev.order_id}",)).fetchone()
    if bought is None or bought["user_id"] is None:
        return "no purchase for this order"  # stored; applied if the purchase arrives later
    owner = str(bought["user_id"])
    C.lock_profile(c, owner)
    if ev.status == "refunded" or (ev.total and ev.refunded >= ev.total):
        target = bought["amount"]
    elif ev.total:
        target = round(bought["amount"] * ev.refunded / ev.total)
    else:
        return "refund without a total"
    taken = -(c.execute("select coalesce(sum(amount), 0) as s from credit_ledger where kind = 'refund' "
                        "and idempotency_key like %s", (f"{kp}refund:{ev.order_id}:%",)).fetchone()["s"])
    delta = target - taken
    if delta <= 0:
        return "nothing more to refund"
    C.add_entry(c, owner, -delta, "refund", f"{kp}refund:{ev.order_id}:{ev.status}:{ev.refunded}", payment_id=pay_id,
                note=f"refund of order {ev.order_id}")
    return f"refunded {delta}"
