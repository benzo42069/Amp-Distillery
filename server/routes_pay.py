"""M4 routes: credit packs, checkout, the payment webhook and the user's credit history.

  GET  /api/packs                 the packs on sale
  POST /api/checkout {pack}       a Lemon Squeezy checkout URL for the signed-in user
  GET  /api/ledger                the user's last 100 credit changes
  POST /webhooks/lemonsqueezy     order_created / order_refunded, signed with X-Signature
"""
from __future__ import annotations

import json

from fastapi import Depends, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from . import credits as C
from . import payments as P
from .auth import User

MAX_WEBHOOK_BODY = 1024 * 1024


def register(app, s, current_user) -> None:
    packs = P.parse_packs(s.settings.packs)
    st = s.settings

    def provider():
        """The adapter; the webhook only needs the signing secret, checkout needs the API key too."""
        if s.payments is None:
            if not st.lemonsqueezy_signing_secret:
                return None
            s.payments = P.from_settings(st)
        return s.payments

    def can_sell() -> bool:
        return provider() is not None and bool(st.lemonsqueezy_api_key and st.lemonsqueezy_store_id)

    @app.get("/api/packs")
    def list_packs():
        return dict(packs=[dict(key=p.key, credits=p.credits, price=p.price, available=p.available) for p in packs],
                    on_sale=can_sell() and any(p.available for p in packs))

    @app.post("/api/checkout")
    def checkout(body: dict, user: User = Depends(current_user)):
        s.limit("checkout", user.id)
        pack = next((p for p in packs if p.key == body.get("pack")), None)
        if pack is None or not pack.available:
            raise ValueError("That pack isn't on sale.")
        if not can_sell():
            raise HTTPException(503, "Buying credits isn't switched on yet.")
        lp = provider()
        C.ensure_profile(s.db, user.id, user.email)
        try:
            url = lp.checkout(user.id, user.email, pack.variant_id, f"{st.public_url}/credits.html?thanks=1")
        except Exception as e:
            print(f"checkout failed: {e!r}", flush=True)
            raise HTTPException(502, "The payment page couldn't be opened. Try again in a minute.") from None
        return dict(url=url)

    @app.get("/api/ledger")
    def ledger(user: User = Depends(current_user)):
        rows = s.db.all(
            "select l.created_at, l.kind, l.amount, l.note, r.name as run from credit_ledger l "
            "left join runs r on r.id = l.run_id where l.user_id = %s order by l.id desc limit 100", (user.id,))
        return dict(entries=[dict(at=r["created_at"].isoformat(), kind=r["kind"], amount=r["amount"],
                                  note=r["note"], run=r["run"]) for r in rows])

    @app.post("/webhooks/lemonsqueezy")
    async def webhook(request: Request):
        lp = provider()
        if lp is None:
            raise HTTPException(503, "payments not configured")
        raw = await request.body()
        if len(raw) > MAX_WEBHOOK_BODY:
            raise HTTPException(413, "too large")
        if not lp.verify(raw, request.headers.get("x-signature")):
            raise HTTPException(401, "bad signature")
        try:
            payload = json.loads(raw)
            ev = lp.parse(payload)
        except (ValueError, AttributeError, TypeError):
            raise HTTPException(400, "bad payload") from None
        # Blocking database work runs in the thread pool, not on the event loop.
        result = await run_in_threadpool(P.apply, s.db, packs, ev, payload, st.lemonsqueezy_test_mode)
        alert = "ALERT " if result.startswith(P.RETRY) else ""
        print(f"{alert}webhook {ev.event_key}: {result}", flush=True)
        return dict(ok=True, result=result)
