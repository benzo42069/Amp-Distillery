"""M4: packs, checkout, the Lemon Squeezy webhook, purchases and refunds in the ledger."""
import hashlib
import hmac
import json

import httpx
import psycopg
import pytest

from server import payments as P

SECRET = "whsec-test"


@pytest.fixture
def shop(services):
    """Lemon Squeezy configured, with its API faked by httpx.MockTransport."""
    calls = []

    def handler(req: httpx.Request):
        calls.append(req)
        return httpx.Response(201, json={"data": {"attributes": {"url": "https://shop.lemonsqueezy.com/checkout/custom/abc"}}})

    st = services.settings
    st.lemonsqueezy_api_key, st.lemonsqueezy_store_id, st.lemonsqueezy_signing_secret = "key", "123", SECRET
    st.packs = "starter:555:50000:$5,big:777:120000:$10,soon::999:$1"
    services.payments = P.LemonSqueezy("key", "123", SECRET, test_mode=False,
                                       client=httpx.Client(transport=httpx.MockTransport(handler)))
    return calls


@pytest.fixture
def pay_client(shop, services):
    from fastapi.testclient import TestClient
    from server.app import create_app
    with TestClient(create_app(services)) as c:
        yield c


def order(uid, order_id="1001", event="order_created", status="paid", variant=555, total=500, refunded=0, test=False,
          quantity=1):
    return {"meta": {"event_name": event, "custom_data": {"user_id": uid}, "test_mode": test},
            "data": {"type": "orders", "id": order_id, "attributes": {
                "status": status, "total": total, "refunded_amount": refunded, "user_email": "x@example.com",
                "test_mode": test, "first_order_item": {"variant_id": variant, "product_id": 1, "quantity": quantity}}}}


def send(client, payload, secret=SECRET, raw=None):
    body = raw if raw is not None else json.dumps(payload).encode()
    sig = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return client.post("/webhooks/lemonsqueezy", content=body,
                       headers={"X-Signature": sig, "Content-Type": "application/json",
                                "X-Event-Name": (payload or {}).get("meta", {}).get("event_name", "")})


def balance(client, h):
    return client.get("/api/me", headers=h).json()["balance"]


@pytest.fixture
def buyer(pay_client, make_user):
    uid, h = make_user("buyer@example.com")
    assert balance(pay_client, h) == 34000
    return uid, h


def test_packs_and_checkout(pay_client, shop, buyer):
    uid, h = buyer
    packs = pay_client.get("/api/packs").json()
    assert packs["on_sale"] and [p["key"] for p in packs["packs"] if p["available"]] == ["starter", "big"]
    r = pay_client.post("/api/checkout", headers=h, json={"pack": "starter"})
    assert r.json() == {"url": "https://shop.lemonsqueezy.com/checkout/custom/abc"}
    req = shop[-1]
    body = json.loads(req.content)["data"]
    assert str(req.url) == "https://api.lemonsqueezy.com/v1/checkouts" and req.headers["authorization"] == "Bearer key"
    assert body["attributes"]["checkout_data"] == {"custom": {"user_id": uid}, "email": "buyer@example.com"}
    assert body["relationships"]["variant"]["data"]["id"] == "555" and body["relationships"]["store"]["data"]["id"] == "123"
    assert body["attributes"]["product_options"]["redirect_url"].endswith("/credits.html?thanks=1")
    for pack in ("soon", "nope", None):
        assert pay_client.post("/api/checkout", headers=h, json={"pack": pack}).status_code == 400
    assert pay_client.post("/api/checkout", json={"pack": "starter"}).status_code == 401


def test_purchase_adds_credits_exactly_once(pay_client, buyer, dburi):
    uid, h = buyer
    r = send(pay_client, order(uid))
    assert r.json()["result"] == "credited" and balance(pay_client, h) == 84000
    for _ in range(3):  # Lemon Squeezy retries; a replay changes nothing
        assert send(pay_client, order(uid)).json()["result"] == "duplicate"
    assert balance(pay_client, h) == 84000
    ledger = pay_client.get("/api/ledger", headers=h).json()["entries"]
    assert [(e["kind"], e["amount"]) for e in ledger] == [("purchase", 50000), ("free_grant", 34000)]


def test_bad_signatures_are_refused(pay_client, buyer):
    uid, h = buyer
    payload = order(uid)
    raw = json.dumps(payload).encode()
    assert send(pay_client, payload, secret="wrong").status_code == 401
    assert pay_client.post("/webhooks/lemonsqueezy", content=raw).status_code == 401
    tampered = raw.replace(b"555", b"777")  # signed for the small pack, claims the big one
    sig = hmac.new(SECRET.encode(), raw, hashlib.sha256).hexdigest()
    r = pay_client.post("/webhooks/lemonsqueezy", content=tampered, headers={"X-Signature": sig})
    assert r.status_code == 401 and balance(pay_client, h) == 34000


@pytest.mark.parametrize("payload_change,result", [
    (dict(status="pending"), "not paid (pending)"),
    (dict(status="failed"), "not paid (failed)"),
    (dict(variant=999999), "unknown variant 999999"),
    (dict(test=True), "test event ignored"),
    (dict(uid="00000000-0000-4000-8000-000000000000"), "no such user"),
    (dict(uid="not-a-uuid"), "no such user"),
    (dict(event="subscription_created"), "ignored"),
])
def test_events_that_add_nothing(pay_client, buyer, payload_change, result):
    uid, h = buyer
    args = dict(payload_change)
    who = args.pop("uid", uid)
    assert send(pay_client, order(who, **args)).json()["result"] == result
    assert balance(pay_client, h) == 34000


def test_test_mode_orders_count_only_when_testing(pay_client, services, buyer):
    uid, h = buyer
    services.settings.lemonsqueezy_test_mode = True
    services.settings.test_buyers = frozenset({uid})
    from server.app import create_app
    from fastapi.testclient import TestClient
    with TestClient(create_app(services)) as c:
        assert send(c, order(uid, test=True)).json()["result"] == "credited"
    assert balance(pay_client, h) == 84000


def test_test_mode_sells_only_to_test_buyers(pay_client, services, buyer, make_user):
    """S1: with the public test card, a test-mode store must not credit or sell to anyone else."""
    uid, h = buyer
    other, h2 = make_user("stranger@example.com")
    services.settings.lemonsqueezy_test_mode = True
    services.settings.test_buyers = frozenset({uid})
    from server.app import create_app
    from fastapi.testclient import TestClient
    with TestClient(create_app(services)) as c:
        assert c.get("/api/packs").json()["on_sale"] is False
        assert c.get("/api/packs", headers=h2).json()["on_sale"] is False
        assert c.get("/api/packs", headers=h).json()["on_sale"] is True
        assert c.post("/api/checkout", headers=h2, json={"pack": "starter"}).status_code == 503
        assert c.post("/api/checkout", headers=h, json={"pack": "starter"}).status_code == 200
        assert send(c, order(other, test=True)).json()["result"] == "test event from a non-tester ignored"
    assert balance(pay_client, h2) == 34000


def test_full_refund_takes_the_credits_back(pay_client, buyer):
    uid, h = buyer
    send(pay_client, order(uid))
    r = send(pay_client, order(uid, event="order_refunded", status="refunded", refunded=500))
    assert r.json()["result"] == "refunded 50000" and balance(pay_client, h) == 34000
    assert send(pay_client, order(uid, event="order_refunded", status="refunded", refunded=500)).json()["result"] == "duplicate"
    assert balance(pay_client, h) == 34000


def test_partial_refunds_add_up(pay_client, buyer):
    uid, h = buyer
    send(pay_client, order(uid, variant=777, total=1000))  # 120,000 credits for $10
    send(pay_client, order(uid, event="order_refunded", status="partial_refund", variant=777, total=1000, refunded=250))
    assert balance(pay_client, h) == 34000 + 120000 - 30000
    # A second partial refund: the cumulative amount is now $6, so 72,000 in all.
    send(pay_client, order(uid, event="order_refunded", status="partial_refund", variant=777, total=1000, refunded=600))
    assert balance(pay_client, h) == 34000 + 120000 - 72000
    # An older delivery arriving late takes nothing more.
    r = send(pay_client, order(uid, event="order_refunded", status="partial_refund", variant=777, total=1000, refunded=400))
    assert r.json()["result"] == "nothing more to refund"
    # Then the rest: back to where they started.
    send(pay_client, order(uid, event="order_refunded", status="refunded", variant=777, total=1000, refunded=1000))
    assert balance(pay_client, h) == 34000
    kinds = [e["kind"] for e in pay_client.get("/api/ledger", headers=h).json()["entries"]]
    assert kinds.count("refund") == 3


def test_full_refund_without_an_amount_still_works(pay_client, buyer):
    """refunded_amount isn't in Lemon Squeezy's webhook sample; status alone must be enough."""
    uid, h = buyer
    send(pay_client, order(uid))
    payload = order(uid, event="order_refunded", status="refunded")
    del payload["data"]["attributes"]["refunded_amount"]
    assert send(pay_client, payload).json()["result"] == "refunded 50000"
    assert balance(pay_client, h) == 34000


def test_refund_after_spending_goes_negative_and_blocks_runs(pay_client, buyer, dburi):
    uid, h = buyer
    send(pay_client, order(uid))
    with psycopg.connect(dburi, autocommit=True) as c:  # they spent 80,000 on runs
        c.execute("insert into credit_ledger (user_id, amount, kind, idempotency_key) values (%s, -80000, 'admin', 'spent')", (uid,))
    send(pay_client, order(uid, event="order_refunded", status="refunded", refunded=500))
    assert balance(pay_client, h) == 34000 + 50000 - 80000 - 50000
    a = pay_client.post("/api/uploads", headers=h, data={"kind": "teacher"}, files={"file": ("a.nam", json.dumps(
        dict(architecture="WaveNet", config={}, weights=[1], sample_rate=48000)).encode())}).json()["id"]
    r = pay_client.post("/api/train", headers=h, json=dict(name="x", steps=100, teachers=[dict(path=a, label="a")]))
    assert r.status_code == 400 and "you have 0" in r.json()["detail"]


def test_refund_for_unknown_order_and_other_users(pay_client, buyer, make_user):
    uid, h = buyer
    assert send(pay_client, order(uid, order_id="9999", event="order_refunded", status="refunded",
                                  refunded=500)).json()["result"] == "no purchase for this order"
    send(pay_client, order(uid))
    other, h2 = make_user("other@example.com")
    pay_client.get("/api/me", headers=h2)
    # A refund comes off whoever bought the order, whatever its custom data says.
    send(pay_client, order(other, event="order_refunded", status="refunded", refunded=500))
    assert balance(pay_client, h) == 34000 and balance(pay_client, h2) == 34000
    assert pay_client.get("/api/ledger", headers=h2).json()["entries"][0]["kind"] == "free_grant"


def test_checkout_without_payments_configured(client, make_user):
    _, h = make_user("early@example.com")
    assert client.get("/api/packs").json()["on_sale"] is False
    assert client.post("/api/checkout", headers=h, json={"pack": "starter"}).status_code == 400  # no variant id yet
    assert client.post("/webhooks/lemonsqueezy", content=b"{}").status_code == 503


def test_parse_packs():
    assert P.parse_packs("a:1:10:$1, b::20:") == [P.Pack("a", "1", 10, "$1"), P.Pack("b", "", 20, "")]
    for bad in ("a:1:x:$1", ":1:10:$1", "a:1:-5:$1"):
        with pytest.raises(ValueError):
            P.parse_packs(bad)


def test_credits_page_loads(client):
    assert client.get("/credits.html").status_code == 200


# ---------- review fixes ----------

def test_refund_before_purchase_is_applied_when_the_purchase_lands(pay_client, buyer):
    uid, h = buyer
    assert send(pay_client, order(uid, "2001", event="order_refunded", status="refunded",
                                  refunded=500)).json()["result"] == "no purchase for this order"
    r = send(pay_client, order(uid, "2001"))
    assert r.json()["result"] == "credited; refunded 50000" and balance(pay_client, h) == 34000
    assert send(pay_client, order(uid, "2001", event="order_refunded", status="refunded",
                                  refunded=500)).json()["result"] == "duplicate"
    assert balance(pay_client, h) == 34000


def test_partial_refund_before_purchase(pay_client, buyer):
    uid, h = buyer
    send(pay_client, order(uid, "2002", event="order_refunded", status="partial_refund", variant=777, total=1000, refunded=250))
    send(pay_client, order(uid, "2002", variant=777, total=1000))
    assert balance(pay_client, h) == 34000 + 120000 - 30000


@pytest.mark.parametrize("first", [dict(variant=999999), dict(status="pending"), dict(uid="00000000-0000-4000-8000-000000000000")])
def test_unprocessable_events_can_be_resent(pay_client, services, buyer, first):
    uid, h = buyer
    args = dict(first)
    who = args.pop("uid", uid)
    assert send(pay_client, order(who, "3001", **args)).json()["result"] != "credited"
    assert send(pay_client, order(uid, "3001")).json()["result"] == "credited"  # e.g. resent after a fix
    assert balance(pay_client, h) == 84000
    assert send(pay_client, order(uid, "3001")).json()["result"] == "duplicate"


def test_partial_refund_without_an_amount_is_left_for_retry(pay_client, buyer):
    uid, h = buyer
    send(pay_client, order(uid, variant=777, total=1000))
    payload = order(uid, event="order_refunded", status="partial_refund", variant=777, total=1000)
    del payload["data"]["attributes"]["refunded_amount"]
    assert send(pay_client, payload).json()["result"] == "partial refund without an amount"
    assert send(pay_client, payload).json()["result"] == "partial refund without an amount"  # not consumed
    assert balance(pay_client, h) == 34000 + 120000


def test_quantity_multiplies_the_pack(pay_client, buyer):
    uid, h = buyer
    assert send(pay_client, order(uid, "4001", quantity=3, total=1500)).json()["result"] == "credited"
    assert balance(pay_client, h) == 34000 + 150000


def test_test_and_live_orders_with_the_same_id_do_not_collide(pay_client, services, buyer):
    uid, h = buyer
    assert send(pay_client, order(uid, "5001", test=True)).json()["result"] == "test event ignored"
    assert send(pay_client, order(uid, "5001")).json()["result"] == "credited"
    assert balance(pay_client, h) == 84000


def test_odd_signature_header_is_a_401(pay_client):
    r = pay_client.post("/webhooks/lemonsqueezy", content=b"{}", headers={"X-Signature": "été".encode()})
    assert r.status_code == 401


def test_webhook_works_with_only_the_signing_secret(services, buyer, make_user):
    from fastapi.testclient import TestClient
    from server.app import create_app
    uid, h = buyer
    st = services.settings
    st.lemonsqueezy_api_key = st.lemonsqueezy_store_id = ""
    services.payments = None
    with TestClient(create_app(services)) as c:
        assert c.get("/api/packs").json()["on_sale"] is False
        assert send(c, order(uid, "6001")).json()["result"] == "credited"
        assert balance(c, h) == 84000
