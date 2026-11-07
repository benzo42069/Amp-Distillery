"""M5: account deletion, retention sweeps, /healthz, rate limits, headers, legal pages, Apple secret."""
import json
import time

import httpx
import jwt
import psycopg
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from server import ops as O
from server import runs as R
from server.ratelimit import Limiter

from .test_m3_runs import bal, blend, dispatch, nam_bytes, run_row, sql, started, two_models, upload, worker


@pytest.fixture
def user(client, make_user):
    uid, h = make_user("leaver@example.com")
    client.get("/api/me", headers=h)
    return uid, h


def finished_run(client, services, user, name="kept"):
    run_id, token, _ = started(client, services, user, name=name)
    ups = worker(client, "uploads", run_id, token, files=[dict(name=f"{name}.nam", size=1)]).json()["uploads"]
    client.put(ups[f"{name}.nam"], content=nam_bytes("out"))
    worker(client, "done", run_id, token, ok=True, steps_done=2000, files=[f"{name}.nam"])
    return run_id


def stored_files(services):
    root = services.storage.root
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


# ---------- account ----------

def test_account_summary(client, user):
    uid, h = user
    a = client.get("/api/account", headers=h).json()
    assert "email" not in a and a["balance"] == 34000 and a["uploads"] == 0 and a["active_runs"] == 0
    assert client.get("/api/account").status_code == 401


def test_delete_account_removes_everything_but_the_books(client, services, user, dburi, make_user):
    uid, h = user
    run_id = finished_run(client, services, user)
    a, b = two_models(client, h)  # already uploaded by finished_run: same files, deduplicated
    queued = client.post("/api/train", headers=h, json=blend("waiting", [a, b])).json()["id"]
    other, h2 = make_user("stays@example.com")
    upload(client, h2, "Theirs.nam", nam_bytes("theirs", 7))
    assert any(p.startswith("outputs/") for p in stored_files(services))

    assert client.request("DELETE", "/api/account", headers=h, json={"confirm": "leaver@example.com"}).status_code == 400
    r = client.request("DELETE", "/api/account", headers=h, json={"confirm": " delete "})
    assert r.status_code == 200, r.text

    assert sql(dburi, "select count(*) from auth.users where id = %s", (uid,))[0][0] == 0
    for table in ("profiles", "uploads", "runs"):
        assert sql(dburi, f"select count(*) from {table} where user_id = %s", (uid,))[0][0] == 0
    # The ledger keeps every row, detached from the account, and it still adds up.
    rows = sql(dburi, "select user_id, kind, amount from credit_ledger where idempotency_key like %s or "
                      "idempotency_key like %s", (f"run:{queued}:%", f"run:{run_id}:%"))
    assert rows and all(u is None for u, _, _ in rows)
    assert [k for _, k, _ in rows if k == "release"]  # the queued run's hold came back first
    files = stored_files(services)
    assert not any(uid in p for p in files) and any(other in p for p in files)
    assert client.get("/api/me", headers=h).status_code == 401  # the token's user is gone
    assert client.get("/api/library", headers=h2).status_code == 200


def test_delete_refused_while_training(client, services, user, dburi):
    uid, h = user
    run_id, token, _ = started(client, services, user)
    r = client.request("DELETE", "/api/account", headers=h, json={"confirm": "DELETE"})
    assert r.status_code == 409 and "training" in r.json()["detail"]
    assert run_row(dburi, run_id)["status"] == "training"
    assert sql(dburi, "select count(*) from auth.users where id = %s", (uid,))[0][0] == 1


def test_delete_account_with_no_profile(client, make_user, dburi):
    uid, h = make_user("never@example.com")  # signed in but never opened the dashboard
    assert client.request("DELETE", "/api/account", headers=h, json={"confirm": "DELETE"}).status_code == 200
    assert sql(dburi, "select count(*) from auth.users where id = %s", (uid,))[0][0] == 0


def test_auth_admin_failure_is_reported(client, services, user, dburi):
    uid, h = user

    class Down:
        def delete_user(self, user_id):
            raise RuntimeError("503")
    services.auth_admin = Down()
    r = client.request("DELETE", "/api/account", headers=h, json={"confirm": "DELETE"})
    assert r.status_code == 502


def test_supabase_auth_admin_request():
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(200, json={})
    O.SupabaseAuthAdmin("https://p.supabase.co/", "service", httpx.Client(transport=httpx.MockTransport(handler))) \
        .delete_user("00000000-0000-4000-8000-000000000001")
    assert str(seen[0].url) == "https://p.supabase.co/auth/v1/admin/users/00000000-0000-4000-8000-000000000001"
    assert seen[0].method == "DELETE" and seen[0].headers["authorization"] == "Bearer service"


# ---------- retention ----------

def test_outputs_expire_after_30_days(client, services, user, dburi):
    uid, h = user
    run_id = finished_run(client, services, user)
    assert O.sweep_outputs(services.db, services.storage) == 0
    sql(dburi, "update runs set finished_at = now() - interval '31 days' where id = %s", (run_id,))
    assert O.sweep_outputs(services.db, services.storage) == 1
    assert not any(p.startswith("outputs/") for p in stored_files(services))
    d = client.get("/api/runs/kept", headers=h).json()
    assert d["files"] == [] and d["urls"] == {} and "deleted 30 days" in d["log"]
    assert O.sweep_outputs(services.db, services.storage) == 0
    assert bal(dburi, uid) == 34000 - 4000  # nothing in the ledger changes


def test_unfinished_uploads_are_swept(client, services, user, dburi):
    uid, h = user
    a = upload(client, h, "Half.nam", nam_bytes("half", 3)).json()["id"]
    size = sql(dburi, "select size from uploads where id = %s", (a,))[0][0]
    sql(dburi, "update uploads set validated = false, created_at = now() - interval '2 days' where id = %s", (a,))
    assert O.sweep_orphans(services.db, services.storage) == 1
    assert sql(dburi, "select count(*) from uploads where id = %s", (a,))[0][0] == 0
    assert sql(dburi, "select storage_bytes from profiles where user_id = %s", (uid,))[0][0] == 0
    assert not any(p.startswith("uploads/") for p in stored_files(services)) and size > 0


# ---------- health ----------

def test_healthz(client, services):
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json()["database"] == "ok" and r.json()["dispatcher"] == "off"


def test_healthz_reports_a_stalled_dispatcher(client, services):
    services.settings.background = True

    class Loops:
        last_beat = time.monotonic() - 600
    services.loops = Loops()
    r = client.get("/healthz")
    assert r.status_code == 503 and r.json()["dispatcher"] == "stalled"
    services.loops.last_beat = time.monotonic()
    assert client.get("/healthz").status_code == 200


def test_healthz_counts_quiet_runs(client, services, user, dburi):
    run_id, token, _ = started(client, services, user)
    sql(dburi, "update runs set last_progress_at = now() - interval '6 minutes' where id = %s", (run_id,))
    services.settings.health_key = "k" * 32  # the counts are for the uptime monitor only
    assert client.get("/healthz", headers={"x-health-key": "k" * 32}).json()["quiet_runs"] == 1


# ---------- rate limits and headers ----------

def test_limiter_bucket():
    t = [0.0]
    lim = Limiter({"x": (2, 60)}, clock=lambda: t[0])
    lim.hit("x", "a"); lim.hit("x", "a")
    with pytest.raises(Exception) as e:
        lim.hit("x", "a")
    assert e.value.status_code == 429 and e.value.headers["Retry-After"] == "2"
    lim.hit("x", "b")  # other keys have their own bucket
    t[0] = 1.0
    lim.hit("x", "a")  # one token back after a second


def test_train_is_rate_limited_per_user(client, services, user):
    uid, h = user
    services.limiter.rules["train"] = (1, 1)
    a, b = two_models(client, h)
    assert client.post("/api/train", headers=h, json=blend("one", [a, b])).status_code == 200
    r = client.post("/api/train", headers=h, json=blend("two", [a, b]))
    assert r.status_code == 429 and "Retry-After" in r.headers


def test_api_is_rate_limited_per_ip(client, services):
    services.limiter.rules["api"] = (3, 1)
    codes = [client.get("/api/packs", headers={"CF-Connecting-IP": "203.0.113.9"}).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    assert client.get("/api/packs", headers={"CF-Connecting-IP": "203.0.113.10"}).status_code == 200


def test_security_headers(client):
    r = client.get("/")
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "DENY"
    assert client.get("/api/packs").headers["cache-control"] == "no-store"


# ---------- pages ----------

@pytest.mark.parametrize("page", ["terms.html", "privacy.html", "refunds.html", "account.html", "credits.html"])
def test_pages_exist(client, page):
    r = client.get(f"/{page}")
    assert r.status_code == 200 and "Abyssal Audio LLC" in r.text


def test_no_dead_internal_links(client):
    import re
    from pathlib import Path
    web = Path(__file__).resolve().parents[1] / "web"
    for f in web.glob("*.html"):
        for href in re.findall(r'href="(/[^"#?]*)', f.read_text()):
            if href in ("/", "/app", "/monitor"):
                continue
            assert client.get(href).status_code == 200, (f.name, href)


# ---------- Apple client secret ----------

def test_apple_secret():
    from server.apple_secret import make_secret
    key = ec.generate_private_key(ec.SECP256R1())
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption()).decode()
    token, exp = make_secret("TEAM123456", "KEY1234567", "com.ampdistillery.web", pem)
    assert jwt.get_unverified_header(token) == {"alg": "ES256", "kid": "KEY1234567", "typ": "JWT"}
    claims = jwt.decode(token, key.public_key(), algorithms=["ES256"], audience="https://appleid.apple.com",
                        )
    assert claims["iss"] == "TEAM123456" and claims["sub"] == "com.ampdistillery.web"
    assert exp - claims["iat"] == 180 * 86400 < 15_777_000
    with pytest.raises(ValueError):
        make_secret("T", "K", "C", pem, days=200)


# ---------- review fixes ----------

def test_failed_run_files_are_deleted_with_the_account(client, services, user):
    uid, h = user
    run_id, token, _ = started(client, services, user)
    ups = worker(client, "uploads", run_id, token, files=[dict(name="preview-a.wav", size=1)]).json()["uploads"]
    client.put(ups["preview-a.wav"], content=b"RIFF")
    worker(client, "done", run_id, token, ok=True, steps_done=2000, files=[])  # no .nam: the run fails
    assert any(p.startswith(f"outputs/{uid}/") for p in stored_files(services))
    assert client.request("DELETE", "/api/account", headers=h, json={"confirm": "DELETE"}).status_code == 200
    assert not any(uid in p for p in stored_files(services))


def test_failed_run_leftovers_are_swept_after_a_day(client, services, user, dburi):
    uid, h = user
    run_id, token, _ = started(client, services, user)
    ups = worker(client, "uploads", run_id, token, files=[dict(name="preview-a.wav", size=1)]).json()["uploads"]
    client.put(ups["preview-a.wav"], content=b"RIFF")
    worker(client, "done", run_id, token, ok=False, error="boom")
    assert O.sweep_outputs(services.db, services.storage) == 0
    sql(dburi, "update runs set finished_at = now() - interval '25 hours' where id = %s", (run_id,))
    assert O.sweep_outputs(services.db, services.storage) == 1
    assert not any(p.startswith("outputs/") for p in stored_files(services))


def test_delete_refused_while_a_run_is_starting(client, services, user, dburi):
    uid, h = user
    a, b = two_models(client, h)
    client.post("/api/train", headers=h, json=blend("go", [a, b]))
    dispatch(services)  # now 'starting', waiting for a GPU
    r = client.request("DELETE", "/api/account", headers=h, json={"confirm": "DELETE"})
    assert r.status_code == 409


def test_limiter_is_bounded_and_keys_ipv6_by_64():
    from starlette.requests import Request
    from server.ratelimit import client_ip
    lim = Limiter({"x": (1, 1)}, max_keys=100)
    for i in range(1000):
        lim.hit("x", str(i))
    assert len(lim.buckets) == 100

    def req(ip):
        return Request({"type": "http", "headers": [(b"cf-connecting-ip", ip.encode())], "client": ("127.0.0.1", 1)})
    assert client_ip(req("2001:db8:1:2::1")) == client_ip(req("2001:db8:1:2:ffff::9")) == "2001:db8:1:2::/64"
    assert client_ip(req("203.0.113.5")) == "203.0.113.5"
    assert client_ip(req("::ffff:203.0.113.5")) == "203.0.113.5"
