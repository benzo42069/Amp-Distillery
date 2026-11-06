"""M2: sign-in checks, the free grant, and the access rules (RLS)."""
import threading
import time

import jwt
import psycopg
import pytest

from server import credits as C

from . import harness as H

TABLES = ("profiles", "free_grants", "uploads", "runs", "run_snapshots", "credit_ledger", "payments")


def test_new_verified_user_gets_34000_once(client, make_user):
    uid, h = make_user("new@example.com")
    r = client.get("/api/me", headers=h).json()
    assert r["balance"] == 34000 and r["granted_now"] and r["free_grant_given"]
    r = client.get("/api/me", headers=h).json()
    assert r["balance"] == 34000 and not r["granted_now"]


def test_parallel_first_sign_ins_grant_once(client, make_user, dburi):
    uid, h = make_user("race@example.com")
    out = []
    ts = [threading.Thread(target=lambda: out.append(client.get("/api/me", headers=h).json())) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert all(o["balance"] == 34000 for o in out)
    assert sum(o["granted_now"] for o in out) == 1
    with psycopg.connect(dburi) as c:
        assert c.execute("select count(*) from credit_ledger where user_id = %s", (uid,)).fetchone()[0] == 1


def test_unverified_email_gets_nothing_until_confirmed(client, make_user, dburi):
    uid, h = make_user("slow@example.com", confirmed=False)
    r = client.get("/api/me", headers=h).json()
    assert r["balance"] == 0 and "Confirm" in r["grant_note"]
    with psycopg.connect(dburi, autocommit=True) as c:
        c.execute("update auth.users set email_confirmed_at = now() where id = %s", (uid,))
    assert client.get("/api/me", headers=h).json()["balance"] == 34000


def test_gmail_variants_share_one_grant(client, make_user):
    _, h1 = make_user("Jane.Doe+amps@gmail.com")
    _, h2 = make_user("janedoe@googlemail.com")
    assert client.get("/api/me", headers=h1).json()["balance"] == 34000
    r = client.get("/api/me", headers=h2).json()
    assert r["balance"] == 0 and "already" in r["grant_note"]


def test_normalize_email():
    assert C.normalize_email(" J.Doe+x@GMail.com ") == "jdoe@gmail.com"
    assert C.normalize_email("j.doe+x@example.com") == "j.doe@example.com"


@pytest.mark.parametrize("case", ["none", "garbage", "expired", "wrong_aud", "wrong_iss", "unknown_key",
                                  "hs256_without_secret", "anonymous", "service_role", "not_uuid", "deleted_user"])
def test_bad_tokens_are_refused(client, keys, make_user, case):
    uid, _ = make_user("t@example.com")
    now = int(time.time())
    tokens = {
        "none": None,
        "garbage": "not.a.jwt",
        "expired": keys.token(uid, "t@example.com", exp=now - 10),
        "wrong_aud": keys.token(uid, "t@example.com", aud="anon"),
        "wrong_iss": keys.token(uid, "t@example.com", iss="https://evil.supabase.co/auth/v1"),
        "unknown_key": H.Keys().token(uid, "t@example.com"),
        "hs256_without_secret": jwt.encode(dict(sub=uid, aud="authenticated", role="authenticated",
                                                iss=f"{H.SUPABASE_URL}/auth/v1", exp=now + 60), "x" * 32,
                                           algorithm="HS256"),
        "anonymous": keys.token(uid, None, is_anonymous=True),
        "service_role": keys.token(uid, "t@example.com", role="service_role"),
        "not_uuid": keys.token("not-a-uuid", "t@example.com"),
        "deleted_user": keys.token("00000000-0000-4000-8000-000000000001", "t@example.com"),
    }
    t = tokens[case]
    r = client.get("/api/me", headers={"Authorization": f"Bearer {t}"} if t else {})
    assert r.status_code == 401


def test_browser_roles_cannot_touch_sequences(dburi):
    for role in ("anon", "authenticated"):
        c = H.as_role(dburi, role, "00000000-0000-4000-8000-000000000002")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute("select nextval('public.credit_ledger_id_seq')")


def test_anon_key_reads_nothing(client, make_user, dburi):
    _, h = make_user("a@example.com")
    client.get("/api/me", headers=h)
    c = H.as_role(dburi, "anon")
    for t in TABLES:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute(f"select * from public.{t}").fetchall()


def test_signed_in_user_reads_only_own_rows(client, make_user, dburi):
    a, ha = make_user("a@example.com")
    b, hb = make_user("b@example.com")
    client.get("/api/me", headers=ha)
    client.get("/api/me", headers=hb)
    with psycopg.connect(dburi, autocommit=True) as c:
        c.execute("insert into runs (user_id, name, recipe, steps, teacher_count, credits_held, job_token_hash) "
                  "values (%s, 'b-run', '{}', 1000, 1, 2000, 'secret-hash')", (b,))
    c = H.as_role(dburi, "authenticated", a)
    assert [r[0] for r in c.execute("select user_id::text from profiles").fetchall()] == [a]
    assert [r[0] for r in c.execute("select user_id::text from credit_ledger").fetchall()] == [a]
    assert c.execute("select count(*) from runs").fetchone()[0] == 0
    cb = H.as_role(dburi, "authenticated", b)
    assert cb.execute("select name from runs").fetchall() == [("b-run",)]
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        cb.execute("select job_token_hash from runs").fetchall()
    for t in ("payments", "free_grants"):
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute(f"select * from {t}").fetchall()
    for sql in ("insert into credit_ledger (user_id, amount, kind, idempotency_key) values (auth.uid(), 999999, 'admin', 'x')",
                "update profiles set storage_bytes = 0",
                "delete from credit_ledger",
                "insert into runs (user_id, name, recipe, steps, teacher_count, credits_held) "
                "values (auth.uid(), 'x', '{}', 100, 1, 1)"):
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute(sql)


def test_ledger_is_append_only_but_survives_account_deletion(client, make_user, dburi):
    uid, h = make_user("gone@example.com")
    client.get("/api/me", headers=h)
    with psycopg.connect(dburi, autocommit=True) as c:
        with pytest.raises(psycopg.errors.RaiseException):
            c.execute("update credit_ledger set amount = 1 where user_id = %s", (uid,))
        with pytest.raises(psycopg.errors.RaiseException):
            c.execute("delete from credit_ledger where user_id = %s", (uid,))
        c.execute("delete from auth.users where id = %s", (uid,))
        row = c.execute("select user_id, amount from credit_ledger where idempotency_key = %s",
                        (f"grant:{uid}",)).fetchone()
        assert row == (None, 34000)
        assert c.execute("select count(*) from free_grants").fetchone()[0] == 1  # can't re-claim


def test_config_is_public_and_has_no_secrets(client, services):
    services.settings.supabase_service_key = "service-secret"
    r = client.get("/api/config").json()
    assert r["supabase_anon_key"] == "anon-public" and "service-secret" not in str(r)


def test_site_pages_load(client):
    for path in ("/", "/app.html", "/auth.js", "/site.css", "/static/styles.css", "/static/assets/brand-mark.svg"):
        assert client.get(path).status_code == 200, path
