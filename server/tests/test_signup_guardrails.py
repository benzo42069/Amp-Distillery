"""Free-grant brakes kept in the database: per network (survives restarts) and per browser."""
import threading

import psycopg

from server import credits as C

B1, B2 = "browser-one-0123456789", "browser-two-0123456789"


def grant(services, uid, email, ip=None, browser=None):
    return C.ensure_profile(services.db, uid, email, ip, browser)


def test_network_cap_is_in_the_database(services, make_user, dburi):
    for i in range(C.GRANTS_PER_NETWORK_DAY):
        uid, _ = make_user(f"n{i}@example.com")
        assert grant(services, uid, f"n{i}@example.com", f"203.0.113.{i}", f"browser-n{i}-0123456789")["granted_now"]
    uid, _ = make_user("late@example.com")
    r = grant(services, uid, "late@example.com", "203.0.113.200", "browser-late-0123456789")
    assert not r["granted_now"] and "per network" in r["grant_note"] and not r["profile"]["free_grant_given"]
    # Another network is unaffected.
    assert grant(services, uid, "late@example.com", "198.51.100.7", "browser-late-0123456789")["granted_now"]
    with psycopg.connect(dburi) as c:  # stored as hashes, never the address
        rows = c.execute("select mark from grant_marks where kind = 'network'").fetchall()
        assert len(rows) == 4 and not any("203.0.113" in r[0] for r in rows)


def test_network_30_day_cap_and_old_marks_expire(services, make_user, dburi):
    mark = C._mark("network", C._network("192.0.2.9"))
    with psycopg.connect(dburi, autocommit=True) as c:
        for _ in range(C.GRANTS_PER_NETWORK_30_DAYS):
            c.execute("insert into grant_marks (kind, mark, created_at) values ('network', %s, now() - interval '5 days')",
                      (mark,))
    uid, _ = make_user("month@example.com")
    assert "per network" in grant(services, uid, "month@example.com", "192.0.2.10", B1)["grant_note"]
    with psycopg.connect(dburi, autocommit=True) as c:
        c.execute("update grant_marks set created_at = now() - interval '31 days'")
    assert grant(services, uid, "month@example.com", "192.0.2.10", B1)["granted_now"]
    with psycopg.connect(dburi) as c:  # the expired marks were cleared when the grant was paid
        assert c.execute("select count(*) from grant_marks where kind = 'network'").fetchone()[0] == 1


def test_one_grant_per_browser(services, make_user):
    u1, _ = make_user("first@example.com")
    u2, _ = make_user("second@example.com")
    u3, _ = make_user("third@example.com")
    assert grant(services, u1, "first@example.com", "198.51.100.1", B1)["granted_now"]
    r = grant(services, u2, "second@example.com", "198.51.100.2", B1)
    assert not r["granted_now"] and "this browser" in r["grant_note"] and r["profile"]["free_grant_given"]
    assert grant(services, u2, "second@example.com", "198.51.100.2", B2)["balance"] == 0  # settled for good
    # No id, or a malformed one, skips this check (old pages, storage blocked).
    assert grant(services, u3, "third@example.com", "198.51.100.3", "short")["granted_now"]


def test_browser_id_header_reaches_the_grant(client, make_user):
    _, h1 = make_user("hdr1@example.com")
    _, h2 = make_user("hdr2@example.com")
    assert client.get("/api/me", headers={**h1, "X-Browser-Id": B1}).json()["balance"] == 34000
    r = client.get("/api/me", headers={**h2, "X-Browser-Id": B1}).json()
    assert r["balance"] == 0 and "this browser" in r["grant_note"]


def test_parallel_sign_ins_from_one_browser_grant_once(services, make_user):
    users = [make_user(f"p{i}@example.com")[0] for i in range(6)]
    out = []
    ts = [threading.Thread(target=lambda u=u, i=i: out.append(grant(services, u, f"p{i}@example.com", f"198.51.{i}.1", B2)))
          for i, u in enumerate(users)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sum(r["granted_now"] for r in out) == 1


def test_turnstile_key_reaches_config_and_csp(services):
    from fastapi.testclient import TestClient
    from server.app import create_app
    services.settings.turnstile_site_key = "0x4AAAA-public-site-key"
    with TestClient(create_app(services)) as c:
        r = c.get("/api/config")
        assert r.json()["turnstile_site_key"] == "0x4AAAA-public-site-key"
        csp = r.headers["content-security-policy"]
        assert "script-src 'self' https://static.cloudflareinsights.com https://challenges.cloudflare.com" in csp
        assert "frame-src https://challenges.cloudflare.com" in csp
    services.settings.turnstile_site_key = ""
    with TestClient(create_app(services)) as c:
        assert "challenges.cloudflare.com" not in c.get("/api/config").headers["content-security-policy"]
