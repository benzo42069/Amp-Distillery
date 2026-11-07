"""Local test setup: a real Postgres (pgserver), the Supabase shim plus our migrations, and
session tokens signed with a test key, checked the same way as Supabase's published key set.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from pathlib import Path

import jwt
import psycopg
from cryptography.hazmat.primitives.asymmetric import ec

ROOT = Path(__file__).resolve().parents[2]
MIGRATIONS = ROOT / "supabase" / "migrations"
SHIM = Path(__file__).with_name("supabase_shim.sql")
SUPABASE_URL = "https://test-project.supabase.co"
PGDATA = Path(os.environ.get("TEST_PGDATA") or Path(tempfile.gettempdir()) / "amp-distillery-pg")

# Every test gets its own database, named t_<pid>_<random>. The prefix is how leftovers are
# identified; the pid says whether the run that made one is still going.
TEST_DB_PREFIX = "t_"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # someone else's process, alive
    return True

_server = None


def postgres_uri() -> str:
    global _server
    if _server is None:
        import pgserver
        _server = pgserver.get_server(str(PGDATA), cleanup_mode="stop")
        _drop_leftover_databases(_server.get_uri())
    return _server.get_uri()


def _drop_leftover_databases(base: str) -> None:
    """Drop test databases left behind by a run that was killed before its teardown ran.

    PGDATA outlives the process (cleanup_mode="stop"), so without this sweep a killed run
    leaves its databases behind and the data directory grows without bound. Several test runs
    can share the server at once (pgserver reuses it across processes), so only databases
    whose run has ended are dropped, never ones another live run is using.
    """
    with psycopg.connect(base, autocommit=True) as c:
        rows = c.execute("select datname from pg_database where left(datname, 2) = %s",
                         (TEST_DB_PREFIX,)).fetchall()
        for (name,) in rows:
            pid = name[len(TEST_DB_PREFIX):].split("_", 1)[0]
            # Names without a pid come from before pids were added: no live run makes those.
            if pid.isdigit() and _pid_alive(int(pid)):
                continue
            c.execute(f'drop database if exists "{name}" with (force)')


def fresh_database() -> str:
    """A new empty database with the shim and every migration (except storage) applied."""
    base = postgres_uri()
    name = f"{TEST_DB_PREFIX}{os.getpid()}_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(base, autocommit=True) as c:
        c.execute(f'create database "{name}"')
    uri = base.replace("/postgres?", f"/{name}?", 1)
    with psycopg.connect(uri, autocommit=True) as c:
        c.execute(SHIM.read_text())
        for m in sorted(MIGRATIONS.glob("*.sql")):
            if "storage" in m.name:  # needs Supabase's storage schema; buckets are made by hand locally
                continue
            c.execute(m.read_text())
    return uri


def drop_database(uri: str) -> None:
    """Drop a database created by fresh_database(), so a full run doesn't accumulate them."""
    name = psycopg.conninfo.conninfo_to_dict(uri).get("dbname") or ""
    if not name.startswith(TEST_DB_PREFIX):
        return  # never drop anything we didn't create
    with psycopg.connect(postgres_uri(), autocommit=True) as c:
        c.execute(f'drop database if exists "{name}" with (force)')


class Keys:
    """An ES256 signing key, as a new Supabase project would use."""

    def __init__(self):
        self.private = ec.generate_private_key(ec.SECP256R1())
        self.kid = uuid.uuid4().hex[:8]

    def token(self, sub: str, email: str | None = None, **extra) -> str:
        now = int(time.time())
        claims = dict(sub=sub, email=email, aud="authenticated", role="authenticated",
                      iss=f"{SUPABASE_URL}/auth/v1", iat=now, exp=now + 3600, is_anonymous=False)
        claims.update(extra)
        return jwt.encode(claims, self.private, algorithm="ES256", headers=dict(kid=self.kid))

    def jwks_client(self):
        keys = self

        class Static:
            def get_signing_key_from_jwt(self, token):
                kid = jwt.get_unverified_header(token).get("kid")
                if kid != keys.kid:
                    raise jwt.PyJWKClientError(f"Unable to find a signing key that matches: \"{kid}\"")
                return jwt.PyJWK(json.loads(jwt.algorithms.ECAlgorithm.to_jwk(keys.private.public_key())),
                                 algorithm="ES256")
        return Static()


def add_auth_user(uri: str, email: str | None, confirmed: bool = True, anonymous: bool = False) -> str:
    uid = str(uuid.uuid4())
    with psycopg.connect(uri, autocommit=True) as c:
        c.execute("insert into auth.users (id, email, email_confirmed_at, is_anonymous) "
                  "values (%s, %s, case when %s then now() end, %s)", (uid, email, confirmed, anonymous))
    return uid


def as_role(uri: str, role: str, sub: str | None = None):
    """A connection that behaves like PostgREST serving a request as `role` (and user `sub`)."""
    c = psycopg.connect(uri, autocommit=True)
    c.execute(f"set role {role}")
    if sub:
        c.execute("select set_config('request.jwt.claims', %s, false)", (json.dumps(dict(sub=sub, role=role)),))
    return c
