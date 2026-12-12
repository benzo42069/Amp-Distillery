"""Run the whole site locally with no cloud accounts: an embedded Postgres with the schema,
local file storage, and the GPU worker run in-process instead of on RunPod.

    python -m server.dev              # http://127.0.0.1:8780
    python -m server.dev --fresh      # start from an empty database

Without SUPABASE_URL it signs you in as dev@localhost (DEV_LOGIN), so no accounts are needed.
Set SUPABASE_URL and SUPABASE_ANON_KEY to try real sign-in against a Supabase project.
"""
from __future__ import annotations

import argparse
import os
import secrets
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "runs" / "_server-dev"


def database(fresh: bool) -> str:
    import pgserver
    from .tests import harness as H
    srv = pgserver.get_server(str(STATE / "pg"), cleanup_mode="stop")
    base = srv.get_uri()
    uri = base.replace("/postgres?", "/distillery?", 1)
    with psycopg.connect(base, autocommit=True) as c:
        exists = c.execute("select 1 from pg_database where datname = 'distillery'").fetchone()
        if exists and not fresh:
            with psycopg.connect(uri) as d:  # made before migrations were tracked: start again
                fresh = d.execute("select to_regclass('dev.applied') is null").fetchone()[0]
            if fresh:
                print("Dev database predates migration tracking; starting it fresh.")
        if exists and fresh:
            c.execute('drop database distillery with (force)')
            exists = None
        if not exists:
            c.execute("create database distillery")
            with psycopg.connect(uri, autocommit=True) as d:
                d.execute(H.SHIM.read_text())
                d.execute("create schema dev; create table dev.applied (name text primary key)")
    with psycopg.connect(uri, autocommit=True) as d:  # apply migrations added since last time
        done = {r[0] for r in d.execute("select name from dev.applied")}
        for m in sorted(H.MIGRATIONS.glob("*.sql")):
            if "storage" not in m.name and m.name not in done:
                with d.transaction():
                    d.execute(m.read_text())
                    d.execute("insert into dev.applied values (%s)", (m.name,))
                print(f"applied {m.name}")
    return uri


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("DATABASE_URL", database(a.fresh))
    os.environ.setdefault("STORAGE", "local")
    os.environ.setdefault("LOCAL_STORAGE_DIR", str(STATE / "storage"))
    os.environ.setdefault("GPU", "fake")
    os.environ.setdefault("PUBLIC_URL", f"http://127.0.0.1:{a.port}")
    secret_file = STATE / "link-secret"
    if not secret_file.exists():
        secret_file.write_text(secrets.token_hex(32))
    os.environ.setdefault("LINK_SECRET", secret_file.read_text())
    if not os.environ.get("SUPABASE_URL"):  # never trust a repo secret next to a real project
        os.environ.setdefault("SUPABASE_JWT_SECRET", "dev-only-not-a-real-secret-0123456789")
        os.environ.setdefault("DEV_LOGIN", "1")  # signs you in as dev@localhost
    import uvicorn
    from .app import build_from_env
    uvicorn.run(build_from_env(), host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
