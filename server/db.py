"""Postgres access. The API connects as the database owner, which RLS doesn't restrict;
the browser never gets these credentials.

Supabase's transaction pooler (port 6543) doesn't keep prepared statements between
transactions, so they are turned off. Row locks (FOR UPDATE, SKIP LOCKED) work through it.
"""
from __future__ import annotations

from contextlib import contextmanager

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


class Db:
    def __init__(self, url: str, min_size: int = 1, max_size: int = 10):
        self.pool = ConnectionPool(url, min_size=min_size, max_size=max_size, open=True,
                                   kwargs=dict(row_factory=dict_row, prepare_threshold=None, autocommit=True))

    @contextmanager
    def tx(self):
        """One transaction: commits on success, rolls back on any exception."""
        with self.pool.connection() as conn:
            with conn.transaction():
                yield conn

    def one(self, sql: str, args=()):
        with self.tx() as c:
            return c.execute(sql, args).fetchone()

    def all(self, sql: str, args=()):
        with self.tx() as c:
            return c.execute(sql, args).fetchall()

    def close(self):
        self.pool.close()
