"""M5 operations: account deletion, retention sweeps and the health report (hosting plan, sections 7, 10, 11).

Account deletion
    Refused while a run is on a GPU (stop it first). Queued runs are cancelled and their credits
    released, uploads and run outputs are deleted from storage, then the auth user is deleted,
    which cascades to the profile, uploads and runs. The credit ledger and payment records keep
    their rows with the user id nulled (bookkeeping; the privacy page says so).

Retention
    Run outputs are kept 30 days after the run finishes; uploads until the user deletes them.
    Upload rows that never finished (validated = false) are cleaned up after a day.
"""
from __future__ import annotations

import time

import httpx

from . import credits as C
from . import runs as R

OUTPUT_DAYS = 30
ORPHAN_HOURS = 24
SWEEP_BATCH = 200
STUCK_QUIET_S = 5 * 60       # training with no progress this long shows as "stuck" in /healthz
HEARTBEAT_STALE_S = 120      # the dispatcher loop runs every 5 s; this long without a beat is down


class AccountBusy(Exception):
    """A run is on a GPU; the account can't be deleted until it ends (HTTP 409)."""


# ---------- account ----------

def account(db, user_id: str) -> dict:
    with db.tx() as c:
        p = c.execute("select email, created_at, storage_bytes from profiles where user_id = %s", (user_id,)).fetchone()
        n = c.execute("select (select count(*) from uploads where user_id = %(u)s and validated) as uploads, "
                      "(select count(*) from runs where user_id = %(u)s) as runs, "
                      "(select count(*) from runs where user_id = %(u)s and status = any(%(a)s)) as active",
                      dict(u=user_id, a=list(R.ACTIVE))).fetchone()
        bal = C.balance(c, user_id)
    return dict(created_at=p["created_at"].isoformat() if p else None,
                storage_bytes=p["storage_bytes"] if p else 0, uploads=n["uploads"], runs=n["runs"],
                active_runs=n["active"], balance=bal)


def _output_paths(r: dict) -> list[str]:
    """Every output file a run may have: what it reported, and every name it was given a link for."""
    prefix = R.output_prefix(r["user_id"], r["id"])
    names = {n for n in (r["outputs"] or []) + (r["issued_outputs"] or []) if isinstance(n, str)}
    return [f"{prefix}/{n}" for n in sorted(names)]


def delete_account(db, storage, auth_admin, user_id: str) -> dict:
    """Delete everything the user stored, then the user. Returns counts, for the log."""
    with db.tx() as c:
        try:
            C.lock_profile(c, user_id)
        except LookupError:
            pass  # never opened the dashboard: nothing stored
        if c.execute("select 1 from runs where user_id = %s and status = any(%s) limit 1",
                     (user_id, list(R.ACTIVE))).fetchone():
            raise AccountBusy("A run is training. Stop it (or wait for it to finish) first.")
        # Lock every queued or active run, then look again: the dispatcher may have moved one to
        # 'starting' while we waited for its lock.
        live = c.execute("select id, status from runs where user_id = %s and status = any(%s) for update",
                         (user_id, ["queued", *R.ACTIVE])).fetchall()
        if any(r["status"] in R.ACTIVE for r in live):
            raise AccountBusy("A run is starting. Wait for it to finish (or stop it) first.")
        cancelled = 0
        for r in live:
            cancelled += R._finish_failed(c, r["id"], ("queued",), None, status="cancelled")
        ups = c.execute("delete from uploads where user_id = %s returning storage_path", (user_id,)).fetchall()
        outs = c.execute("select id, user_id, outputs, issued_outputs from runs where user_id = %s", (user_id,)).fetchall()
        c.execute("update profiles set storage_bytes = 0 where user_id = %s", (user_id,))
    upload_paths = [u["storage_path"] for u in ups]
    output_paths = [p for r in outs for p in _output_paths(r)]
    for bucket, paths in (("uploads", upload_paths), ("outputs", output_paths)):
        for i in range(0, len(paths), 100):
            try:
                storage.delete(bucket, paths[i:i + 100])
            except Exception as e:  # keep going: the user asked for their account to go
                print(f"ALERT account delete {user_id}: storage delete failed, will retry: {e!r}", flush=True)
                try:
                    _queue_deletes(db, bucket, paths[i:i + 100], repr(e))
                except Exception as q:  # e.g. the pending_deletes migration isn't applied yet
                    print(f"ALERT account delete {user_id}: could not queue {len(paths[i:i + 100])} "
                          f"{bucket} paths for retry: {q!r}", flush=True)
    auth_admin.delete_user(user_id)
    return dict(cancelled=cancelled, uploads=len(upload_paths), outputs=len(output_paths))


class SupabaseAuthAdmin:
    """Deletes users through Supabase Auth's admin API (needs the service key)."""

    def __init__(self, url: str, service_key: str, client: httpx.Client | None = None):
        self.url, self.key = url.rstrip("/"), service_key
        self.http = client or httpx.Client(timeout=20)

    def delete_user(self, user_id: str) -> None:
        r = self.http.delete(f"{self.url}/auth/v1/admin/users/{user_id}",
                             headers={"apikey": self.key, "Authorization": f"Bearer {self.key}"})
        if r.status_code not in (200, 204, 404):
            raise RuntimeError(f"auth admin delete returned {r.status_code}")


class LocalAuthAdmin:
    """Local development and tests: the auth schema is in our own database."""

    def __init__(self, db):
        self.db = db

    def delete_user(self, user_id: str) -> None:
        with self.db.tx() as c:
            c.execute("delete from auth.users where id = %s", (user_id,))


def auth_admin_from_settings(settings, db):
    if settings.supabase_url:
        return SupabaseAuthAdmin(settings.supabase_url, settings.supabase_service_key)
    return LocalAuthAdmin(db)


# ---------- retention ----------

def sweep_outputs(db, storage, days: int = OUTPUT_DAYS) -> int:
    """Delete outputs of runs that finished more than `days` ago, and the leftovers of failed or
    cancelled runs after a day. Returns how many runs."""
    rows = db.all("select id, user_id, outputs, issued_outputs from runs where outputs_expired_at is null and ("
                  "(status = 'done' and finished_at < now() - make_interval(days => %s)) or "
                  "(status in ('failed', 'cancelled') and finished_at < now() - interval '1 day')) "
                  "order by finished_at limit %s", (days, SWEEP_BATCH))
    done = 0
    for r in rows:
        paths = _output_paths(r)
        try:
            if paths:
                storage.delete("outputs", paths)
        except Exception as e:
            print(f"ALERT output sweep {r['id']}: {e!r}", flush=True)
            continue
        with db.tx() as c:
            c.execute("delete from run_snapshots where run_id = %s", (r["id"],))
            c.execute("update runs set outputs = '[]', outputs_expired_at = now() where id = %s", (r["id"],))
        done += 1
    return done


def _queue_deletes(db, bucket: str, paths: list[str], error: str) -> None:
    """Remember files whose delete failed, so sweep_pending_deletes retries them."""
    with db.tx() as c:
        for path in paths:
            c.execute("insert into pending_deletes (bucket, path, last_error) values (%s, %s, %s) "
                      "on conflict (bucket, path) do update set last_error = excluded.last_error",
                      (bucket, path, error[:500]))


def delete_or_queue(db, storage, bucket: str, paths: list[str], what: str) -> None:
    """Delete files whose rows are already gone. If storage fails, queue them for
    sweep_pending_deletes instead: nothing else could ever find them again."""
    if not paths:
        return
    try:
        storage.delete(bucket, paths)
    except Exception as e:
        print(f"ALERT {what}: storage delete failed, will retry: {e!r}", flush=True)
        try:
            _queue_deletes(db, bucket, paths, repr(e))
        except Exception as q:
            print(f"ALERT {what}: could not queue {len(paths)} files for retry, they are orphaned: {q!r}",
                  flush=True)


def sweep_pending_deletes(db, storage) -> int:
    """Retry storage deletes that failed (account deletion, deleted or replaced uploads). Returns how
    many went through."""
    try:
        # Fewest tries first, so a few files storage keeps refusing can't crowd out newer ones.
        rows = db.all("select id, bucket, path from pending_deletes order by tries, id limit %s", (SWEEP_BATCH,))
    except Exception as e:  # the table is missing until its migration is applied
        print(f"ALERT pending delete sweep skipped: {e!r}", flush=True)
        return 0
    done = 0
    for bucket in sorted({r["bucket"] for r in rows}):
        batch = [r for r in rows if r["bucket"] == bucket]
        for i in range(0, len(batch), 100):
            part = batch[i:i + 100]
            ids = [r["id"] for r in part]
            try:
                storage.delete(bucket, [r["path"] for r in part])
            except Exception as e:
                db.one("update pending_deletes set tries = tries + 1, last_error = %s where id = any(%s) returning 1",
                       (repr(e)[:500], ids))
                print(f"ALERT pending delete retry failed ({len(part)} files): {e!r}", flush=True)
                continue
            db.one("delete from pending_deletes where id = any(%s) returning 1", (ids,))
            done += len(part)
    return done


def sweep_orphans(db, storage, hours: int = ORPHAN_HOURS) -> int:
    """Remove upload rows that never finished uploading, and their files if any arrived."""
    rows = db.all("select id, user_id, size, storage_path from uploads where not validated "
                  "and created_at < now() - make_interval(hours => %s) limit %s", (hours, SWEEP_BATCH))
    for r in rows:
        with db.tx() as c:
            try:
                C.lock_profile(c, str(r["user_id"]))
            except LookupError:
                pass
            gone = c.execute("delete from uploads where id = %s and not validated returning size", (r["id"],)).fetchone()
            if gone:
                c.execute("update profiles set storage_bytes = greatest(storage_bytes - %s, 0) where user_id = %s",
                          (gone["size"], r["user_id"]))
        if gone:  # if it finished uploading meanwhile, its file is in use: leave it
            delete_or_queue(db, storage, "uploads", [r["storage_path"]], f"orphan sweep {r['id']}")
    return len(rows)


# ---------- health ----------

def health(s) -> tuple[dict, bool]:
    """What /healthz reports, and whether the service is healthy."""
    out: dict = dict(ok=True)
    try:
        q = s.db.one(
            "select (select count(*) from runs where status = 'queued') as queued, "
            "(select count(*) from runs where status = any(%s)) as active, "
            "(select count(*) from runs where status in ('training', 'exporting') "
            " and last_progress_at < now() - make_interval(secs => %s)) as quiet, "
            "(select extract(epoch from now() - min(queued_at)) from runs where status = 'queued') as oldest_queued_s",
            (list(R.ACTIVE), STUCK_QUIET_S))
        out.update(database="ok", queued=q["queued"], active=q["active"], quiet_runs=q["quiet"],
                   oldest_queued_s=round(q["oldest_queued_s"]) if q["oldest_queued_s"] is not None else None)
    except Exception:
        out.update(ok=False, database="unreachable")
    loops = getattr(s, "loops", None)
    if s.settings.background:
        beat = getattr(loops, "last_beat", None)
        age = None if beat is None else round(time.monotonic() - beat)
        out["dispatcher"] = "ok" if age is not None and age < HEARTBEAT_STALE_S else "stalled"
        out["dispatcher_beat_s"] = age
        if out["dispatcher"] != "ok":
            out["ok"] = False
    else:
        out["dispatcher"] = "off"
    return out, out["ok"]
