"""The run queue and its state table (hosting plan, sections 4 and 5).

Every status change is conditional (UPDATE ... WHERE status IN (...) RETURNING), and ledger
rows are written only when that update returned a row, in the same transaction. So a late
"done" from a worker after the watchdog failed the run changes nothing, and vice versa.

    queued    -> cancelled  user cancels                          full release
    queued    -> starting   dispatcher                            -
    starting  -> queued     no RunPod job id after 2 minutes      - (resubmitted)
    starting  -> failed     RunPod rejects it, its job ends       full release
                            before /worker/start, or 15 minutes
    starting  -> training   worker calls /worker/start            -
    training  -> exporting  worker reports the export phase       -
    training/exporting -> done    finished or stopped by the user release + charge for steps done
    training/exporting -> failed  crash, bad file, lost worker,   full release
                                  watchdog, export check failed
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from distill import validate as V
from distill.worker import GRACE, time_limit

from . import credits as C

ACTIVE = ("starting", "training", "exporting")
MAX_QUEUED_PER_USER = 2
STUCK_NO_JOB_S = 120
STUCK_STARTING_S = 15 * 60
NO_PROGRESS_S = 10 * 60
LIMIT_SLACK_S = 5 * 60  # the worker stops itself at the limit; the watchdog acts after this
JOB_DEAD = ("FAILED", "CANCELLED", "TIMED_OUT")  # RunPod job states that mean no worker is coming
GPU_RETRIES = 1        # a run that waited STUCK_STARTING_S for a GPU goes back in the queue this many times
PHASES = ("rendering", "training", "exporting", "done")
MAX_SNAPSHOT_BYTES = 64 * 1024     # one monitor snapshot, as JSON
MAX_TARGET_BYTES = 256 * 1024      # the monitor's target curve
MAX_REPORT_BYTES = 1024 * 1024     # report.json, read by the API on a 1 GB box
URL_QUERY_RE = re.compile(r"\?[^\s'\"\\]*")
SNAPSHOTS_KEPT = 80
DEFAULT_RUN_S = 8 * 60  # until there are finished runs to average
KEEP_SNAPSHOTS = 20  # a finished run's monitor replay
RECOVER_AFTER_S = 120  # quiet this long after RunPod says COMPLETED: the done post isn't coming
GPU_WAIT_S = 90  # typical wait for a GPU before training starts (started_at counts from training start)
OUTPUT_RE = re.compile(r"^(?:[A-Za-z0-9][A-Za-z0-9 _.\-]{0,80}\.nam|report\.json|student\.pt|preview-[A-Za-z0-9 _.\-]{1,80}\.wav)$")
MAX_OUTPUT_FILES = 100  # up to 64 listening previews, the .nam files, report and student


class NotFound(Exception):
    """No such run for this user (HTTP 404)."""


class Conflict(Exception):
    """The request can't be done in the run's current state (HTTP 409)."""


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def live_token(db, token: str) -> bool:
    """Whether a job token belongs to a run a worker may post for (cheap, before reading a body)."""
    if not token or len(token) > 200:
        return False
    return db.one("select 1 from runs where job_token_hash = %s and status = any(%s) limit 1",
                  (token_hash(token), list(ACTIVE))) is not None


# ---------- user actions ----------

# Download, upload and start-up time on top of the worker's own limit, for the endpoint timeout check.
TRANSFER_SLACK_S = 300


def listen_dis(uploads: dict, scoring_di, capture=None) -> list[dict]:
    """The user's own DIs a run renders listening previews on: the scoring DI first, then the
    newest others, up to V.MAX_LISTEN_DIS. The run's own capture signal is never one of them.
    The built-in clips are added by the worker."""
    dis = sorted((u for u in uploads.values() if u["kind"] == "di" and u["validated"]
                  and str(u["id"]) != str(capture or "")),
                 key=lambda u: (str(u["id"]) != str(scoring_di or ""), -u["created_at"].timestamp()))
    return [dict(file=str(u["id"]), name=u["name"]) for u in dis[:V.MAX_LISTEN_DIS]]


def submit(db, user_id: str, body: dict, gpu_timeout_s: int = 0, step_choices: tuple = ()) -> dict:
    """Validate, hold the credits and queue the run, in one transaction. A run that couldn't
    finish inside the GPU endpoint's execution timeout (gpu_timeout_s; 0 = unchecked) is refused
    up front, rather than killed by RunPod mid-training."""
    with db.tx() as c:
        uploads = {str(r["id"]): r for r in c.execute(
            "select id, kind, name, validated, created_at from uploads where user_id = %s", (user_id,)).fetchall()}

        def upload_id(ref, kind):
            u = uploads.get(str(ref or ""))
            if u is None or u["kind"] != kind or not u["validated"]:
                raise ValueError(f"Unknown {'model' if kind == 'teacher' else 'DI'}: {ref}")
            return str(u["id"])

        body = dict(body, listen=listen_dis(uploads, body.get("validation_input"), body.get("input")))
        recipe = V.build_recipe(body, lambda t: upload_id(t.get("path") or t.get("file"), "teacher"),
                                lambda key, v: upload_id(v, "di"))
        if step_choices and recipe["steps"] not in step_choices:
            raise ValueError("Pick a training length from the list: "
                             + " or ".join(f"{n:,} steps" for n in sorted(step_choices)) + ".")
        recipe["steps"] = min(max(recipe["steps"], C.MIN_STEPS), C.MAX_STEPS)
        for t in recipe["teachers"] + recipe.get("listen", []):  # the worker request names files by upload id
            t["file"] = t.pop("path")
        cost = C.run_cost(recipe["steps"], len(recipe["teachers"]))
        if gpu_timeout_s:
            need = time_limit(recipe["steps"], len(recipe["teachers"]), recipe["student"]) + GRACE + TRANSFER_SLACK_S
            if need > gpu_timeout_s:
                raise ValueError("This run is longer than our GPUs allow at the moment. "
                                 "Use fewer steps or models, or a smaller model size.")

        C.lock_profile(c, user_id)
        # Look again under the lock: a file may have been deleted (or the account) while we waited.
        ids = {t["file"] for t in recipe["teachers"]} | {recipe[k] for k in ("input", "validation_input") if recipe.get(k)}
        still = c.execute("select count(*) as n from uploads where user_id = %s and validated and id = any(%s::uuid[])",
                          (user_id, list(ids))).fetchone()["n"]
        if still != len(ids):
            raise ValueError("One of the files in this blend was just deleted. Pick it again.")
        bal = C.balance(c, user_id)
        if bal < cost:
            raise ValueError(f"This run needs {cost:,} credits and you have {max(bal, 0):,}. Buy more credits or "
                             f"use fewer steps or models.")
        counts = c.execute("select count(*) filter (where status = 'queued') as q, "
                           "count(*) filter (where status = any(%s)) as a from runs where user_id = %s",
                           (list(ACTIVE), user_id)).fetchone()
        if counts["q"] >= MAX_QUEUED_PER_USER:
            raise ValueError(f"You already have {counts['q']} runs waiting. Wait for one to start, or cancel one.")
        if c.execute("select 1 from runs where user_id = %s and name = %s", (user_id, recipe["name"])).fetchone():
            raise ValueError(f"A run called '{recipe['name']}' already exists. Pick another name.")
        run_id = str(uuid.uuid4())
        c.execute("insert into runs (id, user_id, name, recipe, steps, teacher_count, credits_held) "
                  "values (%s, %s, %s, %s, %s, %s, %s)",
                  (run_id, user_id, recipe["name"], json.dumps(recipe), recipe["steps"], len(recipe["teachers"]), cost))
        C.add_entry(c, user_id, -cost, "hold", f"run:{run_id}:hold", run_id=run_id)
        return dict(ok=True, id=run_id, name=recipe["name"], cost=cost, balance=bal - cost)


def stop(db, user_id: str, name: str) -> dict:
    """Queued: cancel and release now. Running: ask the worker to stop and keep the best model."""
    with db.tx() as c:
        run = c.execute("select id, status from runs where user_id = %s and name = %s for update",
                        (user_id, name)).fetchone()
        if run is None:
            raise NotFound(name)
        if run["status"] == "queued":
            _finish_failed(c, run["id"], ("queued",), None, status="cancelled")
            return dict(ok=True, cancelled=True)
        if run["status"] in ACTIVE:
            c.execute("update runs set stop_requested = true where id = %s", (run["id"],))
            return dict(ok=True, stopping=True)
        raise ValueError("That run is not training.")


# ---------- finishing (shared by worker reports and the watchdog) ----------

def _release(c, run: dict) -> None:
    C.lock_profile(c, run["user_id"])
    C.add_entry(c, run["user_id"], run["credits_held"], "release", f"run:{run['id']}:release", run_id=run["id"])


def _finish_failed(c, run_id, from_states, error: str | None, internal: str | None = None,
                   status: str = "failed") -> bool:
    run = c.execute(
        "update runs set status = %s, error = %s, internal_error = %s, finished_at = now(), job_token_hash = null "
        "where id = %s and status = any(%s) returning id, user_id, credits_held",
        (status, error, internal, run_id, list(from_states))).fetchone()
    if run is None:
        return False
    _release(c, run)
    c.execute("delete from run_snapshots where run_id = %s", (run_id,))
    c.execute("update runs set live = null where id = %s", (run_id,))
    return True


def finish_done(c, run_id, steps_done: int, best_esr, outputs: list[str], report: dict | None) -> bool:
    steps_done = max(0, int(steps_done))
    run = c.execute(
        "update runs set status = 'done', steps_done = least(%s, steps), best_esr = %s, outputs = %s, report = %s, "
        "finished_at = now(), job_token_hash = null, output_path = user_id::text || '/' || id::text "
        "where id = %s and status in ('training', 'exporting') returning id, user_id, credits_held, steps, teacher_count",
        (steps_done, best_esr, json.dumps(outputs), json.dumps(report) if report else None, run_id)).fetchone()
    if run is None:
        return False
    _release(c, run)
    # Stopped before a single step trained: nothing is charged (the credits page promises unused
    # credits back). Otherwise the steps done plus the per-model fee, never more than was held.
    charge = 0 if steps_done == 0 else \
        max(0, min(C.run_cost(min(steps_done, run["steps"]), run["teacher_count"]), run["credits_held"]))
    C.add_entry(c, run["user_id"], -charge, "charge", f"run:{run_id}:charge", run_id=run_id,
                note=f"{steps_done} steps, {run['teacher_count']} models")
    # The snapshots stay, so the monitor can replay a finished run; sweep_outputs (ops.py) clears
    # them. Thin them to about KEEP_SNAPSHOTS first (evenly spaced, always the last): ~2 MB a run
    # would otherwise sit in Postgres for 30 days.
    c.execute("with s as (select seq, row_number() over (order by seq) as rn, count(*) over () as n "
              "from run_snapshots where run_id = %s and seq >= 0) "
              "delete from run_snapshots d using s where d.run_id = %s and d.seq = s.seq and s.n > %s "
              "and s.rn <> s.n and (s.rn - 1) %% ceil(s.n::numeric / %s)::int <> 0",
              (run_id, run_id, KEEP_SNAPSHOTS, KEEP_SNAPSHOTS))
    c.execute("update runs set live = null where id = %s", (run_id,))
    return True


def output_prefix(user_id, run_id) -> str:
    return f"{user_id}/{run_id}"


# ---------- dispatcher and watchdog ----------

_brake_logged = [0.0]
_brake_on = [0.0]  # monotonic time the brake last held a run back; queued runs say so for a minute


def brake_active() -> bool:
    return time.monotonic() - _brake_on[0] < 60 if _brake_on[0] else False


def daily_steps(c) -> int:
    """Steps of every run sent to a GPU in the last 24 hours (failed ones too: the GPU time was spent)."""
    return int(c.execute("select coalesce(sum(steps), 0) as n from runs where started_at > now() - interval '1 day' "
                         "and status <> 'cancelled'").fetchone()["n"])


def dispatch_once(db, gpu, max_in_flight: int, max_daily_steps: int = 0) -> str | None:
    """Start the oldest queued run whose owner has nothing running, if a worker slot is free and
    the day's GPU budget (max_daily_steps, 0 = none) isn't used up."""
    token = secrets.token_urlsafe(32)
    with db.tx() as c:
        busy = c.execute("select count(*) as n from runs where status = any(%s)", (list(ACTIVE),)).fetchone()["n"]
        if busy >= max_in_flight:
            return None
        if max_daily_steps and daily_steps(c) >= max_daily_steps:
            _brake_on[0] = time.monotonic()
            if time.monotonic() - _brake_logged[0] > 3600:
                _brake_logged[0] = time.monotonic()
                print(f"ALERT GPU brake: {max_daily_steps:,} steps dispatched in 24 h; queued runs wait", flush=True)
            return None
        run = c.execute(
            "select id from runs r where status = 'queued' and not exists "
            "(select 1 from runs a where a.user_id = r.user_id and a.status = any(%s)) "
            "order by queued_at limit 1 for update skip locked", (list(ACTIVE),)).fetchone()
        if run is None:
            return None
        run_id = run["id"]
        c.execute("update runs set status = 'starting', started_at = now(), job_token_hash = %s, runpod_job_id = null "
                  "where id = %s", (token_hash(token), run_id))
    try:
        job_id = gpu.submit(str(run_id), token)
    except Exception as e:
        with db.tx() as c:
            _finish_failed(c, run_id, ("starting",), "Our GPU service didn't accept the run. Your credits were "
                           "returned; please try again.", internal=repr(e)[:500])
        return str(run_id)
    with db.tx() as c:
        c.execute("update runs set runpod_job_id = %s where id = %s and job_token_hash = %s "
                  "and status in ('starting', 'training')", (job_id, run_id, token_hash(token)))
    return str(run_id)


def watchdog_once(db, gpu, storage=None) -> list[str]:
    """Requeue, fail, finish or cancel runs that went quiet. Returns what it did, for the logs."""
    did = []
    with db.tx() as c:
        for r in c.execute("update runs set status = 'queued', job_token_hash = null, started_at = null "
                           "where status = 'starting' and runpod_job_id is null "
                           "and started_at < now() - make_interval(secs => %s) returning id",
                           (STUCK_NO_JOB_S,)).fetchall():
            did.append(f"requeued {r['id']} (no RunPod job)")
    rows = db.all(
        "select id, user_id, status, runpod_job_id, steps, steps_done, best_esr, teacher_count, started_at, "
        "last_progress_at, progress, issued_outputs, coalesce(recipe->>'student', 'standard') as student, "
        "extract(epoch from now() - started_at) as age, "
        "extract(epoch from now() - coalesce(last_progress_at, started_at)) as quiet from runs "
        "where status = any(%s)", (list(ACTIVE),))
    for r in rows:
        reason = internal = None
        job = _job_state(gpu, r["runpod_job_id"]) if r["runpod_job_id"] else None
        if job and job[0] == "COMPLETED" and r["status"] != "starting" and storage is not None \
                and r["quiet"] > RECOVER_AFTER_S:
            # The worker finished but its /worker/done never arrived (B7): if the model is in
            # storage, finish the run with what it reported last instead of failing it later.
            if _recover_finished(db, storage, r):
                did.append(f"settled {r['id']} from storage (done post lost)")
                continue
        if r["status"] == "starting" and r["age"] > STUCK_STARTING_S and not (job and job[0] in JOB_DEAD) \
                and _int((r["progress"] or {}).get("gpu_retries")) < GPU_RETRIES:
            # No GPU yet (RunPod busy): back to the front of the queue once before giving up (B8e).
            if _requeue_for_gpu(db, gpu, r):
                did.append(f"requeued {r['id']} (no GPU in time)")
            continue
        if job and (job[0] in JOB_DEAD or (job[0] == "COMPLETED" and r["status"] == "starting")):
            # The worker is gone. In 'starting' even COMPLETED counts: it ended without /worker/start.
            reason = ("Our GPU worker couldn't start this run." if r["status"] == "starting"
                      else "The GPU running this stopped unexpectedly.")
            internal = f"watchdog: RunPod job {job[0]}" + (f": {job[1]}" if job[1] else "")
        elif r["status"] == "starting" and r["age"] > STUCK_STARTING_S:
            reason = "The run didn't start on a GPU in time."
        elif r["status"] != "starting" and r["quiet"] > NO_PROGRESS_S:
            reason = "We lost contact with the GPU running this."
        elif r["status"] != "starting" and r["age"] > time_limit(r["steps"], r["teacher_count"], r["student"]) + LIMIT_SLACK_S:
            reason = "The run went over its time limit."
        if reason is None:
            continue
        with db.tx() as c:
            # Re-read under a lock: a progress post or status change since the scan above wins.
            now = c.execute("select status, last_progress_at, started_at from runs where id = %s for update",
                            (r["id"],)).fetchone()
            if now is None or (now["status"], now["last_progress_at"], now["started_at"]) != \
                    (r["status"], r["last_progress_at"], r["started_at"]):
                continue
            failed = _finish_failed(c, r["id"], (r["status"],), reason + " Your credits were returned.",
                                    internal=internal or f"watchdog: {reason}")
        if failed:
            did.append(f"failed {r['id']}: {reason}" + (f" ({internal})" if internal else ""))
            if r["runpod_job_id"] and not internal:  # a job RunPod already ended needs no cancel
                try:
                    gpu.cancel(r["runpod_job_id"])
                except Exception as e:
                    did.append(f"cancel {r['runpod_job_id']} failed: {e!r}")
    return did


def redact(text: str) -> str:
    """Drop URL query strings (signed links carry their token there) before an error is stored."""
    return URL_QUERY_RE.sub("?…", text or "")


def _num(v, lo=-1e12, hi=1e12):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and lo <= v <= hi \
        else None


def _clean_log(raw) -> list:
    """The evaluation history from the worker: only numbers, at most 200 entries of 16 scores."""
    out = []
    for e in (raw if isinstance(raw, list) else [])[-200:]:
        if not isinstance(e, dict):
            continue
        scores = e.get("val_esr") if isinstance(e.get("val_esr"), list) else [e.get("val_esr")]
        out.append(dict(step=max(0, min(_int(e.get("step")), 10_000_000)), loss=_num(e.get("loss")),
                        val_esr=[x for x in (_esr(v) for v in scores[:16]) if x is not None],
                        seconds=_num(e.get("seconds"), 0, 1e7)))
    return out


def _clean_progress(p: dict) -> dict:
    """The worker's progress.json, with known keys, known phases, finite numbers and short strings."""
    out = {}
    if p.get("phase") in PHASES:
        out["phase"] = p["phase"]
    for k in ("step", "steps", "teachers", "rendered"):
        if k in p:
            out[k] = max(0, min(_int(p.get(k)), 10_000_000))
    for k in ("elapsed", "eta", "loss", "best"):
        if _num(p.get(k)) is not None:
            out[k] = _num(p.get(k))
    if isinstance(p.get("device"), str):
        out["device"] = p["device"][:40]
    if "log" in p:
        out["log"] = _clean_log(p.get("log"))
    return out


def _small_json(v, limit: int) -> str | None:
    s = json.dumps(v)
    return s if len(s) <= limit else None


def _job_state(gpu, job_id: str) -> tuple[str, str] | None:
    """RunPod's view of a job, or None when it can't be asked (the timers still apply)."""
    try:
        return gpu.status(job_id) if hasattr(gpu, "status") else None
    except Exception:
        return None


def _requeue_for_gpu(db, gpu, r) -> bool:
    with db.tx() as c:
        back = c.execute(
            "update runs set status = 'queued', job_token_hash = null, started_at = null, runpod_job_id = null, "
            "progress = %s where id = %s and status = 'starting' and started_at = %s returning id",
            (json.dumps({"gpu_retries": _int((r["progress"] or {}).get("gpu_retries")) + 1}), r["id"],
             r["started_at"])).fetchone()
    if back and r["runpod_job_id"]:
        try:
            gpu.cancel(r["runpod_job_id"])
        except Exception:
            pass  # its token is cleared, so a late worker can't touch the run
    return back is not None


def _recover_finished(db, storage, r) -> bool:
    prefix = output_prefix(r["user_id"], r["id"])
    issued = [n for n in (r["issued_outputs"] or []) if isinstance(n, str) and OUTPUT_RE.fullmatch(n)]
    try:
        sizes = each(lambda n: storage.size("outputs", f"{prefix}/{n}"), issued)
        present = [n for n, size in zip(issued, sizes) if size is not None]
    except Exception:
        return False
    if not any(n.endswith(".nam") for n in present):
        return False
    report = _read_report(storage, prefix) if "report.json" in present else None
    if _wrong_size(r["student"], report):  # never deliver it: fail the run now and return the credits
        with db.tx() as c:
            _finish_failed(c, r["id"], ("training", "exporting"), WRONG_SIZE_MSG,
                           internal=f"ordered {r['student']}, worker trained {report['student']}")
        return True
    # The worker's done post was lost, so its step count is too. The report's last evaluation is
    # a floor; with no report, a .nam that exists means training ran, so charge the full run
    # (never more than was held) rather than whatever progress post happened to arrive last.
    log = (report or {}).get("log") or []
    last = max((e.get("step") or 0 for e in log if isinstance(e, dict)), default=0)
    steps = max(int(r["steps_done"] or 0), int(last)) if report else int(r["steps"])
    best = (report or {}).get("best_mean_val_esr") or r["best_esr"]
    with db.tx() as c:
        return finish_done(c, r["id"], steps, best, present,
                           dict(report or {}, timed_out=False, stopped=False, recovered=True))


# ---------- worker calls ----------

def worker_run(c, run_id: str, token: str, states=ACTIVE, lock: bool = False) -> dict:
    try:
        uuid.UUID(run_id)
    except ValueError:
        raise PermissionError("bad run id") from None
    row = c.execute("select * from runs where id = %s and job_token_hash = %s and status = any(%s)"
                    + (" for update" if lock else ""), (run_id, token_hash(token), list(states))).fetchone()
    if row is None:
        raise PermissionError("unknown run or token")
    return row


def worker_start(db, storage, run_id: str, token: str) -> dict:
    with db.tx() as c:
        # A retry after a lost reply is fine while the run hasn't reported progress yet.
        run = worker_run(c, run_id, token, ("starting", "training"), lock=True)
        if run["status"] == "training" and run["steps_done"]:
            raise PermissionError("already started")
        if run["status"] == "starting":
            # started_at counted from dispatch while waiting for a GPU; from here it is training time.
            c.execute("update runs set status = 'training', started_at = now(), last_progress_at = now() "
                      "where id = %s", (run_id,))
        recipe = run["recipe"]
        ids = [t["file"] for t in recipe["teachers"]] + [recipe[k] for k in ("input", "validation_input") if recipe.get(k)]
        extra = [e["file"] for e in recipe.get("listen") or []]
        ups = {str(u["id"]): u for u in c.execute(
            "select id, kind, storage_path from uploads where user_id = %s and id = any(%s::uuid[])",
            (run["user_id"], ids + extra)).fetchall()}
    missing = [i for i in ids if i not in ups]
    # A DI used only for listening may be deleted before the run starts: just leave it out.
    if extra:
        recipe = dict(recipe, listen=[e for e in recipe["listen"] if e["file"] in ups])
        ids += [e["file"] for e in recipe["listen"] if e["file"] not in ids]
    if missing:
        with db.tx() as c:
            _finish_failed(c, run_id, ("training",), "One of the files in this blend was deleted before it started. "
                           "Your credits were returned.")
        raise Conflict("file deleted")
    urls = each(lambda i: storage.download_url("uploads", ups[i]["storage_path"], 3600), ids)
    downloads = {i: dict(url=u, kind="nam" if ups[i]["kind"] == "teacher" else "wav") for i, u in zip(ids, urls)}
    return dict(request=recipe, downloads=downloads)


def each(fn, items) -> list:
    """fn over items, several at a time, in order. Storage calls are one HTTP round trip each,
    so signing a run's 20-odd links one after another is what made pages and workers wait."""
    items = list(items)
    if len(items) < 2:
        return [fn(i) for i in items]
    with ThreadPoolExecutor(min(8, len(items))) as pool:
        return list(pool.map(fn, items))


def _esr(v):
    """A finite, sane error figure from the worker, or None."""
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < 1e6 else None


def _int(v) -> int:
    try:
        return int(v or 0)
    except (TypeError, ValueError, OverflowError):
        return 0


LIVE_KEPT = 24        # live frames kept per run (about 6 s of training at 4 a second)
LIVE_POINTS = 512     # most points in one live frame


def _live_frames(raw) -> list:
    """The worker's live frames, checked: an int step, a finite esr, and up to LIVE_POINTS finite numbers."""
    out = []
    for f in (raw if isinstance(raw, list) else [])[-LIVE_KEPT:]:
        if not isinstance(f, dict) or not isinstance(f.get("step"), int) or not 0 <= f["step"] <= 10_000_000:
            continue
        y = f.get("y")
        if not isinstance(y, list) or not 0 < len(y) <= LIVE_POINTS or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and abs(v) < 100 for v in y):
            continue
        t = f.get("t")
        t = round(float(t), 3) if isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) else None
        out.append(dict(step=f["step"], t=t, esr=_esr(f.get("esr")), y=y))
    return out


def worker_progress(db, run_id: str, token: str, body: dict) -> dict:
    progress = body.get("progress") or {}
    if not isinstance(progress, dict):
        raise ValueError("progress must be an object")
    progress = _clean_progress(progress)
    raw_snaps = body.get("snapshots") if isinstance(body.get("snapshots"), list) else []
    snaps = [(s["step"], j) for s in raw_snaps[-SNAPSHOTS_KEPT:]
             if isinstance(s, dict) and isinstance(s.get("step"), int) and 0 <= s["step"] <= 10_000_000
             and (j := _small_json(s, MAX_SNAPSHOT_BYTES)) is not None]
    target = _small_json(body["target"], MAX_TARGET_BYTES) if isinstance(body.get("target"), dict) else None
    with db.tx() as c:
        run = worker_run(c, run_id, token, ("training", "exporting"))
        status = "exporting" if progress.get("phase") in ("exporting", "done") else run["status"]
        best = progress.get("best")
        c.execute("update runs set progress = %s, steps_done = greatest(steps_done, %s), last_progress_at = now(), "
                  "best_esr = coalesce(%s, best_esr), status = %s where id = %s and status in ('training', 'exporting')",
                  (json.dumps(progress), max(0, min(_int(progress.get("step")), run["steps"])),
                   _esr(best),
                   status, run_id))
        if target is not None:
            c.execute("insert into run_snapshots (run_id, seq, data) values (%s, -1, %s) "
                      "on conflict (run_id, seq) do update set data = excluded.data", (run_id, target))
        for step, data in snaps:
            c.execute("insert into run_snapshots (run_id, seq, data) values (%s, %s, %s) on conflict do nothing",
                      (run_id, step, data))
        live = _live_frames(body.get("live"))
        if live:
            old = c.execute("select live from runs where id = %s", (run_id,)).fetchone()["live"] or []
            merged = {f["step"]: f for f in old + live if isinstance(f, dict) and isinstance(f.get("step"), int)}
            keep = [merged[k] for k in sorted(merged)][-LIVE_KEPT:]
            c.execute("update runs set live = %s where id = %s", (json.dumps(keep), run_id))
        if snaps:
            c.execute("delete from run_snapshots where run_id = %s and seq >= 0 and seq not in "
                      "(select seq from run_snapshots where run_id = %s and seq >= 0 order by seq desc limit %s)",
                      (run_id, run_id, SNAPSHOTS_KEPT))
        return dict(stop_requested=bool(run["stop_requested"]))


def worker_uploads(db, storage, run_id: str, token: str, body: dict) -> dict:
    files = body.get("files") or []
    if not isinstance(files, list) or len(files) > MAX_OUTPUT_FILES:
        raise ValueError("too many files")
    with db.tx() as c:
        run = worker_run(c, run_id, token, ("training", "exporting"))
    prefix = output_prefix(run["user_id"], run_id)
    names = []
    for f in files:
        name = str((f or {}).get("name") or "")
        if not OUTPUT_RE.fullmatch(name) or int((f or {}).get("size") or 0) > 60 * 1024 * 1024:
            raise ValueError(f"not an allowed output: {name!r}")
        names.append(name)
    # Recorded before any link is handed out, so deletion and the retention sweep find every file.
    db.one("update runs set issued_outputs = (select coalesce(jsonb_agg(distinct x), '[]') from "
           "jsonb_array_elements_text(issued_outputs || %s::jsonb) x) where id = %s returning id",
           (json.dumps(names), run_id))
    return dict(uploads=dict(zip(names, each(lambda n: storage.upload_url("outputs", f"{prefix}/{n}"), names))))


def worker_done(db, storage, run_id: str, token: str, body: dict) -> dict:
    with db.tx() as c:
        run = worker_run(c, run_id, token, ("training", "exporting"))
    if not body.get("ok"):
        err = str(body.get("error") or "The run failed.")[:300].rstrip()
        if not err.endswith((".", "!", "?")):
            err += "."
        internal = redact(json.dumps({k: body.get(k) for k in ("internal_error", "log_tail", "timed_out")}))[:20000]
        with db.tx() as c:
            _finish_failed(c, run_id, ("training", "exporting"), err + " Your credits were returned.", internal=internal)
        return dict(ok=True)
    prefix = output_prefix(run["user_id"], run_id)
    names = [n for n in body.get("files") or [] if isinstance(n, str) and OUTPUT_RE.fullmatch(n)]
    sizes = each(lambda n: storage.size("outputs", f"{prefix}/{n}"), names)
    present = [n for n, size in zip(names, sizes) if size is not None]
    if not any(n.endswith(".nam") for n in present):
        with db.tx() as c:
            _finish_failed(c, run_id, ("training", "exporting"), "The finished model didn't arrive. Your credits "
                           "were returned.", internal=f"uploads missing: {names}")
        return dict(ok=True)
    report = _read_report(storage, prefix) if "report.json" in present else None
    ordered = (run["recipe"] or {}).get("student") or "standard"
    if _wrong_size(ordered, report):
        with db.tx() as c:
            _finish_failed(c, run_id, ("training", "exporting"), WRONG_SIZE_MSG,
                           internal=f"ordered {ordered}, worker trained {report['student']}")
        return dict(ok=True)
    # Why it ended before its steps (B5): shown on the run instead of a plain "Finished".
    report = dict(report or {}, timed_out=bool(body.get("timed_out")), stopped=bool(body.get("stopped")))
    steps_done = max(0, min(_int(body.get("steps_done") or run["steps_done"]), run["steps"]))
    best = body.get("best_val_esr")
    with db.tx() as c:
        finish_done(c, run_id, steps_done, _esr(best) if _esr(best) is not None else run["best_esr"], present, report)
    return dict(ok=True)


WRONG_SIZE_MSG = ("The GPU was still on an older version and trained the wrong model size. "
                  "Your credits were returned. Please try again in a few minutes.")


def _wrong_size(ordered: str, report: dict | None) -> bool:
    """True when the worker says it trained a different model size than the run ordered.

    A worker image from before a size existed swaps an unknown size for Standard (its
    validate.py), so during a deploy an old worker could train an A2 run as Standard. Its
    report.json names the size it really trained; a report without one isn't judged."""
    got = (report or {}).get("student")
    return bool(got) and got != (ordered or "standard")


def _clean_listen(listen) -> list[dict]:
    """The Listen menu from report.json: clip names and preview file names, nothing else."""
    def name(v):
        return isinstance(v, str) and v.startswith("preview-") and OUTPUT_RE.fullmatch(v) is not None
    out = []
    for c in listen if isinstance(listen, list) else []:
        if not isinstance(c, dict) or not name(c.get("input")) or not isinstance(c.get("tones"), list):
            continue
        tones = [dict(label=str(t.get("label"))[:100], teacher=t["teacher"], student=t["student"])
                 for t in c["tones"][:16] if isinstance(t, dict) and name(t.get("teacher")) and name(t.get("student"))]
        sources = [dict(label=str(t.get("label"))[:100], file=t["file"])
                   for t in (c.get("sources") if isinstance(c.get("sources"), list) else [])[:16]
                   if isinstance(t, dict) and name(t.get("file"))]
        out.append(dict(name=str(c.get("name") or "Clip")[:60], own=bool(c.get("own")), input=c["input"], tones=tones,
                        sources=sources))
        if len(out) >= 16:
            break
    return out


def _read_report(storage, prefix: str) -> dict | None:
    """report.json, if it is small enough to parse here, reduced to what the pages show."""
    try:
        size = storage.size("outputs", f"{prefix}/report.json")
        if not size or size > MAX_REPORT_BYTES:
            return None
        full = json.loads(storage.get("outputs", f"{prefix}/report.json"))
        if not isinstance(full, dict):
            return None
        report = {k: (full.get(k)[:60] if isinstance(full.get(k), str) else None) for k in ("mode", "student", "device")}
        report["best_mean_val_esr"] = _esr(full.get("best_mean_val_esr"))
        report["log"] = _clean_log(full.get("log"))
        report["teachers"] = [{"label": str(t.get("label"))[:100]} for t in (full.get("teachers") or [])[:16]
                              if isinstance(t, dict)]
        report["listen"] = _clean_listen(full.get("listen"))
        return report
    except Exception:
        return None


# ---------- what the dashboard shows ----------

def _phase(r: dict) -> str:
    if r["status"] == "training":
        return (r["progress"] or {}).get("phase") or "training"
    return r["status"]


def summary(r: dict, position: int | None = None, wait_s: float | None = None,
            waiting_on: str | None = None) -> dict:
    recipe = r["recipe"] or {}
    best = r["best_esr"]
    return dict(name=r["name"], id=str(r["id"]), status=r["status"], phase=_phase(r), live=r["status"] in ("queued",) + ACTIVE,
                mode=recipe.get("mode"), teachers=[t.get("label") for t in recipe.get("teachers", [])],
                best=best, steps=r["steps"], steps_done=r["steps_done"], credits=r["credits_held"], stop_requested=r["stop_requested"],
                queue_position=position, wait_s=wait_s, error=r["error"],
                # A queued run waits for its owner's active run first (one at a time per account).
                waiting_on=waiting_on if r["status"] == "queued" else None,
                gpu_busy=r["status"] == "queued" and bool((r["progress"] or {}).get("gpu_retries")),
                timed_out=bool((r["report"] or {}).get("timed_out")),
                queued_at=r["queued_at"].isoformat() if r["queued_at"] else None)


def queue_info(c) -> tuple[dict, float]:
    """Position of every queued run, and the expected seconds per position.

    A run's position counts only each account's oldest queued run ahead of it. An account's later
    queued runs can't start before its first one has run, so they don't make anyone else's line
    longer. (The oldest still counts while its account has a run on a GPU: when that run ends it
    frees a slot, and the dispatcher usually gives the slot straight back to it.)"""
    queued = c.execute("select id, user_id from runs where status = 'queued' order by queued_at, id").fetchall()
    pos, ahead, seen = {}, 0, set()
    for r in queued:
        pos[r["id"]] = ahead + 1
        if r["user_id"] not in seen:
            ahead += 1
            seen.add(r["user_id"])
    avg = c.execute("select avg(extract(epoch from finished_at - started_at)) as s from "
                    "(select finished_at, started_at from runs where status = 'done' and started_at is not null "
                    "order by finished_at desc limit 20) x").fetchone()["s"]
    in_flight = c.execute("select count(*) as n from runs where status = any(%s)", (list(ACTIVE),)).fetchone()["n"]
    return pos, (float(avg or DEFAULT_RUN_S) + GPU_WAIT_S) / max(1, in_flight)


def _wait(r: dict, pos: dict, per: float, active: dict | None) -> float | None:
    """Seconds until a queued run should start. Behind the owner's own run, that run's time left
    (B8d); otherwise its place in the global queue."""
    if r["id"] not in pos:
        return None
    if active is not None:
        eta = (active["progress"] or {}).get("eta")
        left = float(eta) if isinstance(eta, (int, float)) and not isinstance(eta, bool) and math.isfinite(eta) \
            else float(DEFAULT_RUN_S)
        return max(0.0, left) + GPU_WAIT_S
    return pos[r["id"]] * per


def list_runs(db, user_id: str) -> dict:
    with db.tx() as c:
        rows = c.execute("select * from runs where user_id = %s order by queued_at desc limit 200", (user_id,)).fetchall()
        pos, per = queue_info(c)
    active = next((r for r in rows if r["status"] in ACTIVE), None)
    running = active["name"] if active else None
    runs = [summary(r, pos.get(r["id"]), _wait(r, pos, per, active), running) for r in rows]
    return dict(runs=runs, running=running)


def detail(db, storage, user_id: str, name: str) -> dict:
    with db.tx() as c:
        r = c.execute("select * from runs where user_id = %s and name = %s", (user_id, name)).fetchone()
        if r is None:
            raise NotFound(name)
        pos, per = queue_info(c)
        busy = c.execute("select name, progress from runs where user_id = %s and status = any(%s) limit 1",
                         (user_id, list(ACTIVE))).fetchone()
    s = summary(r, pos.get(r["id"]), _wait(r, pos, per, busy), busy and busy["name"])
    prefix = output_prefix(user_id, r["id"])
    files = sorted(n for n in r["outputs"] if n.endswith((".nam", ".wav")))
    urls = dict(zip(files, each(lambda n: storage.download_url(
        "outputs", f"{prefix}/{n}", 3600, filename=n if n.endswith(".nam") else None), files))) \
        if r["status"] == "done" else {}
    recipe = dict(r["recipe"])
    return dict(summary=s, recipe=recipe, report=r["report"], progress=r["progress"], files=files, urls=urls,
                log=_log_text(r, s))


def _log_text(r: dict, s: dict) -> str:
    """The monitor's log: the evaluations so far (in the local log's format), then the status."""
    entries = ((r["report"] or {}).get("log") or (r["progress"] or {}).get("log") or [])
    lines, best = [], None
    for e in entries if isinstance(entries, list) else []:
        if not isinstance(e, dict):
            continue
        step, loss = _int(e.get("step")), e.get("loss")
        scores = [v for v in (e.get("val_esr") if isinstance(e.get("val_esr"), list) else [e.get("val_esr")])
                  if _esr(v) is not None]
        line = f"step {step:6d}"
        if isinstance(loss, (int, float)) and not isinstance(loss, bool) and math.isfinite(loss):
            line += f"  loss {loss:.4f}"
        if scores:
            mean = sum(scores) / len(scores)
            line += f"  val ESR {mean:.4f}"
            if best is None or mean < best:
                best, line = mean, line + "  *best"
        lines.append(line)
    status = _status_text(r, s)
    if not lines and r["status"] in ACTIVE:
        status = "Getting the amps ready. Each evaluation shows here as training runs." if r["status"] != "starting" \
            else "Getting a GPU (usually under 2 minutes). Credits are only charged for steps trained."
    if r["status"] == "done" and best is not None:
        status = f"Done. Best validation ESR {best:.4f}. " + status
    return "\n".join(lines + ([status] if status else []))


def _status_text(r: dict, s: dict) -> str:
    if r["status"] == "queued":
        if s.get("waiting_on"):
            return f"Waiting for your run \"{s['waiting_on']}\" to finish. This one starts right after."
        if brake_active():
            return ("We've reached today's GPU limit. Your run starts as soon as capacity frees up; "
                    "your credits stay held, not spent, and you can cancel any time.")
        if s.get("gpu_busy"):
            return "GPUs are busy right now. We'll keep trying; your credits stay held, not spent."
        return f"Waiting in the queue (position {s['queue_position']})."
    if r["status"] == "failed":
        return r["error"] or "This run failed."
    if r["status"] == "cancelled":
        return "Cancelled before it started. Your credits were returned."
    if r["status"] == "done":
        if s.get("timed_out"):
            head = (f"Hit its time limit at {r['steps_done']:,} of {r['steps']:,} steps (a slower GPU than usual); "
                    "the unused steps were refunded.")
        else:
            head = f"Finished: {r['steps_done']:,} steps." + (
                " Stopped early; unused steps were refunded." if r["stop_requested"] else "")
        return (head
                + (" Its files were deleted 30 days after it finished." if r.get("outputs_expired_at") else ""))
    return ""


def snapshots(db, user_id: str, name: str, after: int, live_after: int | None = None) -> dict:
    with db.tx() as c:
        r = c.execute("select id, live from runs where user_id = %s and name = %s", (user_id, name)).fetchone()
        if r is None:
            raise NotFound(name)
        rows = c.execute("select seq, data from run_snapshots where run_id = %s and (seq > %s or (seq = -1 and %s < 0)) "
                         "order by seq", (r["id"], after, after)).fetchall()
    out = dict(snaps=[x["data"] for x in rows if x["seq"] >= 0])
    if after < 0:
        out["target"] = next((x["data"] for x in rows if x["seq"] == -1), None)
    if live_after is not None:
        out["live"] = [f for f in (r["live"] or []) if f.get("step", -1) > live_after]
    return out
