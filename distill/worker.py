"""Hosted GPU worker: run one distill job for the Amp Distillery API.

    python -m distill worker                  # RunPod Serverless handler (the image's CMD)
    python -m distill worker --once JOB.json  # run one job without RunPod (testing)

The worker holds no storage keys. A RunPod job carries only a run id and a one-time job
token; everything else comes from the API, which checks the token:

  POST {api}/worker/start     {run_id}
      -> {request, downloads}
         request:   the blend request (same fields as the dashboard's Train button), with
                    each teacher's file, and the optional input / validation_input, given
                    as upload ids instead of paths
         downloads: {upload_id: {url, kind: "nam" | "wav"}}  short-lived signed links
  POST {api}/worker/progress  {run_id, progress, snapshots, target?}
      -> {stop_requested}
         progress:  the run's progress.json; snapshots: new monitor lines since the last
                    post (at most MAX_SNAPSHOTS); target: snapshot-target.json, sent once
  POST {api}/worker/uploads   {run_id, files: [{name, size}]}
      -> {uploads: {name: url}}  signed links for HTTP PUT, asked for at the end so they
                                 cannot expire during a long run
  POST {api}/worker/done      {run_id, ok, error?, stopped, timed_out, best_val_esr,
                               steps_done, files, seconds, log_tail}

Every call sends `Authorization: Bearer <job token>`. A stop request from the user arrives
as stop_requested and becomes the run's STOP file, so the run ends with its best model;
the worker never cancels the RunPod job to stop a run.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import validate as V

HERE = Path(__file__).resolve().parent
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
PROGRESS_EVERY = 1.0  # seconds between progress posts (live frames ride along)
MAX_SNAPSHOTS = 80  # the API keeps a rolling window of this many
STEPS_PER_SECOND = 28  # RTX 4000 Ada, standard student (benchmark of 2026-11-06)
# Time per step relative to Standard, with a margin. GPU benchmark (RTX A6000, 3,000 steps,
# 2026-11-08): Standard 20.9 steps/s, "a2" 16.6 (1.26x the time; it trains both A2 sizes),
# "a2-full" 20.5 (1.02x), "a2-lite" 20.7 (1.01x). On a CPU "a2" is 1.6x; a slower, compute-bound GPU
# (the A4000 isn't measured) could approach that, so "a2" is allowed the CPU ratio.
STEP_COST = {"a2": 1.6, "a2-full": 1.2, "a2-lite": 1.2}
GRACE = 90  # seconds after a stop at the time limit before the run is killed
OUTPUTS = ("*.nam", "report.json", "student.pt", "preview-*.wav")
CACHE_LIMIT = 10 * 1024 ** 3  # render cache on local disk, oldest files dropped past this
TIMEOUT = 30  # seconds per HTTP call
# Cloudflare (in front of the site) refuses Python's default "Python-urllib/x.y" agent with
# error 1010, so every request names the worker instead.
USER_AGENT = "amp-distillery-worker/1.0"


class JobError(Exception):
    """A problem with the job itself; the message is safe to show the user."""


def time_limit(steps: int, teachers: int, student: str = "standard") -> float:
    """Hard limit in seconds: 1.5x the expected time (hosting plan, section 4)."""
    return 1.5 * (steps * STEP_COST.get(student, 1.0) / STEPS_PER_SECOND + 25 * teachers + 60)


class Api:
    def __init__(self, base: str, run_id: str, token: str):
        self.base, self.run_id, self.token = base.rstrip("/"), run_id, token

    def post(self, path: str, body: dict, tries: int = 1) -> dict:
        data = json.dumps(dict(body, run_id=self.run_id)).encode()
        for attempt in range(tries):
            req = urllib.request.Request(self.base + path, data=data, method="POST", headers={
                "Authorization": f"Bearer {self.token}", "Content-Type": "application/json",
                "User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                    return json.loads(r.read() or b"{}")
            except urllib.error.HTTPError as e:
                if e.code < 500 or attempt == tries - 1:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == tries - 1:
                    raise
            time.sleep(min(30, 2 ** attempt))
        raise RuntimeError("unreachable")


def each(fn, items, workers: int = 6) -> list:
    """fn over items, several at a time, in order; the first error is raised. Downloads and
    uploads wait on the network, so a run's files move together instead of one by one."""
    items = list(items)
    if len(items) < 2:
        return [fn(i) for i in items]
    with ThreadPoolExecutor(min(workers, len(items))) as pool:
        return list(pool.map(fn, items))


def download(url: str, dest: Path, limit: int) -> None:
    """Stream a signed link to `dest`, refusing anything over `limit` bytes."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r, open(dest, "wb") as f:
        n = 0
        while chunk := r.read(1 << 16):
            n += len(chunk)
            if n > limit:
                raise JobError(f"An uploaded file is larger than {limit // (1024 * 1024)} MB.")
            f.write(chunk)


def upload(url: str, path: Path) -> None:
    ctype = {".nam": "application/json", ".json": "application/json", ".wav": "audio/wav"}.get(
        path.suffix, "application/octet-stream")
    for attempt in range(3):
        with open(path, "rb") as f:
            req = urllib.request.Request(url, data=f, method="PUT", headers={
                "Content-Type": ctype, "Content-Length": str(path.stat().st_size), "User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=120):
                    return
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == 2:
                    raise
        time.sleep(2 ** attempt)


def fetch_inputs(start: dict, work: Path) -> dict:
    """Download every referenced file, check it, and build the recipe from local paths."""
    request, links = start.get("request"), start.get("downloads")
    if not isinstance(request, dict) or not isinstance(links, dict):
        raise JobError("The job is missing its request.")
    inbox = work / "in"
    inbox.mkdir()
    local: dict[str, Path] = {}

    # Every file at once. Each failure is kept and raised when the recipe asks for that file, so
    # a listening DI that fails to arrive is still left out rather than failing the run.
    def get(item) -> Exception | None:
        ref, link = item
        if not ID_RE.match(str(ref)) or not isinstance(link, dict) or link.get("kind") not in ("nam", "wav"):
            return None  # fetch() refuses it if the recipe uses it
        try:
            download(str(link.get("url") or ""), inbox / f"{ref}.{link['kind']}",
                     V.MAX_NAM_BYTES if link["kind"] == "nam" else V.MAX_DI_BYTES)
        except Exception as e:
            return e
        return None
    failed = dict(zip(links, each(get, links.items())))

    def fetch(ref, kind: str) -> str:
        ref = str(ref or "")
        if not ID_RE.match(ref) or ref not in links:
            raise JobError(f"Unknown file: {ref!r}")
        link = links[ref]
        if link.get("kind") != kind:
            raise JobError(f"File {ref} is not a .{kind} file.")
        if ref not in local:
            p = inbox / f"{ref}.{kind}"
            if failed.get(ref) is not None:
                raise failed[ref]
            try:
                V.check_nam(p) if kind == "nam" else V.check_di(p)
            except ValueError as e:
                raise JobError(str(e)) from None
            local[ref] = p
        return str(local[ref])

    # DIs used only for listening are optional: one that is gone (deleted meanwhile) or broken is
    # left out rather than failing the run.
    keep = []
    for e in request.get("listen") or []:
        try:
            fetch(e.get("file") if isinstance(e, dict) else None, "wav")
            keep.append(e)
        except Exception as ex:
            print(f"Leaving out a listening DI: {ex}", flush=True)
    request = dict(request, listen=keep)
    try:
        return V.build_recipe(request, lambda t: fetch(t.get("file"), "nam"),
                              lambda key, v: fetch(v, "wav"))
    except ValueError as e:
        raise JobError(str(e)) from None


def prune_cache(cache: Path, limit: int = CACHE_LIMIT) -> None:
    files = sorted((p for p in cache.glob("*.f32")), key=lambda p: p.stat().st_atime)
    total = sum(p.stat().st_size for p in files)
    for p in files:
        if total <= limit:
            break
        total -= p.stat().st_size
        p.unlink(missing_ok=True)


class Relay(threading.Thread):
    """Posts progress and new monitor snapshots; turns stop_requested into the STOP file."""

    def __init__(self, api: Api, run_dir: Path):
        super().__init__(daemon=True)
        self.api, self.run_dir = api, run_dir
        self.lines_sent = 0
        self.live_sent = -1  # newest live frame step already posted
        self.target_sent = False
        self.stop_requested = False
        self.finished = threading.Event()

    def request_stop(self) -> None:
        self.stop_requested = True
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "STOP").touch()

    def tick(self) -> None:
        progress = _read_json(self.run_dir / "progress.json")
        if progress is None:
            return
        sent_before, live_before = self.lines_sent, self.live_sent
        body = dict(progress=progress, snapshots=self._new_snapshots())
        live = [f for f in (_read_json(self.run_dir / "live.json") or []) if isinstance(f, dict)
                and isinstance(f.get("step"), int) and f["step"] > self.live_sent]
        if live:
            body["live"] = live
            self.live_sent = live[-1]["step"]
        if not self.target_sent:
            target = _read_json(self.run_dir / "snapshot-target.json")
            if target is not None:
                body["target"] = target
        try:
            reply = self.api.post("/worker/progress", body)
        except Exception as e:  # progress is best effort; the job carries on
            print(f"progress post failed: {e}", flush=True)
            self.lines_sent, self.live_sent = sent_before, live_before  # resend them next time
            return
        self.target_sent = self.target_sent or "target" in body
        if reply.get("stop_requested") and not self.stop_requested:
            print("Stop requested by the user.", flush=True)
            self.request_stop()
        elif self.stop_requested and progress.get("phase") in ("rendering", "training"):
            (self.run_dir / "STOP").touch()  # training clears STOP when it starts; set it again

    def _new_snapshots(self) -> list:
        p = self.run_dir / "snapshots.jsonl"
        try:
            text = p.read_text()
        except OSError:
            return []
        complete = text.splitlines()
        if complete and not text.endswith("\n"):
            complete.pop()  # a line still being written
        new = complete[self.lines_sent:]
        self.lines_sent = len(complete)
        out = []
        for line in new[-MAX_SNAPSHOTS:]:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
        return out

    def run(self) -> None:
        while not self.finished.wait(PROGRESS_EVERY):
            self.tick()
        self.tick()  # final state



URL_QUERY_RE = re.compile(r"\?[^\s'\"]*")


def redact(text: str) -> str:
    """Drop query strings (signed-URL tokens) from text bound for logs or the API."""
    return URL_QUERY_RE.sub("?…", text)


def _last_step(run_dir: Path) -> int:
    """The last step trained, from progress.json (the report's log ends at the last evaluation)."""
    step = (_read_json(run_dir / "progress.json") or {}).get("step")
    return step if isinstance(step, int) and not isinstance(step, bool) and step > 0 else 0

def _read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def run_job(job: dict) -> dict:
    """Run one job end to end. Never raises: failures are reported to /worker/done."""
    t0 = time.time()
    run_id, token = str(job.get("run_id") or ""), str(job.get("job_token") or "")
    base = os.environ.get("DISTILL_API_URL") or job.get("api_url") or ""
    if not ID_RE.match(run_id) or not token or not base:
        return dict(ok=False, error="job needs run_id, job_token and an API URL")
    api = Api(base, run_id, token)
    try:
        start = api.post("/worker/start", {}, tries=3)
    except Exception as e:  # bad or used token, or the API is down: nothing to report to
        return dict(ok=False, error=f"start failed: {e}")

    scratch = Path(os.environ.get("DISTILL_SCRATCH") or tempfile.gettempdir())
    scratch.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"job-{run_id}-", dir=scratch))
    cache = Path(os.environ.get("DISTILL_CACHE") or scratch / "distill-cache")
    result = dict(ok=False, stopped=False, timed_out=False, best_val_esr=None, steps_done=0,
                  files=[], seconds={})
    log_path = work / "train.log"
    try:
        try:
            recipe = fetch_inputs(start, work)
        except urllib.error.URLError as e:
            raise JobError("Could not download the job's files.") from e
        result["seconds"]["download"] = round(time.time() - t0, 1)
        cache.mkdir(parents=True, exist_ok=True)
        prune_cache(cache)
        recipe["cache_dir"] = str(cache)
        rp = work / "recipe.json"
        rp.write_text(json.dumps(recipe, indent=2))
        runs = work / "runs"
        run_dir = runs / recipe["name"]
        limit = time_limit(recipe["steps"], len(recipe["teachers"]), recipe.get("student", "standard"))

        env = dict(os.environ, DISTILL_WORKER="1")
        env.setdefault("DISTILL_RENDER_TIMEOUT", str(int(limit / 2)))
        env.setdefault("DISTILL_RENDER_MEMORY_MB", "8192")
        relay = Relay(api, run_dir)
        with open(log_path, "w") as log:
            # Its own process group, so the teacher renderers it starts go with it if it crashes
            # or is killed (they would otherwise keep the CPU busy into the next job).
            proc = subprocess.Popen([sys.executable, "-u", "-m", "distill", "train", str(rp), "--out", str(runs)],
                                    cwd=HERE.parent, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            relay.start()
            t_train = time.time()
            killed = False
            try:
                while proc.poll() is None:
                    elapsed = time.time() - t_train
                    if elapsed > limit and not result["timed_out"]:
                        print(f"Time limit ({limit:.0f} s) reached; stopping with the best model.", flush=True)
                        result["timed_out"] = True
                        relay.request_stop()
                    if elapsed > limit + GRACE:
                        killed = True
                        break
                    time.sleep(1)
            finally:
                _kill_group(proc)
            proc.wait()
            relay.finished.set()
            relay.join(timeout=TIMEOUT + 5)
        result["seconds"]["train"] = round(time.time() - t_train, 1)
        if killed:
            raise JobError("The run went over its time limit and was ended.")
        if proc.returncode != 0:
            raise JobError(_failure_message(log_path))

        report = _read_json(run_dir / "report.json") or {}
        log = report.get("log") or []
        result.update(best_val_esr=report.get("best_mean_val_esr"),
                      steps_done=max(log[-1]["step"] if log else 0, _last_step(run_dir)),
                      stopped=relay.stop_requested and not result["timed_out"])
        files = sorted({p for pat in OUTPUTS for p in run_dir.glob(pat)})
        if not any(p.suffix == ".nam" for p in files):
            raise JobError("Training finished without a model file.")
        t_up = time.time()
        reply = api.post("/worker/uploads", dict(files=[dict(name=p.name, size=p.stat().st_size) for p in files]),
                         tries=3)
        urls = reply.get("uploads") or {}
        for p in files:
            if p.name not in urls:
                raise RuntimeError(f"no upload link for {p.name}")
        each(lambda p: upload(urls[p.name], p), files, workers=4)
        result["files"] = [p.name for p in files]
        result["seconds"]["upload"] = round(time.time() - t_up, 1)
        result["ok"] = True
    except JobError as e:
        result["error"] = str(e)
    except Exception as e:  # our bug or the platform's; keep the detail for the logs
        detail = redact(repr(e))  # an error that quotes a signed URL must not leak its token
        print(f"job {run_id} failed: {detail}", flush=True)
        result["error"] = "Something went wrong on our side."
        result["internal_error"] = detail[:500]
    finally:
        result["seconds"]["total"] = round(time.time() - t0, 1)
        result["log_tail"] = _tail(log_path, 40)
        try:
            api.post("/worker/done", result, tries=5)
        except Exception as e:
            print(f"done post failed for {run_id}: {e}", flush=True)
            result["done_post_failed"] = str(e)
        if os.environ.get("DISTILL_KEEP_WORK") != "1":
            shutil.rmtree(work, ignore_errors=True)
    result.pop("log_tail", None)
    return result


def _tail(p: Path, n: int) -> str:
    try:
        return "\n".join(p.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def _kill_group(proc: subprocess.Popen) -> None:
    """End the train process if it is still running, and anything it left in its group."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass  # the group is already empty


def _failure_message(log_path: Path) -> str:
    """The user-facing reason a training run failed: the last error line if it is ours."""
    for line in reversed(_tail(log_path, 20).splitlines()):
        if line.startswith(("ValueError: ", "FileNotFoundError: ")):
            return line.split(": ", 1)[1][:300]
        if line.startswith("RuntimeError: render"):
            return "One of the models could not be played back. Check that it loads in NAM."
    return "Training failed."


def handler(event: dict) -> dict:
    return run_job(event.get("input") or {})


def main(a) -> None:
    if a.once:
        print(json.dumps(run_job(json.loads(Path(a.once).read_text())), indent=2))
        return
    import runpod  # only in the worker image
    runpod.serverless.start({"handler": handler})
