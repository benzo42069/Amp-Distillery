"""M3 routes: uploads, runs, the worker protocol, local file links and the hosted dashboard.

The browser routes have the same shapes as the local dashboard (distill/dashboard.py), so the
same app.js and monitor.js run here with a few HOSTED-only changes:

  GET  /api/library                 the user's uploaded models, as dashboard library rows
  GET  /api/library-folder          {folder: ""} (there is no folder on the hosted site)
  GET  /api/signals                 the bundled sweep and the user's uploaded DIs
  GET  /api/uploads                 every upload, both kinds
  POST /api/uploads                 multipart: file, kind=teacher|di
  DELETE /api/uploads/{id}
  POST /api/train                   queue a run (holds its credits)
  GET  /api/runs                    {runs, running}
  GET  /api/runs/{name}             {summary, recipe, report, progress, files, urls, log}
  GET  /api/runs/{name}/snapshots   {snaps, target?, live?}  (live frames newer than ?live_after=)
  POST /api/stop                    {run}: cancel a queued run, or stop a running one and keep the best

  POST /worker/start|progress|uploads|done   Bearer job token (distill/worker.py)
  GET|PUT /_storage/{bucket}/{path}           signed links, local storage only
  GET  /app, /app.html, /monitor              the dashboard pages, with hosted-boot.js
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import threading
import uuid
from pathlib import Path

from fastapi import Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from distill import teachers as T
from distill import validate as V

from . import credits as C
from .assets import PAGE_HEADERS, stamp
from . import ops as O
from . import runs as R
from .auth import User
from .ratelimit import browser_id, client_ip
from .storage import LocalStorage

STATIC = Path(__file__).resolve().parent.parent / "distill" / "static"
QUOTA_BYTES = 200 * 1024 * 1024
MAX_UPLOADS = 300
UPLOAD_LIMIT = {"teacher": V.MAX_NAM_BYTES, "di": V.MAX_DI_BYTES, "cab": V.MAX_CAB_BYTES}
MAX_WORKER_BODY = 4 * 1024 * 1024
MAX_PUT_BYTES = 60 * 1024 * 1024
# No inline script (the CSP allows none): hosted-boot.js sets window.DISTILL_HOSTED itself.
BOOT = '<link rel="stylesheet" href="/site.css">\n<script src="/hosted-boot.js"></script>\n'


def _err(msg: str, code: int) -> JSONResponse:
    return JSONResponse({"error": msg, "detail": msg}, status_code=code)


def _page(name: str, before: str) -> str:
    html = (STATIC / name).read_text()
    i = html.index(before)
    return html[:i] + BOOT + html[i:]


MAX_UPLOAD_REQUEST = max(UPLOAD_LIMIT.values()) + 1024 * 1024  # the file plus form overhead
# Checking a file parses it in memory (a 5 MB .nam becomes far more as Python objects), so only
# this many are checked and stored at once; the rest wait briefly, then get "busy, try again".
UPLOAD_SLOTS = threading.BoundedSemaphore(2)
UPLOAD_WAIT_S = 20


def register(app, s, current_user) -> None:
    db, storage = s.db, s.storage

    @app.middleware("http")
    async def cap_upload_size(request: Request, call_next):
        # Starlette spools the whole multipart body to disk before the handler sees it, so the
        # size has to be refused here, from Content-Length. Browsers always send it for FormData.
        if request.method == "POST" and request.url.path == "/api/uploads":
            try:
                length = int(request.headers.get("content-length", ""))
            except ValueError:
                return JSONResponse({"detail": "Upload size unknown."}, status_code=411)
            if length > MAX_UPLOAD_REQUEST:
                return JSONResponse({"detail": "That file is too large."}, status_code=413)
        return await call_next(request)

    @app.exception_handler(R.NotFound)
    async def not_found(_, e):
        return _err("Not found.", 404)

    @app.exception_handler(R.Conflict)
    async def conflict(_, e):
        return _err(str(e), 409)

    # ---------- uploads ----------

    def library_rows(uid: str, kind: str) -> list[dict]:
        rows = db.all("select id, name, size, info, duration_s, created_at from uploads "
                      "where user_id = %s and kind = %s and validated order by name", (uid, kind))
        out = []
        for r in rows:
            row = dict(r["info"] or {})
            row.update(path=str(r["id"]), id=str(r["id"]), pack="Your uploads", file=Path(r["name"]).stem,
                       upload_name=r["name"], size=r["size"], duration_s=r["duration_s"])
            out.append(row)
        return out

    @app.get("/api/library")
    def library(user: User = Depends(current_user)):
        return library_rows(user.id, "teacher")

    @app.get("/api/library-folder")
    def library_folder(user: User = Depends(current_user)):
        return dict(folder="", exists=False)

    @app.get("/api/signals")
    def signals(user: User = Depends(current_user)):
        return dict(default="T3K-sweep-v3.wav", bundled=[], uploads=library_rows(user.id, "di"))

    @app.get("/api/uploads")
    def list_uploads(user: User = Depends(current_user)):
        used = db.one("select storage_bytes from profiles where user_id = %s", (user.id,))
        return dict(teachers=library_rows(user.id, "teacher"), dis=library_rows(user.id, "di"),
                    cabs=library_rows(user.id, "cab"), used_bytes=used["storage_bytes"] if used else 0, quota_bytes=QUOTA_BYTES)

    @app.get("/api/cabs")
    def cabs(user: User = Depends(current_user)):
        """The cabs the Listen section offers: the stock ones, then the user's own."""
        return dict(stock=[dict(name=n, url=f"/api/cabs/stock/{f}") for f, n in V.STOCK_CABS],
                    uploads=[dict(id=r["id"], name=r["file"], url=f"/api/cabs/{r['id']}")
                             for r in library_rows(user.id, "cab")])

    @app.get("/api/cabs/stock/{name}")
    def stock_cab(name: str, user: User = Depends(current_user)):
        """A stock cab, to signed-in users only, for playing (no download name, not cached publicly)."""
        if name not in {f for f, _ in V.STOCK_CABS}:
            raise R.NotFound(name)
        return Response((V.STOCK_CAB_DIR / name).read_bytes(), media_type="audio/wav",
                        headers={"Cache-Control": "private, max-age=3600", "Content-Disposition": "inline"})

    @app.get("/api/cabs/{upload_id}")
    def cab_file(upload_id: str, user: User = Depends(current_user)):
        """One of the user's cab IRs, from our own origin (the page decodes it to play through)."""
        try:
            uuid.UUID(upload_id)
        except ValueError:
            raise R.NotFound(upload_id) from None
        row = db.one("select storage_path from uploads where id = %s and user_id = %s and kind = 'cab' "
                     "and validated", (upload_id, user.id))
        if row is None:
            raise R.NotFound(upload_id)
        return Response(storage.get("uploads", row["storage_path"]), media_type="audio/wav",
                        headers={"Cache-Control": "private, max-age=3600"})

    @app.post("/api/uploads")
    def add_upload(request: Request, file: UploadFile = File(...), kind: str = Form(...),
                   user: User = Depends(current_user)):
        s.limit("upload", user.id)
        if kind not in UPLOAD_LIMIT:
            raise ValueError("kind must be 'teacher', 'di' or 'cab'")
        name = Path(file.filename or "").name.strip()
        ext = ".nam" if kind == "teacher" else ".wav"
        if not name.lower().endswith(ext) or not 1 <= len(name) <= 200:
            raise ValueError(f"Choose a {ext} file.")
        limit = UPLOAD_LIMIT[kind]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / f"upload{ext}"
            h, n = hashlib.sha256(), 0
            with open(p, "wb") as f:
                while chunk := file.file.read(1 << 20):
                    n += len(chunk)
                    if n > limit:
                        raise ValueError(f"{name} is larger than {limit // (1024 * 1024)} MB.")
                    h.update(chunk)
                    f.write(chunk)
            if n == 0:
                raise ValueError(f"{name} is empty.")
            if not UPLOAD_SLOTS.acquire(timeout=UPLOAD_WAIT_S):
                raise HTTPException(503, "We're busy checking other uploads. Try again in a moment.")
            try:
                return _store_upload(user, kind, name, ext, p, h.hexdigest(), n, client_ip(request), browser_id(request))
            finally:
                UPLOAD_SLOTS.release()

    def _store_upload(user: User, kind: str, name: str, ext: str, p: Path, sha: str, n: int, ip: str,
                      browser: str | None = None) -> dict:
        """Check the file at p, record it and store it. Runs holding an UPLOAD_SLOTS slot."""
        info, duration = {}, None
        try:
            if kind == "teacher":
                V.check_nam(p)
                info = {k: v for k, v in T.describe(p).items() if k != "path"}
            elif kind == "cab":
                duration = V.check_cab(p)
            else:
                V.check_di(p)
                duration = _wav_seconds(p)
        except ValueError as e:
            raise ValueError(str(e).replace(p.name, name)) from None
        except Exception:
            raise ValueError(f"{name} could not be read.") from None
        C.ensure_profile(db, user.id, user.email, ip, browser)
        upload_id = str(uuid.uuid4())
        path = f"{user.id}/{upload_id}{ext}"
        stale_path = None
        with db.tx() as c:
            prof = C.lock_profile(c, user.id)
            same = c.execute("select id, name, validated, size, storage_path, created_at < now() - interval '10 minutes' as stale "
                             "from uploads where user_id = %s and kind = %s and sha256 = %s",
                             (user.id, kind, sha)).fetchone()
            if same and same["validated"]:
                return dict(ok=True, id=str(same["id"]), duplicate=True, existing_name=same["name"])
            if same and not same["stale"]:
                raise ValueError(f"{name} is already being uploaded.")
            if same:  # left over from an upload that never finished
                c.execute("delete from uploads where id = %s", (same["id"],))
                stale_path = same["storage_path"]
                prof["storage_bytes"] = max(0, prof["storage_bytes"] - same["size"])
                c.execute("update profiles set storage_bytes = %s where user_id = %s",
                          (prof["storage_bytes"], user.id))
            count = c.execute("select count(*) as n from uploads where user_id = %s", (user.id,)).fetchone()["n"]
            if count >= MAX_UPLOADS:
                raise ValueError(f"You can keep up to {MAX_UPLOADS} files. Delete some first.")
            if prof["storage_bytes"] + n > QUOTA_BYTES:
                raise ValueError(f"That would go over your {QUOTA_BYTES // (1024 * 1024)} MB of storage. "
                                 "Delete some uploads first.")
            c.execute("insert into uploads (id, user_id, kind, name, sha256, size, storage_path, validated, "
                      "duration_s, info) values (%s, %s, %s, %s, %s, %s, %s, false, %s, %s)",
                      (upload_id, user.id, kind, name, sha, n, path, duration, json.dumps(info)))
            c.execute("update profiles set storage_bytes = storage_bytes + %s where user_id = %s", (n, user.id))
        if stale_path:
            O.delete_or_queue(db, storage, "uploads", [stale_path], f"replaced upload {same['id']}")
        try:
            storage.put("uploads", path, p,
                        "application/json" if kind == "teacher" else "audio/wav")
        except Exception:
            _drop_upload(upload_id, user.id)
            # The put may have stored the file before failing (a timeout on the reply, say).
            O.delete_or_queue(db, storage, "uploads", [path], f"failed upload {upload_id}")
            raise HTTPException(503, "Storage is unavailable right now. Try again.") from None
        if not db.one("update uploads set validated = true where id = %s returning id", (upload_id,)):
            # The put took so long that a retry of the same file replaced this row meanwhile.
            O.delete_or_queue(db, storage, "uploads", [path], f"superseded upload {upload_id}")
            raise HTTPException(503, "That upload took too long. Try again.")
        return dict(ok=True, id=upload_id, duplicate=False)

    def _drop_upload(upload_id: str, uid: str, check_busy: bool = False) -> dict | None:
        with db.tx() as c:
            try:
                C.lock_profile(c, uid)
            except LookupError:  # no profile yet, so no uploads either
                return None
            if check_busy:
                # Under the profile lock, so a run can't be queued on the file between check and delete.
                busy = c.execute(
                    "select name from runs where user_id = %s and status = any(%s) and (recipe->>'input' = %s or "
                    "recipe->>'validation_input' = %s or recipe->'teachers' @> %s::jsonb) limit 1",
                    (uid, ["queued", *R.ACTIVE], upload_id, upload_id,
                     json.dumps([{"file": upload_id}]))).fetchone()
                if busy:
                    raise R.Conflict(f"“{busy['name']}” is using this file. Delete it after that run ends.")
            row = c.execute("delete from uploads where id = %s and user_id = %s returning size, storage_path",
                            (upload_id, uid)).fetchone()
            if row:
                c.execute("update profiles set storage_bytes = greatest(storage_bytes - %s, 0) where user_id = %s",
                          (row["size"], uid))
            return row

    @app.delete("/api/uploads/{upload_id}")
    def delete_upload(upload_id: str, user: User = Depends(current_user)):
        try:
            uuid.UUID(upload_id)
        except ValueError:
            raise R.NotFound(upload_id) from None
        row = _drop_upload(upload_id, user.id, check_busy=True)
        if row is None:
            raise R.NotFound(upload_id)
        O.delete_or_queue(db, storage, "uploads", [row["storage_path"]], f"deleted upload {upload_id}")
        return dict(ok=True)

    # ---------- runs ----------

    @app.post("/api/train")
    def train(body: dict, request: Request, user: User = Depends(current_user)):
        s.limit("train", user.id)
        C.ensure_profile(db, user.id, user.email, client_ip(request), browser_id(request))
        out = R.submit(db, user.id, body, s.settings.runpod_timeout_s, s.settings.step_choices)
        s.kick()
        return out

    @app.get("/api/runs")
    def runs(user: User = Depends(current_user)):
        return R.list_runs(db, user.id)

    @app.get("/api/runs/{name}/snapshots")
    def run_snapshots(name: str, after: int = -1, live_after: int | None = None, user: User = Depends(current_user)):
        return R.snapshots(db, user.id, name, after, live_after)

    @app.get("/api/runs/{name}")
    def run_detail(name: str, user: User = Depends(current_user)):
        return R.detail(db, storage, user.id, name)

    @app.post("/api/stop")
    def stop(body: dict, user: User = Depends(current_user)):
        out = R.stop(db, user.id, str(body.get("run") or ""))
        s.kick()
        return out

    @app.post("/api/export")
    def export(user: User = Depends(current_user)):
        raise ValueError("Morph blends aren't available on the hosted site yet.")

    # ---------- worker protocol ----------

    async def worker_body(request: Request) -> tuple[str, str, dict]:
        h = request.headers.get("authorization", "")
        if not h.lower().startswith("bearer "):
            raise HTTPException(401, "job token needed")
        # Check the token names a live run before reading the body, so a made-up token can't make
        # us buffer and parse megabytes (S2). The full check, against the run id, follows.
        if not await run_in_threadpool(R.live_token, db, h[7:].strip()):
            raise HTTPException(403, "unknown run or token")
        raw = await request.body()
        if len(raw) > MAX_WORKER_BODY:
            raise HTTPException(413, "too large")
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            raise HTTPException(400, "bad json") from None
        if not isinstance(body, dict):
            raise HTTPException(400, "bad json")
        return str(body.get("run_id") or ""), h[7:].strip(), body

    def worker_call(fn):
        try:
            return fn()
        except PermissionError:
            return _err("unknown run or token", 403)

    @app.post("/worker/start")
    async def w_start(request: Request):
        run_id, token, _ = await worker_body(request)
        return worker_call(lambda: R.worker_start(db, storage, run_id, token))

    @app.post("/worker/progress")
    async def w_progress(request: Request):
        run_id, token, body = await worker_body(request)
        return worker_call(lambda: R.worker_progress(db, run_id, token, body))

    @app.post("/worker/uploads")
    async def w_uploads(request: Request):
        run_id, token, body = await worker_body(request)
        return worker_call(lambda: R.worker_uploads(db, storage, run_id, token, body))

    @app.post("/worker/done")
    async def w_done(request: Request):
        run_id, token, body = await worker_body(request)
        out = worker_call(lambda: R.worker_done(db, storage, run_id, token, body))
        s.kick()
        return out

    # ---------- local storage links ----------

    if isinstance(storage, LocalStorage):
        @app.get("/_storage/{bucket}/{path:path}")
        def storage_get(bucket: str, path: str, exp: int, sig: str, download: str | None = None):
            try:
                f = storage.verify("GET", bucket, path, exp, sig)
            except (PermissionError, ValueError):
                return _err("link expired or invalid", 403)
            if not f.is_file():
                return _err("Not found.", 404)
            # Like Supabase's: the page plays previews through Web Audio, which needs CORS.
            cors = {"Access-Control-Allow-Origin": "*"}
            return FileResponse(f, filename=download, content_disposition_type="attachment", headers=cors) \
                if download else FileResponse(f, headers=cors)

        @app.put("/_storage/{bucket}/{path:path}")
        async def storage_put(bucket: str, path: str, exp: int, sig: str, request: Request):
            try:
                storage.verify("PUT", bucket, path, exp, sig)
            except (PermissionError, ValueError):
                return _err("link expired or invalid", 403)
            data = bytearray()
            async for chunk in request.stream():
                data += chunk
                if len(data) > MAX_PUT_BYTES:
                    return _err("too large", 413)
            storage.put(bucket, path, bytes(data))
            return dict(ok=True)

    # ---------- the hosted dashboard ----------

    pages = {"index": None, "monitor": None}

    def page(key):
        if pages[key] is None:
            pages[key] = stamp(_page("index.html", '<script src="/static/app.js">') if key == "index"
                               else _page("monitor.html", '<script type="module" src="/static/monitor.js">'),
                               s.asset_version)
        return HTMLResponse(pages[key], headers=PAGE_HEADERS)

    @app.get("/app")
    @app.get("/app.html")
    def app_page():
        return page("index")

    @app.get("/monitor")
    def monitor_page():
        return page("monitor")


def _wav_seconds(p: Path) -> float | None:
    """Length of a WAV that already passed check_di (any sample format, unlike the wave module)."""
    import struct
    try:
        with open(p, "rb") as f:
            f.seek(12)
            rate = align = None
            while len(h := f.read(8)) == 8:
                cid, n = h[:4], struct.unpack("<I", h[4:])[0]
                if cid == b"fmt ":
                    fmt = f.read(16)
                    _, _, rate, _, align, _ = struct.unpack("<HHIIHH", fmt)
                    f.seek(n - 16 + (n & 1), 1)
                elif cid == b"data":
                    n = min(n, p.stat().st_size - f.tell())
                    return n / align / rate if rate and align else None
                else:
                    f.seek(n + (n & 1), 1)
    except (OSError, struct.error):
        pass
    return None


class Loops:
    """The dispatcher and watchdog, in one background thread. kick() wakes the dispatcher."""

    def __init__(self, s, dispatch_every: float = 5.0, watchdog_every: float = 30.0):
        self.s, self.dispatch_every, self.watchdog_every = s, dispatch_every, watchdog_every
        self.wake, self.stopping = threading.Event(), threading.Event()
        self.thread: threading.Thread | None = None
        self.last_beat: float | None = None  # time.monotonic() of the last loop pass, for /healthz
        self.sweep_every = 3600.0

    def kick(self) -> None:
        self.wake.set()

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, daemon=True, name="dispatcher")
        self.thread.start()

    def stop(self) -> None:
        self.stopping.set()
        self.wake.set()

    def _sweep(self) -> None:
        from . import ops as O
        try:
            n, m = O.sweep_outputs(self.s.db, self.s.storage), O.sweep_orphans(self.s.db, self.s.storage)
            k = O.sweep_pending_deletes(self.s.db, self.s.storage)
            if n or m or k:
                print(f"sweep: {n} runs' outputs removed, {m} unfinished uploads removed, "
                      f"{k} retried deletes done", flush=True)
        except Exception as e:
            print(f"ALERT sweep failed: {e!r}", flush=True)

    def _run(self) -> None:
        import time

        last_watch = last_sweep = 0.0
        sweeper = None
        while not self.stopping.is_set():
            self.last_beat = time.monotonic()
            try:
                if time.monotonic() - last_sweep > self.sweep_every and not (sweeper and sweeper.is_alive()):
                    # In its own thread: slow storage deletes mustn't hold up dispatch or the heartbeat.
                    last_sweep = time.monotonic()
                    sweeper = threading.Thread(target=self._sweep, daemon=True, name="sweeper")
                    sweeper.start()
                if time.monotonic() - last_watch > self.watchdog_every:
                    for line in R.watchdog_once(self.s.db, self.s.gpu, self.s.storage):
                        print(f"watchdog: {line}", flush=True)
                    last_watch = time.monotonic()
                for _ in range(20):
                    if R.dispatch_once(self.s.db, self.s.gpu, self.s.settings.max_in_flight,
                                       self.s.settings.max_daily_steps) is None:
                        break
            except Exception as e:  # keep the loop alive through a database blip
                print(f"dispatcher error: {e!r}", flush=True)
            self.wake.wait(self.dispatch_every)
            self.wake.clear()
