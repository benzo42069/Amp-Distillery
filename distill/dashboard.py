"""Local dashboard: pick models, set a blend, press Train, listen, download the .nam.

    python -m distill dashboard            # opens http://127.0.0.1:8770

Standard library only. Binds to this computer (127.0.0.1) and runs one training job
at a time as a child process (`python -m distill train`), so the page stays responsive
and a training crash cannot take the dashboard down.
"""
from __future__ import annotations

import json
import mimetypes
import os
import subprocess
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import teachers as T
from . import validate as V

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
SIGNALS = HERE / "signals"
RUNS = T.REPO / "runs"
NAME_RE, LABEL_RE, N_BANDS = V.NAME_RE, V.LABEL_RE, V.N_BANDS


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.job: dict | None = None  # {name, proc, started}
        self.library: list[dict] | None = None

    def library_rows(self):
        if self.library is None:
            rows = T.catalog()
            for r in rows:
                r["pack"] = Path(r["path"]).parts[0] if len(Path(r["path"]).parts) > 1 else "(loose files)"
                r["file"] = Path(r["path"]).stem
            self.library = rows
        return self.library

    def running(self) -> str | None:
        with self.lock:
            if self.job and self.job["proc"].poll() is None:
                return self.job["name"]
            return None


STATE = State()


def run_dir(name: str) -> Path:
    if not NAME_RE.match(name or ""):
        raise ValueError("bad run name")
    d = (RUNS / name).resolve()
    if d.parent != RUNS.resolve():
        raise ValueError("bad run name")
    return d


def _read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def run_summary(d: Path) -> dict:
    progress = _read_json(d / "progress.json") or {}
    report = _read_json(d / "report.json") or {}
    recipe = _read_json(d / "recipe.json") or {}
    live = STATE.running() == d.name
    phase = progress.get("phase", "unknown")
    if not live and phase not in ("done",):
        phase = "stopped" if phase != "unknown" else phase
        if (d / "train.log").exists() and "Traceback" in _tail(d / "train.log", 4000):
            phase = "failed"
    return dict(name=d.name, phase=phase, live=live, mode=recipe.get("mode"),
                teachers=[t.get("label") for t in recipe.get("teachers", [])],
                best=report.get("best_mean_val_esr", progress.get("best")),
                modified=max((p.stat().st_mtime for p in d.iterdir()), default=d.stat().st_mtime))


def _tail(p: Path, n: int) -> str:
    try:
        with open(p, "rb") as f:
            f.seek(max(0, p.stat().st_size - n))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def list_runs() -> list[dict]:
    if not RUNS.exists():
        return []
    out = [run_summary(d) for d in RUNS.iterdir() if d.is_dir() and not d.name.startswith("_")]
    return sorted(out, key=lambda r: -r["modified"])


def run_detail(name: str) -> dict:
    d = run_dir(name)
    if not d.is_dir():
        raise FileNotFoundError(name)
    files = sorted(p.name for p in d.iterdir() if p.suffix in (".nam", ".wav"))
    return dict(summary=run_summary(d), recipe=_read_json(d / "recipe.json"),
                report=_read_json(d / "report.json"), progress=_read_json(d / "progress.json"),
                files=files, log=_tail(d / "train.log", 6000))


MAX_SNAPSHOTS = 80


_SNAP_CACHE: dict = {}  # path -> (mtime_ns, size, parsed snapshots)


def snapshots(name: str, after: int, live_after: int | None = None) -> dict:
    """Waveform snapshots for the monitor. after=-1 also returns the target excerpt; live_after
    adds the live frames (light readings between snapshots) newer than that step.

    The monitor polls every second; the file is only re-read and re-parsed when it changed."""
    d = run_dir(name)
    out = dict(snaps=[])
    if after < 0:
        out["target"] = _read_json(d / "snapshot-target.json")
    if live_after is not None:
        live = _read_json(d / "live.json")
        out["live"] = [f for f in live if isinstance(f, dict) and f.get("step", -1) > live_after] if isinstance(live, list) else []
    p = d / "snapshots.jsonl"
    try:
        st = p.stat()
    except OSError:
        return out
    key = (st.st_mtime_ns, st.st_size)
    cached = _SNAP_CACHE.get(p)
    if cached is None or cached[0] != key:
        parsed = []
        for line in p.read_text().splitlines()[-MAX_SNAPSHOTS:]:
            try:
                parsed.append(json.loads(line))
            except ValueError:
                continue  # a line still being written
        _SNAP_CACHE[p] = cached = (key, parsed)
    out["snaps"] = [s for s in cached[1] if s["step"] > after]
    return out


def start_training(body: dict) -> dict:
    name = (body.get("name") or "").strip()
    d = run_dir(name)
    if STATE.running():
        raise ValueError(f"'{STATE.running()}' is still training. Stop it or wait for it to finish.")
    if d.exists():
        raise ValueError(f"A run called '{name}' already exists. Pick another name.")
    known = {r["path"] for r in STATE.library_rows()}

    def teacher_path(t):
        if t.get("path") not in known:
            raise ValueError(f"Unknown model: {t.get('path')}")
        return t["path"]

    def input_path(key, v):
        p = Path(v).expanduser()
        if not p.is_file():
            raise ValueError(f"File not found: {v}")
        return str(p.resolve())

    recipe = V.build_recipe(body, teacher_path, input_path)
    d.mkdir(parents=True)
    rp = d / "recipe.json"
    rp.write_text(json.dumps(recipe, indent=2))
    log = open(d / "train.log", "w")
    proc = subprocess.Popen([sys.executable, "-u", "-m", "distill", "train", str(rp), "--out", str(RUNS)],
                            cwd=T.REPO, stdout=log, stderr=subprocess.STDOUT)
    with STATE.lock:
        STATE.job = dict(name=name, proc=proc, started=time.time())
    return dict(ok=True, name=name)


def stop_training(name: str, force: bool) -> dict:
    d = run_dir(name)
    with STATE.lock:
        job = STATE.job
    if not job or job["name"] != name or job["proc"].poll() is not None:
        raise ValueError("That run is not training.")
    if force:
        job["proc"].terminate()
    else:
        (d / "STOP").touch()
    return dict(ok=True)


def export_blend(body: dict) -> dict:
    name = body.get("run", "")
    d = run_dir(name)
    out_name = (body.get("name") or "").strip()
    if not LABEL_RE.match(out_name):
        raise ValueError("Give the blend a short name (letters, numbers, - _ .).")
    if (d / f"{out_name}.nam").exists():
        raise ValueError(f"{out_name}.nam already exists in this run.")
    weights = body.get("weights") or {}
    args = [f"{k}={float(v)}" for k, v in weights.items() if LABEL_RE.match(k)]
    if not args or sum(float(v) for v in weights.values()) <= 0:
        raise ValueError("Set at least one slider above zero.")
    r = subprocess.run([sys.executable, "-m", "distill", "export", str(d), "--blend", *args, "--name", out_name],
                       cwd=T.REPO, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise ValueError((r.stderr or r.stdout).strip().splitlines()[-1])
    return dict(ok=True, file=f"{out_name}.nam")


def reveal(name: str) -> dict:
    d = run_dir(name)
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(d)])
        return dict(ok=True)
    return dict(ok=False, path=str(d))


def signals() -> dict:
    files = sorted(p.name for p in SIGNALS.glob("*.wav")) if SIGNALS.exists() else []
    return dict(default=str(SIGNALS / "T3K-sweep-v3.wav"), bundled=[str(SIGNALS / f) for f in files])


class Handler(BaseHTTPRequestHandler):
    server_version = "distill"

    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    def _host_ok(self) -> bool:
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _send(self, code, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _error(self, msg, code=400):
        self._json(dict(error=str(msg)), code)

    def do_GET(self):
        if not self._host_ok():
            return self._error("forbidden", 403)
        path = unquote(urlparse(self.path).path)
        try:
            if path in ("/", "/index.html", "/app", "/app.html"):
                return self._static("index.html")
            if path.startswith("/static/"):
                return self._static(path[len("/static/"):])
            if path == "/api/library":
                return self._json(STATE.library_rows())
            if path == "/api/library-folder":
                return self._json(dict(folder=str(T.LIBRARY), exists=T.LIBRARY.is_dir()))
            if path == "/api/signals":
                return self._json(signals())
            if path == "/api/cabs":
                return self._json(dict(stock=[dict(name=n, url=f"/api/cabs/stock/{f}") for f, n in V.STOCK_CABS],
                                       uploads=[]))
            if path.startswith("/api/cabs/stock/"):
                name = path[len("/api/cabs/stock/"):]
                if name not in {f for f, _ in V.STOCK_CABS}:
                    return self._error("not found", 404)
                return self._send(200, (V.STOCK_CAB_DIR / name).read_bytes(), "audio/wav")
            if path == "/api/runs":
                return self._json(dict(runs=list_runs(), running=STATE.running()))
            if path == "/monitor":
                return self._static("monitor.html")
            if path.startswith("/api/runs/") and path.endswith("/snapshots"):
                q = parse_qs(urlparse(self.path).query)
                after = int((q.get("after") or ["-1"])[0])
                live_after = int(q["live_after"][0]) if q.get("live_after") else None
                return self._json(snapshots(path[len("/api/runs/"):-len("/snapshots")], after, live_after))
            if path.startswith("/api/runs/"):
                return self._json(run_detail(path[len("/api/runs/"):]))
            if path.startswith("/files/"):
                run, _, fname = path[len("/files/"):].partition("/")
                return self._file(run, fname)
            self._error("not found", 404)
        except FileNotFoundError:
            self._error("not found", 404)
        except ValueError as e:
            self._error(e)

    def do_POST(self):
        if not self._host_ok() or self.headers.get("X-Distill") != "1":
            return self._error("forbidden", 403)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(min(n, 1 << 20)) or b"{}")
            path = urlparse(self.path).path
            if path == "/api/train":
                return self._json(start_training(body))
            if path == "/api/stop":
                return self._json(stop_training(body.get("run", ""), bool(body.get("force"))))
            if path == "/api/export":
                return self._json(export_blend(body))
            if path == "/api/reveal":
                return self._json(reveal(body.get("run", "")))
            self._error("not found", 404)
        except (ValueError, KeyError, TypeError) as e:
            self._error(e)
        except subprocess.TimeoutExpired:
            self._error("export took too long")

    def _static(self, rel):
        p = (STATIC / rel).resolve()
        if not p.is_relative_to(STATIC.resolve()) or not p.is_file():
            return self._error("not found", 404)
        types = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
                 ".html": "text/html; charset=utf-8", ".svg": "image/svg+xml", ".woff2": "font/woff2"}
        ctype = types.get(p.suffix) or mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        self._send(200, p.read_bytes(), ctype)

    def _file(self, run, fname):
        d = run_dir(run)
        p = (d / fname).resolve()
        if p.parent != d or p.suffix not in (".wav", ".nam") or not p.is_file():
            return self._error("not found", 404)
        if p.suffix == ".nam":
            return self._send(200, p.read_bytes(), "application/octet-stream",
                              {"Content-Disposition": f'attachment; filename="{p.name}"'})
        self._send_audio(p.read_bytes())

    def _send_audio(self, body: bytes):
        """WAVs with byte ranges, so the browser can seek a preview it hasn't loaded yet (the
        seek bar, and switching rows mid-play in the Listen section)."""
        rng = self.headers.get("Range") or ""
        a, _, b = rng.removeprefix("bytes=").partition("-") if rng.startswith("bytes=") and "," not in rng else ("", "", "")
        if not a.isdigit() or (b and not b.isdigit()):  # no range, or one we don't handle: the whole file
            return self._send(200, body, "audio/wav", {"Accept-Ranges": "bytes"})
        start, end = int(a), min(int(b) if b else len(body) - 1, len(body) - 1)
        if start > end:
            return self._send(416, b"", "audio/wav", {"Content-Range": f"bytes */{len(body)}"})
        self._send(206, body[start:end + 1], "audio/wav",
                   {"Accept-Ranges": "bytes", "Content-Range": f"bytes {start}-{end}/{len(body)}"})


def serve(port: int = 8770, open_browser: bool = True) -> None:
    RUNS.mkdir(exist_ok=True)
    print("Loading the model library...", flush=True)
    STATE.library_rows()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"Distill dashboard: {url}   (Ctrl+C to quit)", flush=True)
    if open_browser and not os.environ.get("DISTILL_NO_BROWSER"):
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if STATE.running():
            print("Note: a training run is still going in the background.", flush=True)
