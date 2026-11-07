"""A stand-in for the Amp Distillery API's worker endpoints, for local tests.

It plays both the API and storage: signed links point back at this server. One run per
token; the token works for one /worker/start only, like the real one.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote


class FakeApi:
    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.runs: dict[str, dict] = {}  # run_id -> state
        self.files: dict[str, Path] = {}  # upload id -> local file
        self.lock = threading.Lock()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()

    def add_file(self, upload_id: str, path: Path) -> None:
        self.files[upload_id] = Path(path)

    def add_run(self, run_id: str, token: str, request: dict, stop_at_step: int | None = None) -> None:
        kinds = {}
        for t in request.get("teachers", []):
            kinds[t.get("file")] = "nam"
        for key in ("input", "validation_input"):
            if request.get(key):
                kinds[request[key]] = "wav"
        for e in request.get("listen", []):
            kinds[e.get("file")] = "wav"
        self.runs[run_id] = dict(token=token, request=request, kinds=kinds, stop_at_step=stop_at_step,
                                 started=False, progress=[], snapshots=[], target=None,
                                 uploaded={}, done=None, stop_sent_at=None)

    def _handler(api):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _reply(self, code, obj=None, raw: bytes | None = None):
                body = raw if raw is not None else json.dumps(obj or {}).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _body(self) -> bytes:
                return self.rfile.read(int(self.headers.get("Content-Length") or 0))

            def do_GET(self):
                if self.path.startswith("/files/"):
                    p = api.files.get(self.path.split("/")[-1])
                    return self._reply(200, raw=p.read_bytes()) if p else self._reply(404)
                self._reply(404)

            def do_PUT(self):
                if not self.path.startswith("/put/"):
                    return self._reply(404)
                _, _, run_id, name = (unquote(x) for x in self.path.split("/", 3))
                if "/" in name or name.startswith("."):
                    return self._reply(400)
                data = self._body()
                d = api.out_dir / run_id
                d.mkdir(parents=True, exist_ok=True)
                (d / name).write_bytes(data)
                api.runs[run_id]["uploaded"][name] = len(data)
                self._reply(200)

            def do_POST(self):
                body = json.loads(self._body() or b"{}")
                run = api.runs.get(body.get("run_id"))
                if run is None or self.headers.get("Authorization") != f"Bearer {run['token']}":
                    return self._reply(401, dict(error="bad token"))
                if self.path == "/worker/start":
                    with api.lock:
                        if run["started"]:
                            return self._reply(409, dict(error="token already used"))
                        run["started"] = True
                    downloads = {fid: dict(url=f"{api.url}/files/{fid}", kind=kind)
                                 for fid, kind in run["kinds"].items() if fid in api.files}
                    return self._reply(200, dict(request=run["request"], downloads=downloads))
                if not run["started"]:
                    return self._reply(409, dict(error="not started"))
                if self.path == "/worker/progress":
                    p = body.get("progress") or {}
                    run["progress"].append(p)
                    run["snapshots"] = (run["snapshots"] + body.get("snapshots", []))[-80:]
                    run.setdefault("live", []).extend(body.get("live", []))
                    if "target" in body:
                        run["target"] = body["target"]
                    stop = run["stop_at_step"] is not None and (p.get("step") or 0) >= run["stop_at_step"]
                    if stop and run["stop_sent_at"] is None:
                        run["stop_sent_at"] = p.get("step")
                    return self._reply(200, dict(stop_requested=stop))
                if self.path == "/worker/uploads":
                    rid = body["run_id"]
                    return self._reply(200, dict(uploads={
                        f["name"]: f"{api.url}/put/{quote(rid)}/{quote(f['name'])}" for f in body.get("files", [])}))
                if self.path == "/worker/done":
                    run["done"] = body
                    return self._reply(200, dict(ok=True))
                self._reply(404)
        return H
