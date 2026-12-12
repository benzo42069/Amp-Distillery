"""M3 end to end: the real worker (distill/worker.py) trains a blend against the real API over
HTTP, with the dispatcher and watchdog running. Takes a minute or two, so it runs only with

    DISTILL_E2E=1 .venv/bin/python -m pytest server/tests/test_m3_e2e.py -s

using the first two captures in ~/NAM or DISTILL_TEACHERS (or DISTILL_E2E_TEACHERS=a.nam,b.nam).
It also needs the training sweep in distill/signals (see distill/signals/README.md).
"""
import os
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

from distill import validate as V
from distill.teachers import LIBRARY
from server.app import Services, create_app
from server.auth import Verifier
from server.config import Settings
from server.db import Db
from server.gpu import InProcess

from . import harness as H

pytestmark = pytest.mark.skipif(os.environ.get("DISTILL_E2E") != "1", reason="set DISTILL_E2E=1")


def teachers() -> list[Path]:
    env = os.environ.get("DISTILL_E2E_TEACHERS")
    found = [Path(p) for p in env.split(",")] if env else sorted(LIBRARY.rglob("*.nam"))
    if len(found) < 2:
        pytest.skip("needs two .nam files")
    return found[:2]


def test_real_worker_end_to_end(tmp_path, keys):
    files = teachers()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    dburi = H.fresh_database()
    settings = Settings(database_url=dburi, supabase_url=H.SUPABASE_URL, supabase_anon_key="anon", storage="local",
                        local_storage_dir=str(tmp_path / "storage"), link_secret="e2e", gpu="fake",
                        background=True, public_url=base, step_choices=())
    db = Db(dburi, max_size=20)
    gpu = InProcess(base)
    services = Services(settings, db, Verifier(H.SUPABASE_URL, jwks_client=keys.jwks_client()), gpu=gpu)
    server = uvicorn.Server(uvicorn.Config(create_app(services), host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        uid = H.add_auth_user(dburi, "e2e@example.com")
        http = httpx.Client(base_url=base, timeout=60, headers={"Authorization": f"Bearer {keys.token(uid, 'e2e@example.com')}"})
        assert http.get("/api/me").json()["balance"] == 34000
        ids = [http.post("/api/uploads", data={"kind": "teacher"}, files={"file": (f.name, f.read_bytes())}).json()["id"]
               for f in files]
        steps = int(os.environ.get("DISTILL_E2E_STEPS", "400"))
        r = http.post("/api/train", json=dict(name="e2e blend", mode="mix", steps=steps, student="standard",
                                              teachers=[dict(path=i, label=f"t{n}", weight=50) for n, i in enumerate(ids)]))
        assert r.status_code == 200, r.text
        t0, seen = time.time(), set()
        while time.time() - t0 < 900:
            d = http.get("/api/runs/e2e blend").json()
            seen.add(d["summary"]["phase"])
            if not d["summary"]["live"]:
                break
            time.sleep(1)
        print(f"\nphases seen: {sorted(seen)}; {time.time() - t0:.0f} s")
        assert d["summary"]["status"] == "done", d
        assert {"training"} & seen
        nam = [f for f in d["files"] if f.endswith(".nam")]
        assert nam == ["e2e blend.nam"]
        out = tmp_path / "got.nam"
        out.write_bytes(httpx.get(d["urls"][nam[0]]).content)
        V.check_nam(out)
        assert d["report"]["best_mean_val_esr"] is not None
        balance = http.get("/api/me").json()["balance"]
        done = d["summary"]
        print(f"best ESR {done['best']}, balance {balance}")
        assert balance == 34000 - (steps + 2000)
        snaps = http.get("/api/runs/e2e blend/snapshots?after=-1").json()
        assert snaps["snaps"] == []  # cleared when the run ended
    finally:
        server.should_exit = True
        t.join(10)
        db.close()
