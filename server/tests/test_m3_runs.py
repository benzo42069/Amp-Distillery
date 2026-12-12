"""M3: uploads, the run queue and its state table, the worker protocol, downloads.

The GPU is a Recorder: tests play the worker's side of the protocol by hand, so every
transition (and every late or replayed call) is checked. test_m3_e2e.py runs the real worker.
"""
import json
from dataclasses import replace
import struct

import numpy as np
import psycopg
import pytest

from distill import validate as V
from distill.audio import write_wav
from server import credits as C
from server import routes_runs
from server import runs as R
from server.config import Settings


# ---------- helpers ----------

def nam_bytes(name="Test Amp", seed=0) -> bytes:
    return json.dumps(dict(version="0.5.4", architecture="WaveNet", config=dict(layers=[]),
                           weights=[float(seed), 0.5], sample_rate=48000,
                           metadata=dict(name=name, gear_type="amp", modeled_by="me"))).encode()


def wav_bytes(tmp_path, seconds=1.0, channels=1, rate=48000, name="di.wav") -> bytes:
    p = tmp_path / name
    if channels == 1 and rate == 48000:
        write_wav(p, np.zeros(int(48000 * seconds), np.float32))
    else:
        body = np.zeros(int(rate * seconds) * channels, "<i2").tobytes()
        fmt = struct.pack("<HHIIHH", 1, channels, rate, rate * 2 * channels, 2 * channels, 16)
        p.write_bytes(b"RIFF" + struct.pack("<I", 36 + len(body)) + b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt
                      + b"data" + struct.pack("<I", len(body)) + body)
    return p.read_bytes()


def upload(client, h, name, data, kind="teacher"):
    return client.post("/api/uploads", headers=h, data={"kind": kind}, files={"file": (name, data)})


def two_models(client, h):
    a = upload(client, h, "Amp A.nam", nam_bytes("A", 1)).json()["id"]
    b = upload(client, h, "Amp B.nam", nam_bytes("B", 2)).json()["id"]
    return a, b


def blend(name, ids, steps=2000, **extra):
    return dict(name=name, mode="mix", steps=steps,
                teachers=[dict(path=i, label=f"m{n}", weight=50) for n, i in enumerate(ids)], **extra)


def bal(dburi, uid):
    with psycopg.connect(dburi) as c:
        return c.execute("select coalesce(sum(amount), 0) from credit_ledger where user_id = %s", (uid,)).fetchone()[0]


def sql(dburi, q, args=()):
    with psycopg.connect(dburi, autocommit=True) as c:
        cur = c.execute(q, args)
        return cur.fetchall() if cur.description else None


def run_row(dburi, run_id):
    with psycopg.connect(dburi, row_factory=psycopg.rows.dict_row) as c:
        return c.execute("select * from runs where id = %s", (run_id,)).fetchone()


def dispatch(services):
    return R.dispatch_once(services.db, services.gpu, services.settings.max_in_flight)


def worker(client, path, run_id, token, **body):
    return client.post(f"/worker/{path}", headers={"Authorization": f"Bearer {token}"}, json=dict(body, run_id=run_id))


@pytest.fixture
def user(client, make_user):
    uid, h = make_user("player@example.com")
    client.get("/api/me", headers=h)
    return uid, h


def started(client, services, user, name="first", steps=2000, ids=None):
    """Upload two models, queue a run, dispatch it and make the worker's /start call."""
    uid, h = user
    ids = ids or two_models(client, h)
    r = client.post("/api/train", headers=h, json=blend(name, ids, steps))
    assert r.status_code == 200, r.text
    run_id = r.json()["id"]
    assert dispatch(services) == run_id
    token = services.gpu.submitted[-1][1]
    start = worker(client, "start", run_id, token)
    assert start.status_code == 200, start.text
    return run_id, token, start.json()


# ---------- uploads ----------

def test_upload_validates_and_lists(client, user, tmp_path):
    uid, h = user
    r = upload(client, h, "My Amp.nam", nam_bytes("My Amp"))
    assert r.status_code == 200 and not r.json()["duplicate"]
    lib = client.get("/api/library", headers=h).json()
    assert len(lib) == 1 and lib[0]["path"] == r.json()["id"] and lib[0]["pack"] == "Your uploads"
    assert lib[0]["file"] == "My Amp" and lib[0]["architecture"] == "WaveNet"
    assert upload(client, h, "copy.nam", nam_bytes("My Amp")).json() == dict(ok=True, id=r.json()["id"], duplicate=True,
                                                                          existing_name="My Amp.nam")
    d = upload(client, h, "guitar.wav", wav_bytes(tmp_path, 2.0), kind="di").json()
    sig = client.get("/api/signals", headers=h).json()
    assert [x["id"] for x in sig["uploads"]] == [d["id"]] and abs(sig["uploads"][0]["duration_s"] - 2.0) < 0.01


@pytest.mark.parametrize("name,data,kind,msg", [
    ("bad.nam", b"not json", "teacher", "not a valid .nam"),
    ("odd.nam", json.dumps(dict(architecture="Linear", config={}, weights=[])).encode(), "teacher", "not supported"),
    ("rate.nam", json.dumps(dict(architecture="WaveNet", config={}, weights=[], sample_rate=44100)).encode(), "teacher", "48 kHz"),
    ("big.nam", b"x" * (5 * 1024 * 1024 + 1), "teacher", "larger than"),
    ("song.mp3", b"ID3", "teacher", "Choose a .nam"),
    ("empty.nam", b"", "teacher", "empty"),
    ("quad.wav", "quad", "di", "mono or stereo"),
    ("22k.wav", "22k", "di", "between 44.1 and 192 kHz"),
    ("junk.wav", b"RIFFxxxxWAVEjunk", "di", "missing"),
])
def test_bad_uploads_are_refused(client, user, tmp_path, name, data, kind, msg):
    _, h = user
    if data == "quad":
        data = wav_bytes(tmp_path, channels=4)
    elif data == "22k":
        data = wav_bytes(tmp_path, rate=22050)
    r = upload(client, h, name, data, kind)
    assert r.status_code == 400 and msg in r.json()["detail"], r.text
    assert name in r.json()["detail"] or msg in ("Choose a .nam",)
    assert client.get("/api/uploads", headers=h).json()["used_bytes"] == 0


@pytest.mark.parametrize("rate,channels", [(44100, 2), (44100, 1), (96000, 1), (192000, 2)])
def test_other_di_formats_are_accepted(client, user, tmp_path, rate, channels):
    _, h = user
    r = upload(client, h, "take.wav", wav_bytes(tmp_path, seconds=2.0, channels=channels, rate=rate), kind="di")
    assert r.status_code == 200, r.text
    (di,) = client.get("/api/uploads", headers=h).json()["dis"]
    assert abs(di["duration_s"] - 2.0) < 0.01


def test_quota_and_delete(client, user, dburi, monkeypatch):
    uid, h = user
    data = nam_bytes("A")
    monkeypatch.setattr(routes_runs, "QUOTA_BYTES", len(data) * 2 + 10)
    a = upload(client, h, "a.nam", nam_bytes("A")).json()["id"]
    upload(client, h, "b.nam", nam_bytes("B"))
    r = upload(client, h, "c.nam", nam_bytes("C"))
    assert r.status_code == 400 and "storage" in r.json()["detail"]
    assert client.delete(f"/api/uploads/{a}", headers=h).json() == dict(ok=True)
    assert upload(client, h, "c.nam", nam_bytes("C")).status_code == 200
    used = client.get("/api/uploads", headers=h).json()["used_bytes"]
    assert used == sql(dburi, "select sum(size) from uploads where user_id = %s", (uid,))[0][0]


def test_cab_irs_upload_list_and_play(client, user, make_user, tmp_path, monkeypatch):
    _, h = user
    # The source repo ships no stock IRs (distill/cabs/README.md), so point the stock list at one
    # made here.
    stock_dir = tmp_path / "stock-cabs"
    stock_dir.mkdir()
    write_wav(stock_dir / "test-4x12.wav", (np.exp(-np.arange(4800) / 400)).astype(np.float32))
    monkeypatch.setattr(V, "STOCK_CAB_DIR", stock_dir)
    monkeypatch.setattr(V, "STOCK_CABS", (("test-4x12.wav", "Test 4x12"),))
    stock = client.get("/api/cabs", headers=h).json()["stock"]
    assert [c["name"] for c in stock] == ["Test 4x12"]
    # The stock cabs play for signed-in users only; they aren't public files.
    assert all(client.get(c["url"], headers=h).status_code == 200 for c in stock)
    assert all(client.get(c["url"]).status_code == 401 for c in stock)
    assert client.get("/static/cabs/mesa-v30-4x12.wav").status_code == 404
    assert client.get("/api/cabs/stock/..%2Fvalidate.py", headers=h).status_code == 404
    irp = tmp_path / "ir.wav"
    write_wav(irp, (np.exp(-np.arange(24000) / 2000) * np.cos(np.arange(24000) * 0.3)).astype(np.float32))
    ir = irp.read_bytes()
    r = upload(client, h, "My 2x12.wav", ir, kind="cab")
    assert r.status_code == 200, r.text
    cab_id = r.json()["id"]
    (mine,) = client.get("/api/cabs", headers=h).json()["uploads"]
    assert mine["name"] == "My 2x12" and mine["url"] == f"/api/cabs/{cab_id}"
    got = client.get(mine["url"], headers=h)
    assert got.status_code == 200 and got.content == ir and got.headers["content-type"] == "audio/wav"
    u = client.get("/api/uploads", headers=h).json()
    assert [c["id"] for c in u["cabs"]] == [cab_id] and u["dis"] == []  # cabs never show as DIs
    assert client.get("/api/signals", headers=h).json()["uploads"] == []
    # A cab can't stand in for a DI in a run, and other people can't fetch it.
    a, b = two_models(client, h)
    r = client.post("/api/train", headers=h, json=blend("cab as di", [a, b], validation_input=cab_id))
    assert r.status_code == 400, r.text
    _, h2 = make_user("other@example.com")
    assert client.get(mine["url"], headers=h2).status_code == 404
    assert client.get("/api/cabs/not-a-uuid", headers=h).status_code == 404
    assert client.delete(f"/api/uploads/{cab_id}", headers=h).json() == dict(ok=True)
    assert client.get(mine["url"], headers=h).status_code == 404


def test_long_or_silent_cabs_are_refused(client, user, tmp_path):
    _, h = user
    r = upload(client, h, "song.wav", wav_bytes(tmp_path, seconds=4.0), kind="cab")
    assert r.status_code == 400 and "at most 3 s" in r.json()["detail"], r.text
    silent = tmp_path / "silent.wav"
    write_wav(silent, np.zeros(4800, np.float32))
    r = upload(client, h, "silent.wav", silent.read_bytes(), kind="cab")
    assert r.status_code == 400 and "silent" in r.json()["detail"], r.text


def test_uploads_are_private(client, user, make_user):
    _, h = user
    a = upload(client, h, "mine.nam", nam_bytes()).json()["id"]
    _, h2 = make_user("other@example.com")
    assert client.get("/api/library", headers=h2).json() == []
    assert client.delete(f"/api/uploads/{a}", headers=h2).status_code == 404
    r = client.post("/api/train", headers=h2, json=blend("steal", [a]))
    assert r.status_code == 400 and "Unknown model" in r.json()["detail"]


def test_cannot_delete_a_file_a_queued_run_uses(client, user):
    _, h = user
    a, b = two_models(client, h)
    client.post("/api/train", headers=h, json=blend("uses-a", [a, b]))
    r = client.delete(f"/api/uploads/{a}", headers=h)
    assert r.status_code == 409 and "uses-a" in r.json()["error"]


# ---------- submitting ----------

def test_submit_holds_credits_and_cancel_releases(client, user, dburi):
    uid, h = user
    a, b = two_models(client, h)
    r = client.post("/api/train", headers=h, json=blend("held", [a, b], steps=12000)).json()
    assert r["cost"] == 12000 + 2000 and r["balance"] == 34000 - 14000
    assert client.get("/api/me", headers=h).json()["balance"] == 20000
    runs = client.get("/api/runs", headers=h).json()
    assert runs["runs"][0]["status"] == "queued" and runs["runs"][0]["queue_position"] == 1
    assert client.post("/api/stop", headers=h, json={"run": "held", "force": True}).json()["cancelled"]
    assert bal(dburi, uid) == 34000
    assert client.post("/api/stop", headers=h, json={"run": "held"}).status_code == 400  # twice: nothing more
    assert bal(dburi, uid) == 34000
    kinds = [k for (k,) in sql(dburi, "select kind from credit_ledger where user_id = %s order by id", (uid,))]
    assert kinds == ["free_grant", "hold", "release"]


def test_submit_refusals(client, user, dburi, make_user):
    uid, h = user
    a, b = two_models(client, h)
    r = client.post("/api/train", headers=h, json=blend("huge", [a, b], steps=200000))
    assert r.status_code == 400 and "62,000 credits" in r.json()["detail"]  # clamped to 60,000 steps
    assert client.post("/api/train", headers=h, json=blend("q1", [a])).status_code == 200
    assert client.post("/api/train", headers=h, json=blend("q1", [a])).json()["detail"].startswith("A run called")
    assert client.post("/api/train", headers=h, json=blend("q2", [a])).status_code == 200
    r = client.post("/api/train", headers=h, json=blend("q3", [a]))
    assert r.status_code == 400 and "already have 2 runs waiting" in r.json()["detail"]
    for body in (blend("x", ["nope"]), blend("x", [a], input=a), dict(name="x", teachers=[])):
        assert client.post("/api/train", headers=h, json=body).status_code == 400
    assert bal(dburi, uid) == 34000 - 2 * 3000


def test_parallel_submits_never_overspend(client, user, dburi):
    import threading
    uid, h = user
    a, b = two_models(client, h)
    sql(dburi, "update runs set status = 'done' where user_id = %s", (uid,))
    out = []
    # 34,000 credits; each run costs 12,000 + 2,000. At most two can be held at once.
    ts = [threading.Thread(target=lambda i=i: out.append(
        client.post("/api/train", headers=h, json=blend(f"p{i}", [a, b], steps=12000)).status_code)) for i in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert out.count(200) == 2 and bal(dburi, uid) == 34000 - 28000


# ---------- dispatcher ----------

def test_dispatch_one_per_user_and_cap(client, services, user, make_user):
    uid, h = user
    a, b = two_models(client, h)
    r1 = client.post("/api/train", headers=h, json=blend("one", [a])).json()["id"]
    client.post("/api/train", headers=h, json=blend("two", [a]))
    _, h2 = make_user("second@example.com")
    client.get("/api/me", headers=h2)
    c = upload(client, h2, "c.nam", nam_bytes("C")).json()["id"]
    r3 = client.post("/api/train", headers=h2, json=blend("three", [c])).json()["id"]
    assert dispatch(services) == r1
    services.settings.max_in_flight = 1
    assert dispatch(services) is None  # every GPU slot is busy
    services.settings.max_in_flight = 10
    assert dispatch(services) == r3  # user 1's second run waits for their first
    assert dispatch(services) is None
    assert len(services.gpu.submitted) == 2
    runs = client.get("/api/runs", headers=h).json()
    assert runs["running"] == "one" and [r["status"] for r in runs["runs"]] == ["queued", "starting"]


def test_queue_position_skips_runs_that_cannot_start_next(client, services, user, make_user):
    """Only each account's oldest queued run counts toward other people's place in line."""
    _, h = user
    a, _ = two_models(client, h)
    assert client.post("/api/train", headers=h, json=blend("a1", [a])).status_code == 200
    services.settings.max_in_flight = 1
    dispatch(services)  # a1 on the only GPU
    for name in ("a2", "a3"):  # a2 behind a1; a3 behind a2, so never ahead of anyone else
        assert client.post("/api/train", headers=h, json=blend(name, [a])).status_code == 200
    users = []
    for email in ("b@example.com", "c@example.com"):
        _, hx = make_user(email)
        client.get("/api/me", headers=hx)
        users.append((hx, upload(client, hx, "x.nam", nam_bytes(email)).json()["id"]))
    (hb, b), (hc, c) = users
    client.post("/api/train", headers=hb, json=blend("b1", [b]))
    client.post("/api/train", headers=hc, json=blend("c1", [c]))
    client.post("/api/train", headers=hc, json=blend("c2", [c]))  # behind c1, still queued

    def where(hx):
        return {r["name"]: (r["queue_position"], r["waiting_on"]) for r in client.get("/api/runs", headers=hx).json()["runs"]
                if r["status"] == "queued"}

    assert where(h) == {"a2": (1, "a1"), "a3": (2, "a1")}
    # a2 takes the slot a1 frees, so it is ahead of b1; a3 can't start before a2 has run, so it isn't.
    assert where(hb) == {"b1": (2, None)}
    assert where(hc) == {"c1": (3, None), "c2": (4, None)}
    services.settings.max_in_flight = 10


def test_gpu_refusal_fails_and_releases(client, services, user, dburi):
    uid, h = user
    a, _ = two_models(client, h)
    services.gpu.fail = True
    run_id = client.post("/api/train", headers=h, json=blend("nope", [a])).json()["id"]
    dispatch(services)
    row = run_row(dburi, run_id)
    assert row["status"] == "failed" and "credits were returned" in row["error"] and "RunPod said no" in row["internal_error"]
    assert bal(dburi, uid) == 34000
    d = client.get("/api/runs/nope", headers=h).json()
    assert "internal_error" not in json.dumps(d) and "RunPod said no" not in json.dumps(d)


# ---------- the worker protocol ----------

def test_full_run_charges_steps_done(client, services, user, dburi):
    uid, h = user
    run_id, token, start = started(client, services, user, steps=2000)
    req = start["request"]
    assert [t["file"] for t in req["teachers"]] == list(start["downloads"]) and req["steps"] == 2000
    for i, link in start["downloads"].items():
        got = client.get(link["url"])
        assert got.status_code == 200 and json.loads(got.content)["architecture"] == "WaveNet" and link["kind"] == "nam"
    again = worker(client, "start", run_id, token)  # a retry after a lost reply gets the same job
    assert again.status_code == 200 and again.json()["request"] == req

    p = worker(client, "progress", run_id, token, progress=dict(phase="training", step=900, steps=2000, best=0.02),
               snapshots=[dict(step=s, esr=0.1) for s in range(100, 1000, 100)], target=dict(x=[1, 2]))
    assert p.json() == dict(stop_requested=False)
    assert worker(client, "start", run_id, token).status_code == 403  # not once training has begun
    snaps = client.get("/api/runs/first/snapshots?after=-1", headers=h).json()
    assert snaps["target"] == dict(x=[1, 2]) and [s["step"] for s in snaps["snaps"]][-1] == 900
    assert [s["step"] for s in client.get("/api/runs/first/snapshots?after=500", headers=h).json()["snaps"]] == [600, 700, 800, 900]
    detail = client.get("/api/runs/first", headers=h).json()
    assert detail["summary"]["phase"] == "training" and detail["progress"]["step"] == 900

    ups = worker(client, "uploads", run_id, token, files=[dict(name="first.nam", size=10), dict(name="report.json", size=10),
                                                          dict(name="preview-blend-student.wav", size=10)]).json()["uploads"]
    assert worker(client, "uploads", run_id, token, files=[dict(name="../../evil.nam", size=1)]).status_code == 400
    assert client.put(ups["first.nam"], content=nam_bytes("out")).status_code == 200
    assert client.put(ups["report.json"], content=json.dumps(dict(best_mean_val_esr=0.015, log=[dict(step=1500, val_esr=[0.015])],
                                                                  teachers=[dict(label="m0", path="/secret/x")]))).status_code == 200
    bad = ups["first.nam"].replace("first.nam", "other.nam")
    assert client.put(bad, content=b"x").status_code == 403  # the signature covers the path

    done = worker(client, "done", run_id, token, ok=True, steps_done=1500, best_val_esr=0.015,
                  files=["first.nam", "report.json", "preview-blend-student.wav"])
    assert done.status_code == 200
    row = run_row(dburi, run_id)
    assert row["status"] == "done" and row["steps_done"] == 1500 and row["job_token_hash"] is None
    assert row["outputs"] == ["first.nam", "report.json"]  # the preview never arrived
    assert bal(dburi, uid) == 34000 - (1500 + 2000)
    # Snapshots stay so the monitor can replay a finished run (the output sweep clears them).
    assert sql(dburi, "select count(*) from run_snapshots where run_id = %s", (run_id,))[0][0] == 10
    detail = client.get("/api/runs/first", headers=h).json()
    assert detail["files"] == ["first.nam"] and "/secret/" not in json.dumps(detail)
    assert detail["report"]["best_mean_val_esr"] == 0.015
    got = client.get(detail["urls"]["first.nam"])
    assert got.status_code == 200 and "attachment" in got.headers["content-disposition"]
    # Replays change nothing: the token is gone.
    assert worker(client, "done", run_id, token, ok=True, steps_done=2000, files=["first.nam"]).status_code == 403
    assert bal(dburi, uid) == 34000 - 3500


def test_stop_keeps_best_and_refunds_the_rest(client, services, user, dburi):
    uid, h = user
    run_id, token, _ = started(client, services, user, steps=12000)
    assert client.post("/api/stop", headers=h, json={"run": "first"}).json()["stopping"]
    assert worker(client, "progress", run_id, token, progress=dict(phase="training", step=400)).json()["stop_requested"]
    ups = worker(client, "uploads", run_id, token, files=[dict(name="first.nam", size=1)]).json()["uploads"]
    client.put(ups["first.nam"], content=nam_bytes())
    worker(client, "done", run_id, token, ok=True, stopped=True, steps_done=400, files=["first.nam"])
    assert bal(dburi, uid) == 34000 - 2400
    assert "Stopped early" in client.get("/api/runs/first", headers=h).json()["log"]


def test_worker_failure_releases_everything(client, services, user, dburi):
    uid, h = user
    run_id, token, _ = started(client, services, user)
    worker(client, "done", run_id, token, ok=False, error="One of the models could not be read.", log_tail="Traceback...")
    row = run_row(dburi, run_id)
    assert row["status"] == "failed" and row["error"].startswith("One of the models") and "Traceback" in row["internal_error"]
    assert bal(dburi, uid) == 34000
    assert "Traceback" not in json.dumps(client.get("/api/runs/first", headers=h).json())


def test_done_without_the_model_fails(client, services, user, dburi):
    uid, h = user
    run_id, token, _ = started(client, services, user)
    worker(client, "done", run_id, token, ok=True, steps_done=2000, files=["first.nam"])  # never uploaded
    assert run_row(dburi, run_id)["status"] == "failed" and bal(dburi, uid) == 34000


@pytest.mark.parametrize("trained, status", [("standard", "failed"), ("a2", "done")])
def test_a_model_of_the_wrong_size_is_not_delivered(client, services, user, dburi, trained, status):
    """An out-of-date worker trains an A2 run (the default) as Standard: refund it, don't deliver it."""
    uid, h = user
    run_id, token, start = started(client, services, user)
    assert start["request"]["student"] == "a2"
    ups = worker(client, "uploads", run_id, token, files=[dict(name="first.nam", size=10),
                                                          dict(name="report.json", size=10)]).json()["uploads"]
    client.put(ups["first.nam"], content=nam_bytes("out"))
    client.put(ups["report.json"], content=json.dumps(dict(student=trained, best_mean_val_esr=0.01)))
    worker(client, "done", run_id, token, ok=True, steps_done=2000, files=["first.nam", "report.json"])
    row = run_row(dburi, run_id)
    assert row["status"] == status
    if status == "failed":
        assert "wrong model size" in row["error"] and "ordered a2, worker trained standard" in row["internal_error"]
        assert bal(dburi, uid) == 34000


def test_done_when_storage_gives_no_size(client, services, user, dburi, monkeypatch):
    # Supabase reported uploaded JSON files with no size (read as 0): a file that exists is present.
    uid, h = user
    run_id, token, _ = started(client, services, user)
    ups = worker(client, "uploads", run_id, token, files=[dict(name="first.nam", size=1)]).json()["uploads"]
    client.put(ups["first.nam"], content=nam_bytes())
    real = services.storage.size
    monkeypatch.setattr(services.storage, "size", lambda b, p: None if real(b, p) is None else 0)
    worker(client, "done", run_id, token, ok=True, steps_done=2000, files=["first.nam"])
    row = run_row(dburi, run_id)
    assert row["status"] == "done" and row["outputs"] == ["first.nam"]


def test_bad_tokens_and_other_runs(client, services, user, make_user):
    uid, h = user
    run_id, token, _ = started(client, services, user)
    for rid, tok in ((run_id, "wrong"), ("not-a-uuid", token), ("00000000-0000-4000-8000-000000000000", token)):
        assert worker(client, "progress", rid, tok, progress={}).status_code == 403
    assert client.post("/worker/progress", json=dict(run_id=run_id)).status_code == 401
    _, h2 = make_user("nosy@example.com")
    assert client.get("/api/runs/first", headers=h2).status_code == 404
    assert client.post("/api/stop", headers=h2, json={"run": "first"}).status_code == 404
    assert client.get("/api/runs/first/snapshots", headers=h2).status_code == 404


def test_deleted_file_before_start(client, services, user, dburi):
    uid, h = user
    a, b = two_models(client, h)
    run_id = client.post("/api/train", headers=h, json=blend("gone", [a, b])).json()["id"]
    dispatch(services)
    token = services.gpu.submitted[-1][1]
    sql(dburi, "delete from uploads where id = %s", (a,))  # e.g. account clean-up racing a run
    assert worker(client, "start", run_id, token).status_code == 409
    assert run_row(dburi, run_id)["status"] == "failed" and bal(dburi, uid) == 34000


# ---------- watchdog ----------

def test_watchdog_requeues_runs_with_no_job_id(client, services, user, dburi):
    uid, h = user
    a, _ = two_models(client, h)
    run_id = client.post("/api/train", headers=h, json=blend("lost", [a])).json()["id"]
    dispatch(services)
    sql(dburi, "update runs set runpod_job_id = null, started_at = now() - interval '3 minutes' where id = %s", (run_id,))
    assert any("requeued" in d for d in R.watchdog_once(services.db, services.gpu))
    assert run_row(dburi, run_id)["status"] == "queued"
    assert dispatch(services) == run_id and bal(dburi, uid) == 34000 - 3000


@pytest.mark.parametrize("case", ["never_started", "went_quiet", "over_limit"])
def test_watchdog_fails_and_releases(client, services, user, dburi, case):
    uid, h = user
    run_id, token, _ = started(client, services, user, steps=2000)
    if case == "never_started":
        sql(dburi, "update runs set status = 'starting', started_at = now() - interval '16 minutes', "
                   "progress = '{\"gpu_retries\": 1}' where id = %s", (run_id,))  # already retried once
    elif case == "went_quiet":
        sql(dburi, "update runs set last_progress_at = now() - interval '11 minutes' where id = %s", (run_id,))
    else:
        sql(dburi, "update runs set started_at = now() - interval '30 minutes', last_progress_at = now() where id = %s", (run_id,))
    did = R.watchdog_once(services.db, services.gpu)
    assert any("failed" in d for d in did), did
    assert run_row(dburi, run_id)["status"] == "failed" and bal(dburi, uid) == 34000
    assert services.gpu.cancelled == ["job-1"]
    # The worker turns up late: nothing changes.
    assert worker(client, "done", run_id, token, ok=True, steps_done=2000, files=["first.nam"]).status_code == 403
    assert bal(dburi, uid) == 34000


def test_watchdog_requeues_once_when_no_gpu(client, services, user, dburi):
    """The first time a run waits too long for a GPU it goes back in the queue, credits still held."""
    uid, h = user
    run_id, token, _ = started(client, services, user, steps=2000)
    sql(dburi, "update runs set status = 'starting', started_at = now() - interval '16 minutes' where id = %s", (run_id,))
    did = R.watchdog_once(services.db, services.gpu)
    assert any("requeued" in d for d in did), did
    row = run_row(dburi, run_id)
    assert row["status"] == "queued" and row["progress"] == {"gpu_retries": 1}
    assert services.gpu.cancelled == ["job-1"] and bal(dburi, uid) == 34000 - 4000
    assert "GPUs are busy" in client.get("/api/runs/first", headers=h).json()["log"]


def test_watchdog_leaves_healthy_runs(client, services, user, dburi):
    run_id, token, _ = started(client, services, user)
    worker(client, "progress", run_id, token, progress=dict(phase="training", step=10))
    assert R.watchdog_once(services.db, services.gpu) == []
    assert run_row(dburi, run_id)["status"] == "training"



@pytest.mark.parametrize("state,status", [("FAILED", "starting"), ("COMPLETED", "starting"),
                                          ("TIMED_OUT", "training"), ("CANCELLED", "training")])
def test_watchdog_fails_at_once_when_runpod_ended_the_job(client, services, user, dburi, state, status):
    """A worker that dies before (or while) training frees the run on the next pass, not after 15 minutes."""
    uid, h = user
    run_id, token, _ = started(client, services, user, steps=2000)
    sql(dburi, "update runs set status = %s where id = %s", (status, run_id))
    services.gpu.states["job-1"] = (state, "worker crashed")
    did = R.watchdog_once(services.db, services.gpu)
    assert any("failed" in d and state in d for d in did), did
    row = run_row(dburi, run_id)
    assert row["status"] == "failed" and bal(dburi, uid) == 34000
    assert "worker crashed" in row["internal_error"]
    assert services.gpu.cancelled == []  # RunPod already ended it


def test_watchdog_keeps_live_and_finished_training_jobs(client, services, user, dburi):
    """COMPLETED while training is the worker's done post on its way; unknown state means wait."""
    run_id, token, _ = started(client, services, user)
    worker(client, "progress", run_id, token, progress=dict(phase="training", step=10))
    for state in ("IN_PROGRESS", "IN_QUEUE", "COMPLETED"):
        services.gpu.states["job-1"] = (state, "")
        assert R.watchdog_once(services.db, services.gpu) == []

    def broken(job_id):
        raise RuntimeError("RunPod is down")
    services.gpu.status = broken
    assert R.watchdog_once(services.db, services.gpu) == []
    assert run_row(dburi, run_id)["status"] == "training"


def test_queued_run_names_the_run_it_waits_for(client, services, user):
    uid, h = user
    a, b = two_models(client, h)
    client.post("/api/train", headers=h, json=blend("one", [a]))
    dispatch(services)
    client.post("/api/train", headers=h, json=blend("two", [b]))
    assert dispatch(services) is None  # one run per account at a time
    d = client.get("/api/runs/two", headers=h).json()
    assert d["summary"]["waiting_on"] == "one" and '"one"' in d["log"]
    runs = {r["name"]: r for r in client.get("/api/runs", headers=h).json()["runs"]}
    assert runs["two"]["waiting_on"] == "one" and runs["one"]["waiting_on"] is None

# ---------- the ledger and pages ----------

def test_ledger_matches_profile_math(client, services, user, dburi):
    uid, h = user
    run_id, token, _ = started(client, services, user, steps=2000)
    worker(client, "done", run_id, token, ok=False, error="x")
    rows = sql(dburi, "select kind, amount, idempotency_key from credit_ledger where user_id = %s order by id", (uid,))
    assert [(k, a) for k, a, _ in rows] == [("free_grant", 34000), ("hold", -4000), ("release", 4000)]
    assert all(key.startswith(("grant:", f"run:{run_id}:")) for _, _, key in rows)


def test_hosted_pages(client):
    for path in ("/app", "/app.html", "/monitor"):
        r = client.get(path)
        assert r.status_code == 200 and "hosted-boot.js" in r.text and "<script>" not in r.text, path
    boot = client.get("/hosted-boot.js")
    assert boot.status_code == 200 and "window.DISTILL_HOSTED = true" in boot.text
    # The quick test stays in the local dashboard's page but the hosted boot removes it.
    assert '<option value="2000">Quick test' in (routes_runs.STATIC / "index.html").read_text()
    assert '#steps option[value="2000"]\')?.remove()' in boot.text
    assert client.post("/api/export", json={}).status_code == 401


def test_run_cost_matches_the_page():
    assert C.run_cost(12000, 2) == 14000
    js = (routes_runs.STATIC / "app.js").read_text()
    assert "Math.min(Math.max(steps, 100), 60000) + 1000 * models" in js


def test_dev_login_is_off_and_refused_with_a_real_project(client):
    from server.config import Settings
    assert client.post("/dev/sign-in", json={}).status_code in (404, 405)
    assert client.get("/api/config").json()["dev_login"] is False
    with pytest.raises(RuntimeError):
        Settings(database_url="x", supabase_url="https://p.supabase.co", dev_login=True, storage="local",
                 gpu="fake", link_secret="x").check()
    with pytest.raises(RuntimeError):
        Settings(database_url="x", supabase_jwt_secret="s", dev_login=True, storage="supabase", gpu="fake").check()


# ---------- review fixes ----------

def test_watchdog_time_limit_counts_from_training_start(client, services, user, dburi):
    """Waiting for a GPU (cold start, image pull) must not use up the training time limit."""
    uid, h = user
    a, b = two_models(client, h)
    run_id = client.post("/api/train", headers=h, json=blend("slow", [a, b], steps=100)).json()["id"]
    dispatch(services)
    token = services.gpu.submitted[-1][1]
    # 8 minutes in 'starting' with a job id: under the 15 minutes allowed there.
    sql(dburi, "update runs set started_at = now() - interval '8 minutes' where id = %s", (run_id,))
    assert R.watchdog_once(services.db, services.gpu) == []
    assert worker(client, "start", run_id, token).status_code == 200
    row = run_row(dburi, run_id)
    assert row["status"] == "training"
    assert sql(dburi, "select now() - started_at < interval '1 minute' from runs where id = %s", (run_id,))[0][0]
    # A Quick run that has been training 3 minutes after an 11 minute wait is healthy.
    sql(dburi, "update runs set started_at = now() - interval '3 minutes' where id = %s", (run_id,))
    worker(client, "progress", run_id, token, progress=dict(phase="training", step=50))
    assert R.watchdog_once(services.db, services.gpu) == [] and services.gpu.cancelled == []


def test_worker_numbers_are_clamped(client, services, user, dburi):
    uid, h = user
    run_id, token, _ = started(client, services, user, steps=2000)
    assert worker(client, "progress", run_id, token, progress=dict(phase="training", step=10**12)).status_code == 200
    assert run_row(dburi, run_id)["steps_done"] == 2000
    ups = worker(client, "uploads", run_id, token, files=[dict(name="first.nam", size=1)]).json()["uploads"]
    client.put(ups["first.nam"], content=nam_bytes())
    worker(client, "done", run_id, token, ok=True, steps_done=-100000, files=["first.nam"])
    row = run_row(dburi, run_id)
    assert row["status"] == "done" and row["steps_done"] == 0
    assert bal(dburi, uid) == 34000  # nothing trained, nothing charged; never a credit


def test_output_names_must_match_exactly(client, services, user):
    run_id, token, _ = started(client, services, user)
    assert worker(client, "uploads", run_id, token, files=[dict(name="report.json\n", size=1)]).status_code == 400


def test_failure_messages_end_with_a_full_stop(client, services, user, dburi):
    run_id, token, _ = started(client, services, user)
    worker(client, "done", run_id, token, ok=False, error="boom")
    assert run_row(dburi, run_id)["error"] == "boom. Your credits were returned."


def test_unfinished_upload_does_not_block_the_file(client, user, dburi):
    uid, h = user
    data = nam_bytes("Stuck", 9)
    first = upload(client, h, "Stuck.nam", data).json()["id"]
    sql(dburi, "update uploads set validated = false, created_at = now() - interval '1 hour' where id = %s", (first,))
    again = upload(client, h, "Stuck.nam", data).json()
    assert again["duplicate"] is False and again["id"] != first
    assert [t["id"] for t in client.get("/api/library", headers=h).json()] == [again["id"]]
    used = sql(dburi, "select storage_bytes from profiles where user_id = %s", (uid,))[0][0]
    assert used == len(data)
    # One still in flight is reported, not handed back.
    sql(dburi, "update uploads set validated = false, created_at = now() where id = %s", (again["id"],))
    r = upload(client, h, "Stuck.nam", data)
    assert r.status_code == 400 and "already being uploaded" in r.json()["detail"]


def test_oversized_upload_refused_before_reading(client, user):
    uid, h = user
    r = client.post("/api/uploads", headers=dict(h, **{"content-length": str(200 * 1024 * 1024)}),
                    content=b"x" * 10)
    assert r.status_code == 413


def test_monitor_log_shows_evaluations(client, services, user, dburi):
    """The hosted monitor's log lists each evaluation while training, like the local log."""
    uid, h = user
    run_id, token, _ = started(client, services, user, name="log test")
    assert "Getting the amps ready" in client.get("/api/runs/log test", headers=h).json()["log"]
    log = [dict(step=500, loss=0.1, val_esr=[0.04, 0.06], seconds=10),
           dict(step=1000, loss=0.08, val_esr=[0.07, 0.07], seconds=20),
           dict(step=1500, loss="bad", val_esr=["x", 1e9]), "junk"]
    worker(client, "progress", run_id, token, progress=dict(phase="training", step=1500, steps=2000, log=log))
    lines = client.get("/api/runs/log test", headers=h).json()["log"].splitlines()
    assert lines[0] == "step    500  loss 0.1000  val ESR 0.0500  *best"
    assert lines[1] == "step   1000  loss 0.0800  val ESR 0.0700"
    assert lines[2] == "step   1500"
    assert len(lines) == 3


# ---------- listening DIs ----------

def test_runs_listen_with_the_users_dis(client, services, user, dburi, tmp_path):
    uid, h = user
    a, b = two_models(client, h)
    dis = [upload(client, h, f"take {n}.wav", wav_bytes(tmp_path, name=f"d{n}.wav", seconds=1 + n), "di").json()["id"]
           for n in range(6)]
    for n, d in enumerate(dis):  # oldest first
        sql(dburi, "update uploads set created_at = now() - make_interval(mins => %s) where id = %s", (60 - n, d))
    # A listening list sent by the browser is ignored: the server picks the user's own DIs.
    r = client.post("/api/train", headers=h, json=blend("lis", [a, b], validation_input=dis[0],
                                                      listen=[dict(file="../../x", name="evil")]))
    assert r.status_code == 200, r.text
    recipe = run_row(dburi, r.json()["id"])["recipe"]
    assert [e["file"] for e in recipe["listen"]] == [dis[0], dis[5], dis[4], dis[3]]  # scoring DI, then newest
    assert [e["name"] for e in recipe["listen"]] == ["take 0.wav", "take 5.wav", "take 4.wav", "take 3.wav"]

    # A listening DI deleted before the run starts is left out; the run still starts.
    run_id = r.json()["id"]
    assert client.delete(f"/api/uploads/{dis[5]}", headers=h).status_code == 200
    dispatch(services)
    start = worker(client, "start", run_id, services.gpu.submitted[-1][1])
    assert start.status_code == 200, start.text
    body = start.json()
    assert [e["file"] for e in body["request"]["listen"]] == [dis[0], dis[4], dis[3]]
    assert {dis[0], dis[4], dis[3]} <= set(body["downloads"]) and dis[5] not in body["downloads"]
    assert all(body["downloads"][d]["kind"] == "wav" for d in (dis[4], dis[3]))


def test_runs_without_dis_have_no_listen_list(client, user, dburi):
    uid, h = user
    r = client.post("/api/train", headers=h, json=blend("plain", two_models(client, h)))
    assert r.status_code == 200, r.text
    assert "listen" not in run_row(dburi, r.json()["id"])["recipe"]


def test_listening_preview_names_fit_the_output_rules():
    for n in ("preview-c1-input.wav", "preview-c8-t8-teacher.wav", "preview-c3-t2-student.wav"):
        assert R.OUTPUT_RE.fullmatch(n)


def test_listen_menu_reaches_the_page_cleaned():
    from server.runs import _clean_listen
    good = dict(name="Guitar 1", own=False, input="preview-c1-input.wav",
                tones=[dict(label="blend", teacher="preview-c1-t1-teacher.wav", student="preview-c1-t1-student.wav")],
                sources=[dict(label="5150", file="preview-c1-s1.wav"), dict(label="ENGL", file="preview-c1-s2.wav")])
    bad = [dict(name="x", input="../../etc/passwd", tones=[]), dict(name="y", input="report.json", tones=[]), "junk",
           dict(name="z" * 500, own=1, input="preview-c2-input.wav",
                tones=[dict(label="a", teacher="preview-c2-t1-teacher.wav", student="student.pt")],
                sources=[dict(label="a", file="../x.wav"), dict(label="b", file="student.pt"), "junk"])]
    out = _clean_listen([good, *bad])
    assert out[0] == good
    assert len(out) == 2 and out[1]["name"] == "z" * 60 and out[1]["own"] is True and out[1]["tones"] == []
    assert out[1]["sources"] == []  # only preview WAVs are ever offered as an A choice
    old = dict(good)
    del old["sources"]  # runs from before the amps were listed
    assert _clean_listen([old])[0]["sources"] == []
    assert _clean_listen(None) == [] and _clean_listen([good] * 40) == [good] * 16


def test_the_runs_capture_signal_is_not_a_listening_di(client, user, dburi, tmp_path):
    uid, h = user
    sweep = upload(client, h, "my sweep.wav", wav_bytes(tmp_path, name="s.wav", seconds=3), "di").json()["id"]
    take = upload(client, h, "take.wav", wav_bytes(tmp_path, name="t.wav", seconds=2), "di").json()["id"]
    r = client.post("/api/train", headers=h, json=blend("cap", two_models(client, h), input=sweep))
    assert r.status_code == 200, r.text
    assert [e["file"] for e in run_row(dburi, r.json()["id"])["recipe"]["listen"]] == [take]


def test_hosted_runs_only_take_the_offered_lengths(client, services, user):
    """The page hides the 2,000-step quick test; the API refuses it too, so it can't be sent directly."""
    assert Settings().step_choices == (12000, 30000)
    services.settings = replace(services.settings, step_choices=(12000, 30000))
    uid, h = user
    a, b = two_models(client, h)
    r = client.post("/api/train", headers=h, json=blend("quick", [a, b], steps=2000))
    assert r.status_code == 400 and "12,000 steps or 30,000 steps" in r.json()["detail"]
    assert client.post("/api/train", headers=h, json=blend("normal", [a, b], steps=12000)).status_code == 200


def test_a2_run_gets_a_longer_time_limit_and_the_same_price(client, services, make_user, dburi):
    """An "a2" run trains two model sizes: the watchdog allows it more time than a Standard run
    of the same length, and it costs the same credits."""
    services.settings.max_in_flight = 10  # both runs on GPUs at once
    ids = {}
    for student in ("standard", "a2"):
        uid, h = make_user(f"{student}@example.com")
        client.get("/api/me", headers=h)
        before = bal(dburi, uid)
        r = client.post("/api/train", headers=h, json=blend(student, two_models(client, h), steps=12000,
                                                            student=student))
        assert r.status_code == 200, r.text
        ids[student] = r.json()["id"]
        assert before - bal(dburi, uid) == C.run_cost(12000, 2)
        assert dispatch(services) == ids[student]
        assert worker(client, "start", ids[student], services.gpu.submitted[-1][1]).status_code == 200
    # 21 minutes of training: past Standard's limit for 12,000 steps (about 18.5 minutes, slack
    # included), inside a2's (about 25).
    sql(dburi, "update runs set started_at = now() - interval '21 minutes', last_progress_at = now()")
    R.watchdog_once(services.db, services.gpu)
    assert run_row(dburi, ids["standard"])["status"] == "failed"
    assert run_row(dburi, ids["a2"])["status"] == "training"


def test_tone_bands_reach_the_queued_recipe(client, services, user, dburi):
    """The dashboard's Tone bands send band_weights; the hosted API keeps them for the worker."""
    uid, h = user
    a, b = two_models(client, h)
    body = blend("bands", [a, b])
    body["teachers"][0]["band_weights"] = [100, 30, 50]
    body["teachers"][1]["band_weights"] = [0, 70, 50]
    r = client.post("/api/train", headers=h, json=body)
    assert r.status_code == 200, r.text
    recipe = run_row(dburi, r.json()["id"])["recipe"]
    assert [t["band_weights"] for t in recipe["teachers"]] == [[100, 30, 50], [0, 70, 50]]
    body = blend("bands2", [a, b])
    for t in body["teachers"]:
        t["band_weights"] = [0, 50, 50]
    r = client.post("/api/train", headers=h, json=body)
    assert r.status_code == 400 and "Every tone band" in r.text
