"""Fixes from the 2026-11-06 audit that the older milestone tests don't cover."""
import pytest

from distill import worker as W
from server import ops as O

from .test_m3_runs import nam_bytes, run_row, sql, started, upload, worker
from .test_m5_launch import finished_run, stored_files


@pytest.fixture
def user(client, make_user):
    uid, h = make_user("audit@example.com")
    client.get("/api/me", headers=h)
    return uid, h


# S8: signed-URL tokens never reach logs or the database.
def test_worker_redacts_query_strings():
    text = repr(RuntimeError("PUT https://x.supabase.co/storage/v1/object/upload/sign/a.nam?token=eyJsecret failed"))
    assert "eyJsecret" not in W.redact(text) and "a.nam?…" in W.redact(text)


def test_internal_error_is_redacted(client, services, user, dburi):
    run_id, token, _ = started(client, services, user)
    worker(client, "done", run_id, token, ok=False, error="Something went wrong on our side.",
           internal_error="InvalidURL('https://h/o/a b.nam?token=eyJsecret')")
    assert "eyJsecret" not in (run_row(dburi, run_id)["internal_error"] or "")


# S9: only the current asset version is cached for a year.
def test_only_current_version_is_immutable(client, services):
    v = client.get("/app").text.split("site.css?v=")[1].split('"')[0]
    assert "immutable" in client.get(f"/site.css?v={v}").headers["cache-control"]
    assert client.get("/site.css?v=made-up").headers["cache-control"] == "no-cache"


# S10a: /healthz says whether it's up, not how busy it is, unless asked with the key.
def test_healthz_hides_counts(client, services):
    assert set(client.get("/healthz").json()) <= {"ok", "database", "dispatcher"}
    services.settings.health_key = "k" * 32
    assert "queued" not in client.get("/healthz", headers={"x-health-key": "wrong"}).json()
    assert "queued" in client.get("/healthz", headers={"x-health-key": "k" * 32}).json()


# S10e: files whose delete failed during account deletion are retried by the sweep.
def test_failed_account_deletes_are_retried(client, services, user, dburi, monkeypatch):
    uid, h = user
    finished_run(client, services, user)
    real = services.storage.delete
    monkeypatch.setattr(services.storage, "delete", lambda *a: (_ for _ in ()).throw(RuntimeError("storage down")))
    assert client.request("DELETE", "/api/account", headers=h, json={"confirm": "DELETE"}).status_code == 200
    assert sql(dburi, "select count(*) from pending_deletes")[0][0] > 0
    assert any(uid in p for p in stored_files(services))
    monkeypatch.setattr(services.storage, "delete", real)
    assert O.sweep_pending_deletes(services.db, services.storage) > 0
    assert sql(dburi, "select count(*) from pending_deletes")[0][0] == 0
    assert not any(uid in p for p in stored_files(services))


# B8f: steps_done is the last step trained, not the last evaluation.
def test_worker_last_step(tmp_path):
    (tmp_path / "progress.json").write_text('{"step": 1234}')
    assert W._last_step(tmp_path) == 1234
    (tmp_path / "progress.json").write_text('{"step": true}')
    assert W._last_step(tmp_path) == 0


# B2: a finished run keeps its monitor history until the output sweep.
def test_sweep_clears_snapshots(client, services, user, dburi):
    run_id = finished_run(client, services, user)
    sql(dburi, "insert into run_snapshots (run_id, seq, data) values (%s, 1, '{}')", (run_id,))
    sql(dburi, "update runs set finished_at = now() - interval '40 days' where id = %s", (run_id,))
    assert O.sweep_outputs(services.db, services.storage) == 1
    assert sql(dburi, "select count(*) from run_snapshots where run_id = %s", (run_id,))[0][0] == 0


# B1: runs that couldn't finish inside the RunPod execution timeout are refused before credits are held.
def test_runs_longer_than_the_gpu_timeout_are_refused(client, services, user):
    from .test_m3_runs import blend, two_models
    uid, h = user
    a, b = two_models(client, h)
    services.settings.runpod_timeout_s = 600
    r = client.post("/api/train", headers=h, json=blend("long", [a, b]))
    assert r.status_code == 400 and "longer than our GPUs allow" in r.text
    services.settings.runpod_timeout_s = 4000
    assert client.post("/api/train", headers=h, json=blend("long", [a, b])).status_code == 200


def test_a2_runs_are_measured_against_the_gpu_timeout_at_their_own_speed(client, services, user):
    """An "a2" run trains two sizes, so it needs more GPU time than the same Standard run: with
    a 25-minute timeout, 12,000 steps fit as Standard (about 20 minutes) but not as a2 (about 26)."""
    from .test_m3_runs import blend, two_models
    uid, h = user
    a, b = two_models(client, h)
    services.settings.runpod_timeout_s = 1500
    r = client.post("/api/train", headers=h, json=blend("a2", [a, b], steps=12000, student="a2"))
    assert r.status_code == 400 and "longer than our GPUs allow" in r.text
    r = client.post("/api/train", headers=h, json=blend("std", [a, b], steps=12000, student="standard"))
    assert r.status_code == 200, r.text


def test_every_offered_run_fits_a_65_minute_timeout():
    """A 65-minute floor (live RUNPOD_TIMEOUT_S is 12000, so this leaves lots of room): the longest run the page offers, a2 at 30,000 steps with
    8 teachers, must pass the API's check at the GPU-measured A2 step cost."""
    from distill.worker import GRACE, time_limit
    from server.runs import TRANSFER_SLACK_S
    need = lambda student: time_limit(30000, 8, student) + GRACE + TRANSFER_SLACK_S
    assert max(need(s) for s in ("a2", "a2-full", "a2-lite", "standard", "lite", "feather", "nano")) == need("a2")
    assert need("a2") <= 65 * 60


# B3 / B4: DIs with a lying header or broken float samples are refused at upload.
def _wav(path, data: bytes, tag=1, channels=1, rate=48000, bits=16, align=None, declared=None):
    import struct
    align = channels * bits // 8 if align is None else align
    fmt = struct.pack("<HHIIHH", tag, channels, rate, rate * align, align, bits)
    n = len(data) if declared is None else declared
    path.write_bytes(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt
                     + b"data" + struct.pack("<I", n) + data)
    return path


def test_di_checks(tmp_path):
    import numpy as np
    from distill import validate as V
    ok = _wav(tmp_path / "ok.wav", np.zeros(48000, "<i2").tobytes())
    V.check_di(ok)
    with pytest.raises(ValueError, match="header is damaged"):  # stereo 16-bit claiming 1-byte frames
        V.check_di(_wav(tmp_path / "a.wav", np.zeros(9600, "<i2").tobytes(), channels=2, align=1))
    with pytest.raises(ValueError, match="header is damaged"):  # 5 min at 44.1k mono claiming 4-byte frames
        V.check_di(_wav(tmp_path / "b.wav", b"\0" * 2 * 44100 * 300, rate=44100, align=4))
    with pytest.raises(ValueError, match="longer than 4 minutes"):
        V.check_di(_wav(tmp_path / "c.wav", b"\0" * 2 * 44100 * 300, rate=44100))
    nan = np.zeros(48000, "<f4"); nan[1234] = np.nan
    with pytest.raises(ValueError, match="NaN or infinity"):
        V.check_di(_wav(tmp_path / "d.wav", nan.tobytes(), tag=3, bits=32))
    inf = np.zeros(4800, "<f8"); inf[-1] = np.inf
    with pytest.raises(ValueError, match="NaN or infinity"):
        V.check_di(_wav(tmp_path / "e.wav", inf.tobytes(), tag=3, bits=64))
    V.check_di(_wav(tmp_path / "f.wav", np.full(48000, 0.5, "<f4").tobytes(), tag=3, bits=32))
    # A data chunk that claims more than the file holds is measured by what's there.
    V.check_di(_wav(tmp_path / "g.wav", np.zeros(4800, "<f4").tobytes(), tag=3, bits=32, declared=10**9))


# S5: every page runs under a CSP with no inline scripts, so each page's code is its own file.
@pytest.mark.parametrize("page", ["/", "/reset.html", "/credits.html", "/account.html", "/app"])
def test_pages_have_no_inline_scripts(client, page):
    import re
    r = client.get(page)
    assert r.status_code == 200
    assert "script-src 'self'" in r.headers["content-security-policy"]
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", r.text), page
    for src in re.findall(r'<script[^>]*src="([^"]+)"', r.text):
        assert client.get(src).status_code == 200, src


def test_retired_site_points_to_local_dashboard(client):
    html = client.get("/").text
    assert "python -m distill dashboard" in html
    assert "github.com/benzo42069/Amp-Distillery" in html
    assert "<form" not in html and "/auth.js" not in html
    assert client.get("/index.js").status_code == 404


# B5: a run that hit its time limit says so, rather than looking like a normal finish.
def test_time_limit_is_explained(client, services, user, dburi):
    uid, h = user
    run_id, token, _ = started(client, services, user, steps=2000)
    ups = worker(client, "uploads", run_id, token, files=[dict(name="first.nam", size=1)]).json()["uploads"]
    client.put(ups["first.nam"], content=nam_bytes())
    worker(client, "done", run_id, token, ok=True, steps_done=1200, timed_out=True, files=["first.nam"])
    d = client.get("/api/runs/first", headers=h).json()
    assert d["summary"]["timed_out"] and d["summary"]["steps_done"] == 1200
    assert "Hit its time limit at 1,200 of 2,000 steps" in d["log"]


def test_di_with_two_data_or_fmt_chunks_is_refused(tmp_path):
    import struct
    import numpy as np
    from distill import validate as V
    fmt = struct.pack("<HHIIHH", 1, 1, 48000, 96000, 2, 16)
    fmt1 = struct.pack("<HHIIHH", 1, 1, 48000, 48000, 1, 16)
    small, big = np.zeros(500, "<i2").tobytes(), b"\0" * 2 * 48000 * 300
    def wav(name, chunks):
        body = b"WAVE" + b"".join(c + struct.pack("<I", len(d)) + d for c, d in chunks)
        (tmp_path / name).write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
        return tmp_path / name
    with pytest.raises(ValueError, match="header is damaged"):
        V.check_di(wav("a.wav", [(b"fmt ", fmt), (b"data", small), (b"data", big)]))
    with pytest.raises(ValueError, match="header is damaged"):
        V.check_di(wav("b.wav", [(b"fmt ", fmt), (b"data", small), (b"fmt ", fmt1)]))
    V.check_di(wav("c.wav", [(b"fmt ", fmt), (b"LIST", b"abcd"), (b"data", small)]))


# B7: a run whose done post was lost is finished from storage, charged for what it trained.
@pytest.mark.parametrize("with_report", [True, False])
def test_lost_done_post_is_recovered_and_charged(client, services, user, dburi, with_report):
    import json
    from server import runs as R
    from .test_m3_runs import bal
    uid, h = user
    run_id, token, _ = started(client, services, user, steps=2000)
    worker(client, "progress", run_id, token, progress=dict(phase="training", step=100))
    files = [dict(name="first.nam", size=1)] + ([dict(name="report.json", size=1)] if with_report else [])
    ups = worker(client, "uploads", run_id, token, files=files).json()["uploads"]
    client.put(ups["first.nam"], content=nam_bytes())
    if with_report:
        client.put(ups["report.json"], content=json.dumps(dict(best_mean_val_esr=0.02, log=[dict(step=1500, val_esr=[0.02])])))
    services.gpu.states["job-1"] = ("COMPLETED", "")
    assert R.watchdog_once(services.db, services.gpu, services.storage) == []  # done post may still come
    sql(dburi, "update runs set last_progress_at = now() - interval '3 minutes' where id = %s", (run_id,))
    did = R.watchdog_once(services.db, services.gpu, services.storage)
    assert any("from storage" in d for d in did), did
    row = run_row(dburi, run_id)
    assert row["status"] == "done" and row["steps_done"] == (1500 if with_report else 2000)
    assert bal(dburi, uid) == 34000 - ((1500 if with_report else 2000) + 2000)


def test_lost_done_post_of_the_wrong_size_is_refunded_at_once(client, services, user, dburi):
    """An old worker trained an A2 run as Standard and its done post was lost: the watchdog
    refunds it straight away with the wrong-size message instead of delivering it."""
    import json
    from server import runs as R
    from .test_m3_runs import bal
    uid, h = user
    run_id, token, _ = started(client, services, user, steps=2000)
    worker(client, "progress", run_id, token, progress=dict(phase="training", step=100))
    files = [dict(name="first.nam", size=1), dict(name="report.json", size=1)]
    ups = worker(client, "uploads", run_id, token, files=files).json()["uploads"]
    client.put(ups["first.nam"], content=nam_bytes())
    client.put(ups["report.json"], content=json.dumps(dict(student="standard", best_mean_val_esr=0.02)))
    services.gpu.states["job-1"] = ("COMPLETED", "")
    sql(dburi, "update runs set last_progress_at = now() - interval '3 minutes' where id = %s", (run_id,))
    R.watchdog_once(services.db, services.gpu, services.storage)
    row = run_row(dburi, run_id)
    assert row["status"] == "failed" and "wrong model size" in row["error"]
    assert bal(dburi, uid) == 34000


def test_finished_runs_keep_a_thinned_replay(client, services, user, dburi):
    run_id, token, _ = started(client, services, user, steps=2000)
    for seq in range(50):
        sql(dburi, "insert into run_snapshots (run_id, seq, data) values (%s, %s, '{}')", (run_id, seq))
    ups = worker(client, "uploads", run_id, token, files=[dict(name="first.nam", size=1)]).json()["uploads"]
    client.put(ups["first.nam"], content=nam_bytes())
    worker(client, "done", run_id, token, ok=True, steps_done=2000, files=["first.nam"])
    seqs = [s for (s,) in sql(dburi, "select seq from run_snapshots where run_id = %s and seq >= 0 order by seq", (run_id,))]
    assert 15 <= len(seqs) <= 20 and seqs[0] == 0 and seqs[-1] == 49


def test_gpu_brake_is_explained(client, services, user, dburi):
    from server import runs as R
    from .test_m3_runs import blend, two_models
    uid, h = user
    a, b = two_models(client, h)
    client.post("/api/train", headers=h, json=blend("braked", [a, b]))
    assert R.dispatch_once(services.db, services.gpu, 5, max_daily_steps=1) is not None  # nothing used yet
    sql(dburi, "update runs set status = 'cancelled', finished_at = now() where status <> 'queued'")
    client.post("/api/train", headers=h, json=blend("braked 2", [a, b]))
    sql(dburi, "update runs set status = 'done', started_at = now(), steps_done = 2000 where name = 'braked'")
    assert R.dispatch_once(services.db, services.gpu, 5, max_daily_steps=1) is None
    assert "today's GPU limit" in client.get("/api/runs/braked 2", headers=h).json()["log"]
    R._brake_on[0] = 0.0


# S2: a made-up job token is refused before the body is read or parsed.
def test_fake_worker_token_is_refused_before_parsing(client, services):
    r = client.post("/worker/progress", content=b"{not json" + b" " * 100_000,
                    headers={"Authorization": "Bearer made-up", "Content-Type": "application/json"})
    assert r.status_code == 403


def test_social_buttons_follow_auth_providers(client, services):
    assert client.get("/api/config").json()["providers"] == []
    services.settings.auth_providers = frozenset({"google"})
    assert client.get("/api/config").json()["providers"] == ["google"]
    assert client.get("/api/config").json()["google_client_id"] == ""
    services.settings.google_client_id = "123-abc.apps.googleusercontent.com"
    assert client.get("/api/config").json()["google_client_id"] == "123-abc.apps.googleusercontent.com"
    services.settings.auth_providers = frozenset()
    assert client.get("/api/config").json()["google_client_id"] == ""  # no button, no id


def test_csp_allows_google_sign_in_only_when_used():
    from server.routes_ops import content_security_policy as csp
    off, on = csp("https://x.supabase.co"), csp("https://x.supabase.co", google=True)
    assert "accounts.google.com" not in off
    assert "script-src 'self' https://static.cloudflareinsights.com https://accounts.google.com/gsi/client" in on
    assert "frame-src https://accounts.google.com/gsi/" in on and "https://accounts.google.com/gsi/style" in on
    assert "frame-ancestors 'none'" in on


# A deleted upload whose file storage won't delete is retried too, not left behind for good.
def test_failed_upload_deletes_are_retried(client, services, user, dburi, monkeypatch):
    uid, h = user
    a = upload(client, h, "a.nam", nam_bytes("A")).json()["id"]
    real = services.storage.delete
    monkeypatch.setattr(services.storage, "delete", lambda *a: (_ for _ in ()).throw(RuntimeError("storage down")))
    assert client.delete(f"/api/uploads/{a}", headers=h).json() == dict(ok=True)
    assert sql(dburi, "select bucket, path from pending_deletes") == [("uploads", f"{uid}/{a}.nam")]
    assert f"uploads/{uid}/{a}.nam" in stored_files(services)
    monkeypatch.setattr(services.storage, "delete", real)
    assert O.sweep_pending_deletes(services.db, services.storage) == 1
    assert f"uploads/{uid}/{a}.nam" not in stored_files(services)


def test_upload_delete_survives_a_failing_queue(client, services, user, dburi, monkeypatch):
    _, h = user
    a = upload(client, h, "a.nam", nam_bytes("A")).json()["id"]
    monkeypatch.setattr(services.storage, "delete", lambda *a: (_ for _ in ()).throw(RuntimeError("storage down")))
    monkeypatch.setattr(O, "_queue_deletes", lambda *a: (_ for _ in ()).throw(RuntimeError("db down")))
    assert client.delete(f"/api/uploads/{a}", headers=h).json() == dict(ok=True)


def test_sweep_leaves_an_upload_that_finished_meanwhile(client, services, user, dburi):
    uid, h = user
    a = upload(client, h, "Late.nam", nam_bytes("late")).json()["id"]
    sql(dburi, "update uploads set validated = false, created_at = now() - interval '2 days' where id = %s", (a,))

    class FinishesMeanwhile:  # the upload completes between the sweep's select and its delete
        def __init__(self, db):
            self.db = db

        def all(self, *a):
            rows = self.db.all(*a)
            sql(dburi, "update uploads set validated = true where id = %s", (rows[0]["id"],))
            return rows

        def __getattr__(self, name):
            return getattr(self.db, name)

    O.sweep_orphans(FinishesMeanwhile(services.db), services.storage)
    assert f"uploads/{uid}/{a}.nam" in stored_files(services)
    assert sql(dburi, "select count(*) from pending_deletes")[0][0] == 0


def test_a_failed_put_leaves_no_file(client, services, user, monkeypatch):
    uid, h = user
    real = services.storage.put

    def stored_then_failed(*a, **k):
        real(*a, **k)
        raise RuntimeError("timed out reading the reply")
    monkeypatch.setattr(services.storage, "put", stored_then_failed)
    assert upload(client, h, "a.nam", nam_bytes("A")).status_code == 503
    assert not any(p.startswith(f"uploads/{uid}/") for p in stored_files(services))


def test_an_upload_replaced_while_storing_leaves_no_file(client, services, user, dburi, monkeypatch):
    uid, h = user
    real = services.storage.put

    def replaced_meanwhile(bucket, path, *a, **k):
        real(bucket, path, *a, **k)
        sql(dburi, "delete from uploads where storage_path = %s", (path,))
    monkeypatch.setattr(services.storage, "put", replaced_meanwhile)
    assert upload(client, h, "a.nam", nam_bytes("A")).status_code == 503
    assert not any(p.startswith(f"uploads/{uid}/") for p in stored_files(services))
