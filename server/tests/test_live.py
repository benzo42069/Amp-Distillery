"""Live monitor frames: the worker posts light readings between snapshots; the API keeps the newest few."""
from server import runs as R
from server.tests.test_m3_runs import run_row, started, user, worker  # noqa: F401  (user is a fixture)


def frames(steps, n=512):
    return [dict(step=s, t=s / 10, esr=0.05, y=[0.001 * (i % 7) for i in range(n)]) for s in steps]


def test_live_frames_kept_validated_and_cleared(client, services, user, dburi):
    uid, h = user
    run_id, token, _ = started(client, services, user)
    snap = lambda q: client.get(f"/api/runs/first/snapshots?{q}", headers=h).json()

    assert worker(client, "progress", run_id, token, progress=dict(phase="training", step=10),
                  live=frames(range(2, 22, 2))).status_code == 200
    assert "live" not in snap("after=-1")  # only when asked for
    assert [f["step"] for f in snap("after=-1&live_after=-1")["live"]] == list(range(2, 22, 2))
    assert [f["step"] for f in snap("after=-1&live_after=14")["live"]] == [16, 18, 20]

    # A resend overlaps; the oldest fall off past LIVE_KEPT; bad frames are dropped, not stored.
    bad = [dict(step=100, y=["x"]), dict(step=101, y=[float("1e9")]), dict(step=102, y=[0.1] * (R.LIVE_POINTS + 1)),
           dict(step="103", y=[0.1]), dict(step=104, y=[]), dict(step=105, y=[True, False]), "junk"]
    worker(client, "progress", run_id, token, progress=dict(phase="training", step=80), live=frames(range(18, 80, 2)) + bad)
    got = snap("after=-1&live_after=-1")["live"]
    assert len(got) == R.LIVE_KEPT and got[-1]["step"] == 78 and [f["step"] for f in got] == sorted({f["step"] for f in got})
    assert all(len(f["y"]) == 512 and f["esr"] == 0.05 and f["t"] == f["step"] / 10 for f in got)
    assert worker(client, "progress", run_id, token, progress={}, live="nonsense").status_code == 200

    worker(client, "done", run_id, token, ok=False, error="boom")
    assert run_row(dburi, run_id)["live"] is None
    assert snap("after=-1&live_after=-1")["live"] == []
