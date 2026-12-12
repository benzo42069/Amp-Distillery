"""End-to-end test of the hosted worker against a fake API, on this machine.

    python -m distill.tests.test_worker                       # the first two .nam files in ~/NAM (DISTILL_TEACHERS)
    python -m distill.tests.test_worker --teachers a.nam b.nam --steps 500
    python -m distill.tests.test_worker --quick               # checks only, no training

Covers: request validation, a reused job token, a bad .nam and a 22 kHz DI (rejected with
a message), one full mix job (valid .nam uploaded, progress and snapshots relayed), and
a stop request mid-run (ends early, still uploads the best model).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from .. import validate as V
from .. import worker as W
from ..audio import write_wav
from ..teachers import LIBRARY as DEFAULT_TEACHERS  # ~/NAM, or DISTILL_TEACHERS
from .fake_api import FakeApi


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print(f"  ok  {msg}")


def raises(fn, text):
    try:
        fn()
    except ValueError as e:
        check(text in str(e), f"rejected: {e}")
        return
    raise AssertionError(f"expected a ValueError containing {text!r}")


def test_validate(nam: Path, tmp: Path):
    print("validate")
    ok = lambda t: "x.nam"  # noqa: E731
    base = dict(name="t", teachers=[dict(file="a", label="A", weight=1)])
    check(V.build_recipe(base, ok)["steps"] == 12000, "defaults fill in")
    raises(lambda: V.build_recipe(dict(base, name="../x"), ok), "short name")
    raises(lambda: V.build_recipe(dict(base, teachers=[]), ok), "at least one")
    raises(lambda: V.build_recipe(dict(base, teachers=[dict(label="A")] * 9), ok), "up to 8")
    raises(lambda: V.build_recipe(dict(base, teachers=[dict(label="A"), dict(label="A")]), ok), "unique")
    raises(lambda: V.build_recipe(dict(base, teachers=[dict(label="A", weight="nan")]), ok), "finite")
    raises(lambda: V.build_recipe(dict(base, teachers=[dict(label="A", weight=0)]), ok), "above zero")
    raises(lambda: V.build_recipe(dict(base, teachers=[dict(label="A", drive_db=99)]), ok), "Drive")
    raises(lambda: V.build_recipe(dict(base, input="di"), ok), "not allowed")
    check(V.build_recipe(dict(base, steps=10 ** 9), ok)["steps"] == V.MAX_STEPS, "steps clamped")
    V.check_nam(nam)
    check(True, f"{nam.name} passes check_nam")
    junk = tmp / "junk.nam"
    junk.write_text(json.dumps(dict(architecture="Transformer", config={}, weights=[])))
    raises(lambda: V.check_nam(junk), "not supported")
    junk.write_bytes(b"\x00" * 100)
    raises(lambda: V.check_nam(junk), "not JSON")
    big = tmp / "big.nam"
    big.write_bytes(b" " * (V.MAX_NAM_BYTES + 1))
    raises(lambda: V.check_nam(big), "larger than")
    mono = tmp / "mono.wav"
    write_wav(mono, np.zeros(48000, np.float32))
    V.check_di(mono)
    check(True, "48 kHz mono DI passes check_di")
    V.check_di(_stereo(tmp / "stereo.wav"))
    check(True, "48 kHz stereo DI passes check_di")
    raises(lambda: V.check_di(_stereo(tmp / "low.wav", rate=22050)), "between 44.1 and 192 kHz")
    long = tmp / "long.wav"
    write_wav(long, np.zeros(48000 * 241, np.float32))
    raises(lambda: V.check_di(long), "longer than")


def _stereo(p: Path, rate: int = 48000) -> Path:
    import struct
    frames = 4800
    data = b"\x00\x00" * 2 * frames
    fmt = struct.pack("<HHIIHH", 1, 2, rate, rate * 4, 4, 16)
    p.write_bytes(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE" + b"fmt " + struct.pack("<I", 16)
                  + fmt + b"data" + struct.pack("<I", len(data)) + data)
    return p


def job(api: FakeApi, run_id: str, request: dict, stop_at_step=None, token=None) -> dict:
    token = token or f"tok-{run_id}"
    api.add_run(run_id, token, request, stop_at_step)
    return W.run_job(dict(run_id=run_id, job_token=token, api_url=api.url))


def test_rejections(api: FakeApi, teachers: list[Path], tmp: Path):
    print("rejections")
    api.add_file("t0", teachers[0])
    req = dict(name="r", steps=100, teachers=[dict(file="t0", label="A")])
    r = job(api, "reuse", req)
    check(r["ok"], f"a 100-step job runs: {r.get('error', '')} {r.get('internal_error', '')}")
    api.add_file("sweep", W.HERE / "signals" / "T3K-sweep-v3.wav")
    r = job(api, "samefile", dict(req, input="sweep", validation_input="sweep"))
    check(r["ok"], f"the capture signal can also be the scoring DI: {r.get('error', '')} {r.get('internal_error', '')}")
    r2 = W.run_job(dict(run_id="reuse", job_token="tok-reuse", api_url=api.url))
    check(not r2["ok"] and "409" in r2["error"], "a used job token cannot start again")
    check(api.runs["reuse"]["done"] is not None, "first use reported done")
    r = W.run_job(dict(run_id="nope", job_token="x", api_url=api.url))
    check(not r["ok"] and "401" in r["error"], "unknown run is refused")

    bad = tmp / "bad.nam"
    bad.write_text(json.dumps(dict(architecture="WaveNet", config={}, weights=[], sample_rate=44100)))
    api.add_file("bad", bad)
    r = job(api, "badnam", dict(req, teachers=[dict(file="bad", label="A")]))
    check(not r["ok"] and "44100 Hz" in r["error"], f"44.1 kHz model rejected: {r['error']}")
    check(api.runs["badnam"]["done"]["ok"] is False, "failure reported to /worker/done")

    api.add_file("low", _stereo(tmp / "low.wav", rate=22050))
    r = job(api, "low", dict(req, input="low"))
    check(not r["ok"] and "44.1" in r["error"], f"22 kHz DI rejected: {r['error']}")
    r = job(api, "unknown", dict(req, teachers=[dict(file="t9", label="A")]))
    check(not r["ok"] and "Unknown file" in r["error"], "file id not in downloads is rejected")
    r = job(api, "path", dict(req, teachers=[dict(file="../../etc/passwd", label="A")]))
    check(not r["ok"] and "Unknown file" in r["error"], "path instead of id is rejected")


def _request(name, teachers, steps):
    return dict(name=name, mode="mix", student="standard", steps=steps,
                teachers=[dict(file=f"t{i}", label=p.stem[:32], weight=1) for i, p in enumerate(teachers)])


def test_full(api: FakeApi, teachers: list[Path], steps: int, out: Path):
    print(f"full job: {len(teachers)} teachers, {steps} steps")
    t0 = time.time()
    di = out.parent / "my-di.wav"
    write_wav(di, 0.1 * np.sin(np.linspace(0, 2000 * np.pi, 48000 * 3)).astype(np.float32))
    api.add_file("d0", di)
    junk = out.parent / "junk-di.wav"
    junk.write_bytes(b"not a wav")
    api.add_file("d1", junk)
    from distill import train as TR
    clips = TR.listen_clips(dict(_dir=str(out.parent), listen=[dict(path="/no/such.wav"), dict(file="x")]))
    present = [n for f, n in TR.LISTEN_CLIPS if (TR.LISTEN_DIR / f).is_file()]  # the clips are optional
    check([c["name"] for c in clips] == present, "missing local listening DIs are skipped")
    # d0 is also the scoring DI: it renders beside the capture signal, and its listening clip
    # reuses that render instead of rendering again after training.
    r = job(api, "full", dict(_request("e2e mix", teachers, steps), validation_input="d0",
                              listen=[dict(file="d0", name="My DI"), dict(file="d1", name="Broken")]))
    run = api.runs["full"]
    print(f"     {time.time() - t0:.0f} s, result {json.dumps({k: r[k] for k in ('ok', 'best_val_esr', 'steps_done', 'seconds')})}")
    check(r["ok"], f"job succeeded {r.get('error', '')}")
    check(run["done"]["ok"] and run["done"]["steps_done"] == steps, f"done reported all {steps} steps")
    check("e2e mix.nam" in run["uploaded"], "the .nam was uploaded")
    for f in ("report.json", "student.pt"):
        check(f in run["uploaded"], f"{f} uploaded")
    listen = json.loads((out / "full" / "report.json").read_text()).get("listen") or []
    names = [c["name"] for c in listen]
    check(names == ["My DI", *present],
          f"listening clips are the user's DI, then the built-in ones: {names}")
    from distill.audio import read_wav
    clip, _ = read_wav(out / "full" / listen[0]["tones"][0]["teacher"])
    check(len(clip) == 3 * 48000 and np.abs(clip).max() > 0.01, "the scoring DI's clip (reused render) is all 3 s, not silent")
    if len(teachers) > 1:
        labels = [x["label"] for x in listen[0].get("sources") or []]
        check(all([x["label"] for x in c.get("sources") or []] == [p.stem[:32] for p in teachers] for c in listen),
              f"every clip lists each amp alone as an A choice: {labels}")
        amp, _ = read_wav(out / "full" / listen[0]["sources"][0]["file"])
        check(len(amp) == len(clip) and np.abs(amp).max() > 0.01, "the scoring DI's amp preview is all 3 s, not silent")
    files = [f for c in listen for f in [c["input"]] + [c["tones"][0]["teacher"], c["tones"][0]["student"]]
             + [x["file"] for x in c.get("sources") or []]]
    check(all(f in run["uploaded"] for f in files), f"all {len(files)} listening previews uploaded")
    check(not any(f.startswith("preview-blend") or f == "preview-input.wav" for f in run["uploaded"]),
          "no previews on the capture sweep")
    V.check_nam(out / "full" / "e2e mix.nam")
    check(True, "uploaded .nam passes check_nam")
    phases = {p.get("phase") for p in run["progress"]}
    check({"training", "done"} <= phases, f"progress relayed through phases {sorted(phases)}")
    check(run["snapshots"] and run["target"] is not None, f"{len(run['snapshots'])} snapshots and the target relayed")
    live = run.get("live", [])
    steps = [f["step"] for f in live]
    check(len(live) >= 2 and steps == sorted(set(steps)) and all(len(f["y"]) == 512 for f in live),
          f"{len(live)} live frames relayed, each once, in order")
    check(not r["stopped"] and not r["timed_out"], "not stopped")


def test_stop(api: FakeApi, teachers: list[Path], stop_at: int, out: Path):
    print(f"stop: ask to stop at step {stop_at} of 12000")
    r = job(api, "stop", _request("e2e stop", teachers, 12000), stop_at_step=stop_at)
    run = api.runs["stop"]
    print(f"     result {json.dumps({k: r[k] for k in ('ok', 'stopped', 'best_val_esr', 'steps_done', 'seconds')})}")
    check(r["ok"] and r["stopped"], "job ended as stopped")
    check(r["steps_done"] < stop_at + 500, f"stopped soon after the request (step {r['steps_done']}, "
                                            f"stop sent at {run['stop_sent_at']})")
    check(r["best_val_esr"] is not None, "kept a best model")
    check("e2e stop.nam" in run["uploaded"], "the best model's .nam was uploaded")
    V.check_nam(out / "stop" / "e2e stop.nam")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teachers", nargs="+", type=Path)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--stop-at", type=int, default=200)
    ap.add_argument("--quick", action="store_true", help="validation and rejections only")
    ap.add_argument("--keep", action="store_true", help="keep the temp folder")
    a = ap.parse_args()
    teachers = a.teachers or sorted(DEFAULT_TEACHERS.rglob("*.nam"))[:2]
    if not teachers:
        raise SystemExit(f"No teachers: pass --teachers or put .nam files in {DEFAULT_TEACHERS}")
    sweep = W.HERE / "signals" / "T3K-sweep-v3.wav"
    if not sweep.is_file():  # the worker trains on the sweep in its image by default
        raise SystemExit(f"Needs the training sweep at {sweep} (see distill/signals/README.md).")
    tmp = Path(tempfile.mkdtemp(prefix="distill-worker-test-"))
    os.environ.setdefault("DISTILL_SCRATCH", str(tmp / "scratch"))
    api = FakeApi(tmp / "storage")
    try:
        test_validate(teachers[0], tmp)
        test_rejections(api, teachers, tmp)
        if not a.quick:
            for i, p in enumerate(teachers):
                api.add_file(f"t{i}", p)
            test_full(api, teachers, a.steps, tmp / "storage")
            test_stop(api, teachers, a.stop_at, tmp / "storage")
        left = list((tmp / "scratch").glob("job-*"))
        check(not left, "job folders cleaned up")
        print("all passed")
    finally:
        api.close()
        if not a.keep:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(f"kept {tmp}")


if __name__ == "__main__":
    main()
