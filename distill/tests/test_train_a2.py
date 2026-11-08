"""M2: short CPU training runs with synthetic teachers (as distill/bench.py makes them).

- a2-lite trains in mix and in morph mode, and every export passes _verify (torch vs the Rust
  renderer, inside train/export) and `nam-qualification check`;
- the exports are genuine A2 files (the exact official config);
- the monitor gets exact neuron contributions for A2;
- an A1 run gives exactly the same .nam weights as the same run with origin/main's code.

Needs the Rust renderer (built on first use). Takes about a minute and a half on a laptop CPU.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from distill import teachers as T
from distill import train as TR
from distill.audio import write_wav
from distill.bench import synthetic_teachers
from distill.student_a2 import A2Student
from distill.tests.test_student_a2 import check, failures

STEPS = 40


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("train_a2")
    teachers = synthetic_teachers(root, 2)
    t = np.arange(48000 * 4) / 48000
    rng = np.random.default_rng(0)
    x = 0.3 * np.sin(2 * np.pi * 110 * t * (1 + t)) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * t))
    write_wav(root / "di.wav", (x + 0.02 * rng.standard_normal(len(t))).astype(np.float32))
    return root, teachers


def recipe(root: Path, teachers, name: str, mode: str, student: str, **extra) -> Path:
    extra.setdefault("cache_dir", str(root / f"cache-{name}"))
    r = dict(name=name, mode=mode, student=student, steps=STEPS, batch=4, segment=4096, eval_every=20,
             device="cpu", seed=0, input=str(root / "di.wav"),
             teachers=[dict(path=str(p), weight=w, label=p.stem) for p, w in zip(teachers, (0.7, 0.3))], **extra)
    p = root / f"{name}.json"
    p.write_text(json.dumps(r))
    return p


def assert_genuine_a2(path: Path, preset: str, tmp: Path):
    d = json.loads(path.read_text())
    assert d["version"] == "0.7.0" and d["architecture"] == "WaveNet"
    assert d["config"] == A2Student(preset).config()
    assert failures(check(path, tmp)) == []


def test_a2_lite_mix(setup, tmp_path):
    root, teachers = setup
    run = TR.train(recipe(root, teachers, "mix-a2", "mix", "a2-lite"), root / "runs")
    report = json.loads((run / "report.json").read_text())
    assert report["student"] == "a2-lite" and len(report["log"]) == 2
    assert_genuine_a2(run / "mix-a2.nam", "a2-lite", tmp_path)
    # Monitor: every snapshot splits the output into one wave per neuron (23 layers x 3).
    target = json.loads((run / "snapshot-target.json").read_text())
    assert target["neurons"]["array"] == [0] * 69
    snaps = [json.loads(line) for line in (run / "snapshots.jsonl").read_text().splitlines()]
    assert snaps and all(len(s["neurons"]["h"]) == 69 and len(s["shares"]) == 2 for s in snaps)
    # The checkpoint reloads as the same A2 student.
    model, ck = TR.load_student(run)
    assert isinstance(model, A2Student) and ck["preset"] == "a2-lite"


def test_a2_full_mix(setup, tmp_path):
    """"A2-Full only" (offered on the dashboard): one A2-Full file, 184 neurons in the monitor."""
    root, teachers = setup
    run = TR.train(recipe(root, teachers, "mix-a2-full", "mix", "a2-full"), root / "runs")
    assert json.loads((run / "report.json").read_text())["student"] == "a2-full"
    assert_genuine_a2(run / "mix-a2-full.nam", "a2-full", tmp_path)
    snaps = [json.loads(line) for line in (run / "snapshots.jsonl").read_text().splitlines()]
    assert snaps and all(len(s["neurons"]["h"]) == 184 for s in snaps)


def test_a2_lite_morph(setup, tmp_path):
    root, teachers = setup
    run = TR.train(recipe(root, teachers, "morph-a2", "morph", "a2-lite",
                          exports=[dict(name="half", weights=[1, 1])]), root / "runs")
    for t in teachers:
        assert_genuine_a2(run / f"{t.stem}.nam", "a2-lite", tmp_path)
    assert_genuine_a2(run / "half.nam", "a2-lite", tmp_path)
    # A blend point exported later, from the saved checkpoint, is checked the same way.
    out = TR.export(run, [0.25, 0.75], "later.nam")
    assert_genuine_a2(out, "a2-lite", tmp_path)


def test_unknown_student_is_rejected(setup):
    root, teachers = setup
    with pytest.raises(ValueError, match="unknown student"):
        TR.load_recipe(recipe(root, teachers, "bad", "mix", "a2-huge"))


_RUN = """
import sys
from pathlib import Path
from distill.train import train
train(Path(sys.argv[1]), Path(sys.argv[2]))
"""


# Fields that hold wall-clock times or dates (they differ between any two runs), and the
# recipe's cache folder (each side renders its teachers into its own).
_CLOCK = {"seconds", "elapsed", "eta", "date", "created", "time", "cache_dir"}


def _strip_clock(v):
    if isinstance(v, dict):
        return {k: _strip_clock(x) for k, x in v.items() if k not in _CLOCK}
    if isinstance(v, list):
        return [_strip_clock(x) for x in v]
    return v


def _run_outputs(run: Path) -> dict:
    """Everything an A1 run leaves for the user and the monitor, minus clock readings."""
    out = {}
    for p in sorted(run.iterdir()):
        if p.suffix == ".nam" or p.name in ("report.json", "snapshot-target.json"):
            out[p.name] = _strip_clock(json.loads(p.read_text()))
        elif p.name == "snapshots.jsonl":
            out[p.name] = [_strip_clock(json.loads(line)) for line in p.read_text().splitlines()]
    return out


@pytest.mark.parametrize("mode", ["mix", "morph"])
def test_a1_run_unchanged_against_main(setup, tmp_path, mode):
    """The same A1 recipe trained by origin/main's code and by this branch's code leaves the
    same .nam files (config and weights), report, and monitor snapshots."""
    root, teachers = setup
    main = tmp_path / "main"
    # Not a skip: without origin/main this regression would silently stop being checked.
    added = subprocess.run(["git", "worktree", "add", "--detach", str(main), "origin/main"], cwd=T.REPO,
                           capture_output=True, text=True)
    assert added.returncode == 0, f"needs origin/main (run `git fetch origin main`): {added.stderr}"
    try:
        results = {}
        for label, code in (("main", main), ("branch", T.REPO)):
            name = f"a1-{mode}"
            r = recipe(root, teachers, name, mode, "nano", cache_dir=str(tmp_path / f"cache-{label}"))
            env = dict(os.environ, PYTHONPATH=str(code), DISTILL_RUNNER=str(T.ensure_runner()))
            subprocess.run([sys.executable, "-c", _RUN, str(r), str(tmp_path / label)], cwd=code, env=env,
                           check=True, capture_output=True)
            results[label] = _run_outputs(tmp_path / label / name)
        assert any(k.endswith(".nam") for k in results["main"])
        assert mode == "morph" or "snapshots.jsonl" in results["main"]
        assert results["branch"] == results["main"]
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(main)], cwd=T.REPO, capture_output=True)


def test_cli_and_dashboard_know_every_student():
    from distill import __main__ as cli
    from distill import validate as V
    assert cli.STUDENTS == TR.STUDENTS
    with pytest.raises(ValueError, match="Unknown model size"):
        V.build_recipe(dict(name="x", student="a2-huge", teachers=[dict(path="a.nam", weight=1, label="a")]),
                       lambda entry: str(entry["path"]))
