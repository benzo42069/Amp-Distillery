"""A1 export must stay byte-identical to `main` (the A2 work must not touch it).

Two checks, for every A1 preset and for a morph export:
- the exported JSON's SHA-256 equals a hash recorded from `main` (5d80999) for a fixed seed
  and a fixed export date;
- when git and `origin/main` are available, `main`'s own distill/student.py, loaded beside
  the current one, produces exactly the same bytes from the same weights (this half does not
  depend on torch's random number generator).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import subprocess
import sys

import pytest
import torch

from distill import student as S
from distill import teachers as T

# Recorded on main @ 5d80999 with torch 2.15 (CPU): seed 1234, date 2026-01-02 03:04:05.
GOLDEN = {
    "standard": "f640b723f8f9be14785121836e51a3dff71c83a07f9f81da97a28eb21be566be",
    "lite": "e45dadf8e3f990df93253c311ab5988b7d13acf7aa3f6afcbfea7b5e4b2f9f3e",
    "feather": "5d99c78e09e9b4a0ff418b3f5c240a13717371507ba55561ec4f6e0b665ce7f6",
    "nano": "1f647c25d6277ff4eb174cbe0c6250a72208cc2584c8b96463dd997e25cdf218",
    "nano-morph": "755b77b921f97b307a8ee041305b546128795f9640e808890aec537bd88cb28c",
}


class _FixedDate(dt.datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 1, 2, 3, 4, 5)


def _exports(mod) -> dict[str, bytes]:
    mod.datetime = _FixedDate
    out = {}
    for preset in ("standard", "lite", "feather", "nano"):
        torch.manual_seed(1234)
        out[preset] = json.dumps(mod.Student(preset).export(metadata=dict(name="golden"))).encode()
    torch.manual_seed(1234)
    m = mod.Student("nano", n_tones=3)
    out["nano-morph"] = json.dumps(m.export([0.2, 0.3, 0.5], metadata=dict(name="golden"))).encode()
    return out


def _golden_torch() -> bool:
    return torch.__version__.split("+")[0].split(".")[:2] == ["2", "15"]


def _main_source() -> str | None:
    try:
        return subprocess.run(["git", "show", "origin/main:distill/student.py"], cwd=T.REPO,
                              capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def test_some_a1_check_runs():
    """Never let both checks below skip silently: one of them must be able to run."""
    assert _golden_torch() or _main_source() is not None, (
        "neither torch 2.15 (golden hashes) nor origin/main (git) is available; "
        "run `git fetch origin main` so the A1 regression can be checked")


def test_a1_export_matches_recorded_main_hashes(monkeypatch):
    if not _golden_torch():
        pytest.skip(f"golden hashes were recorded with torch 2.15 (random init); this is {torch.__version__}")
    monkeypatch.setattr(S, "datetime", _FixedDate)
    got = {k: hashlib.sha256(v).hexdigest() for k, v in _exports(S).items()}
    assert got == GOLDEN


def test_a1_export_is_byte_identical_to_main_student_py(monkeypatch, tmp_path):
    src = _main_source()
    if src is None:
        pytest.skip("git or origin/main not available (test_some_a1_check_runs guards against both skipping)")
    path = tmp_path / "student_main.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("student_main", path)
    main = importlib.util.module_from_spec(spec)
    sys.modules["student_main"] = main
    try:
        spec.loader.exec_module(main)
        monkeypatch.setattr(S, "datetime", _FixedDate)
        assert _exports(S) == _exports(main)
    finally:
        sys.modules.pop("student_main", None)
