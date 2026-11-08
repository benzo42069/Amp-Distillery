"""M4: the A2 size reaches the product (dashboard menu, CLI, validate.py, worker.py).

Fast checks, no training: every surface offers the same sizes, "a2" is accepted end to end, and
the worker gives an "a2" run (two sizes trained at once) a longer time limit. (The price is
unchanged: server/tests/test_m3_runs.py checks it with the watchdog.)
"""
from __future__ import annotations

import json
import re

import pytest

from distill import __main__ as cli
from distill import train as TR
from distill import validate as V
from distill import worker as W
from distill.teachers import REPO

STATIC = REPO / "distill" / "static"


def menu_options() -> list[str]:
    html = (STATIC / "index.html").read_text()
    select = re.search(r'<select id="student".*?</select>', html, re.S).group(0)
    return re.findall(r'<option value="([^"]+)"', select)


def test_dashboard_menu_offers_exactly_the_validated_sizes():
    assert sorted(menu_options()) == sorted(V.STUDENTS)
    assert set(V.STUDENTS) <= set(TR.STUDENTS) and set(TR.STUDENTS) == set(cli.STUDENTS)
    html = (STATIC / "index.html").read_text()
    assert '<option value="a2" selected>A2 (plugins, recommended)</option>' in html and "pedals, e.g. Nano" in html
    js = (STATIC / "app.js").read_text()
    for s in V.STUDENTS:  # every menu entry has a hint and a display name
        assert re.search(rf'(\b{s}|"{s}"): "', js), s


def test_a2_is_the_default():
    html = (STATIC / "index.html").read_text()
    select = re.search(r'<select id="student".*?</select>', html, re.S).group(0)
    assert re.findall(r'<option value="([^"]+)" selected>', select) == ["a2"]
    r = V.build_recipe(dict(name="x", teachers=[dict(path="a.nam", weight=1, label="a")]), lambda e: e["path"])
    assert r["student"] == "a2"
    assert TR.DEFAULTS["student"] == "a2"


def test_validate_accepts_a2():
    r = V.build_recipe(dict(name="x", student="a2", teachers=[dict(path="a.nam", weight=1, label="a")]),
                       lambda e: e["path"])
    assert r["student"] == "a2"


@pytest.mark.parametrize("student", ["a2-lite", "a2-full"])
def test_single_a2_sizes_are_offered(student):
    """The dashboard and hosted API also offer one A2 size on its own, next to the release layout."""
    r = V.build_recipe(dict(name="x", student=student, teachers=[dict(path="a.nam", weight=1, label="a")]),
                       lambda e: e["path"])
    assert r["student"] == student
    html = (STATIC / "index.html").read_text()
    group = re.search(r'<optgroup label="A2 \(NAM plugin\)">.*?</optgroup>', html, re.S).group(0)
    assert re.findall(r'<option value="([^"]+)"', group) == ["a2", "a2-full", "a2-lite"]
    js = (STATIC / "app.js").read_text()
    hints = re.search(r"const STUDENT_HINTS = \{.*?\n\};", js, re.S).group(0)
    assert "Slim knob does nothing" in re.search(rf'"{student}": "[^"]*"', hints).group(0)


def test_single_a2_sizes_train_faster_than_a2():
    # On the GPU the single sizes train at about Standard speed; "a2" (both sizes) is slower.
    assert W.time_limit(30000, 8, "a2-lite") <= W.time_limit(30000, 8, "a2-full") < W.time_limit(30000, 8, "a2")


def test_unknown_size_is_refused():
    with pytest.raises(ValueError, match="Unknown model size"):
        V.build_recipe(dict(name="x", student="a2-huge", teachers=[dict(path="a.nam", weight=1, label="a")]),
                       lambda e: e["path"])


def test_worker_time_limit_by_size():
    base = W.time_limit(12000, 2)
    assert W.time_limit(12000, 2, "standard") == base
    for s in ("lite", "feather", "nano"):
        assert W.time_limit(12000, 2, s) == base
    # Only the training part scales; rendering the teachers and the fixed overhead do not.
    train_part = 1.5 * 12000 / W.STEPS_PER_SECOND
    assert W.time_limit(12000, 2, "a2") == pytest.approx(base + train_part * (W.STEP_COST["a2"] - 1))
    for s in ("a2-full", "a2-lite"):
        assert W.time_limit(12000, 2, s) == pytest.approx(base + train_part * (W.STEP_COST[s] - 1))


def test_cli_train_student_overrides_the_recipe(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(TR, "train", lambda recipe, out, steps, student: seen.update(student=student))
    cli.main(["train", str(tmp_path / "r.json"), "--student", "a2"])
    assert seen == dict(student="a2")
    with pytest.raises(SystemExit):
        cli.main(["train", str(tmp_path / "r.json"), "--student", "a2-huge"])


def test_train_rejects_an_unknown_override(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps(dict(name="x", mode="mix", teachers=[dict(path="a.nam", weight=1)])))
    with pytest.raises(ValueError, match="unknown student"):
        TR.train(p, tmp_path / "runs", student="a2-huge")


def test_override_replaces_the_recipes_size_before_it_is_checked(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps(dict(name="x", mode="mix", student="old-size", teachers=[dict(path="a.nam")])))
    with pytest.raises(ValueError, match="unknown student 'old-size'"):
        TR.load_recipe(p)
    assert TR.load_recipe(p, "a2")["student"] == "a2"
