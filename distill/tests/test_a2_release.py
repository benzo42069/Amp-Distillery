"""M3: the official A2 release layout (A2_SPEC.md §6).

The "a2" student trains A2-Lite and A2-Full together in one run on the same teacher renders
and exports one SlimmableContainer [{0.5, A2-Lite}, {1.0, A2-Full}], version 0.7.0, with
metadata and weights_hash on the container only. Checked here:

- `nam-qualification check` passes on every width and dial position (export runs it too);
- each width plays its own trained submodel (torch vs the Rust renderer, per width);
- the file loads through teachers.describe and imports back as the same weights;
- fused training (one block-diagonal network) matches the sizes run separately;
- each size keeps its own best checkpoint.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from distill import teachers as T
from distill import train as TR
from distill.student_a2 import A2_VERSION, WEIGHT_COUNTS, A2Pack, A2Student, UnsupportedA2Feature, weights_hash
from distill.tests.test_student_a2 import HERE, check, failures, render, signal, stream
from distill.tests.test_train_a2 import recipe, setup  # noqa: F401  (the shared synthetic teachers)


def assert_release(path: Path, tmp: Path) -> dict:
    """The exact official container layout, passing `check` on every width and dial position."""
    d = json.loads(path.read_text())
    assert list(d) == ["version", "metadata", "architecture", "config", "weights", "sample_rate"]
    assert d["version"] == A2_VERSION and d["architecture"] == "SlimmableContainer"
    assert d["weights"] == [] and d["sample_rate"] == 48000
    subs = d["config"]["submodels"]
    assert [s["max_value"] for s in subs] == [0.5, 1.0]
    for s, preset in zip(subs, ("a2-lite", "a2-full")):
        m = s["model"]
        assert m["version"] == A2_VERSION and m["architecture"] == "WaveNet" and m["sample_rate"] == 48000
        assert m["config"] == A2Student(preset).config()
        assert len(m["weights"]) == WEIGHT_COUNTS[preset]
        assert list(m["metadata"]) == ["date"]  # user/training metadata on the container only
    assert d["metadata"]["weights_hash"] == weights_hash(d)
    result = check(path, tmp)
    assert failures(result) == []
    assert result["container_width_count"] == 2
    dials = result["widths"][0]["dial_selection"]
    assert [(x["dial_value"], x["actual_index"]) for x in dials] == [(0.0, 0), (0.5, 1)]
    return d


def assert_each_width_plays_its_own_model(path: Path, pack: A2Pack, mix, tmp: Path):
    x = signal(12000, seed=3)
    outs = [render(path, x, tmp, width=w) for w in range(2)]
    for w, (sub, y) in enumerate(zip(pack.subs, outs)):
        assert np.max(np.abs(y - stream(sub, x, mix))) <= 1e-5, f"width {w}"
    assert np.max(np.abs(outs[0] - outs[1])) > 1e-3  # two different models, not one twice


def test_release_mix(setup, tmp_path):
    root, teachers = setup
    run = TR.train(recipe(root, teachers, "mix-release", "mix", "a2"), root / "runs")
    path = run / "mix-release.nam"
    d = assert_release(path, tmp_path)
    assert d["metadata"]["name"] == "mix-release" and d["metadata"]["training"]["mode"] == "mix"
    pack, ck = TR.load_student(run)
    assert isinstance(pack, A2Pack) and ck["preset"] == "a2"
    assert_each_width_plays_its_own_model(path, pack, None, tmp_path)
    # Loads like any other model in the library.
    info = T.describe(path)
    assert (info["architecture"], info["widths"], info["sample_rate"], info["name"]) == \
        ("SlimmableContainer", 2, 48000, "mix-release")
    # Imports back as exactly the trained weights.
    back = A2Pack.from_nam(d)
    assert back.sizes == ["a2-lite", "a2-full"] and back.max_values == [0.5, 1.0]
    for a, b in zip(back.subs, pack.subs):
        assert a.export_weights() == b.export_weights()
    # Per-size scores, and each size keeps its own best (not the step where Full was best).
    report = json.loads((run / "report.json").read_text())
    by_size = report["best_mean_val_esr_by_size"]
    for size in ("a2-lite", "a2-full"):
        assert by_size[size] == min(float(np.mean(e["val_esr_by_size"][size])) for e in report["log"])
    assert report["best_mean_val_esr"] == by_size["a2-full"]
    assert all(e["val_esr"] == e["val_esr_by_size"]["a2-full"] for e in report["log"])


def test_release_morph(setup, tmp_path):
    root, teachers = setup
    run = TR.train(recipe(root, teachers, "morph-release", "morph", "a2",
                          exports=[dict(name="half", weights=[1, 1])]), root / "runs")
    pack, _ = TR.load_student(run)
    for t in teachers:
        assert_release(run / f"{t.stem}.nam", tmp_path)
    assert_release(run / "half.nam", tmp_path)
    assert_each_width_plays_its_own_model(run / "half.nam", pack, [0.5, 0.5], tmp_path)
    out = TR.export(run, [0.25, 0.75], "later.nam")
    assert_release(out, tmp_path)


def test_per_size_best_checkpoints():
    """Each size keeps the weights of its own best evaluation: here Lite is best at the first
    evaluation and Full at the last, and the saved pack holds exactly those weights."""
    pack = A2Pack()
    scores = {"a2-lite": [0.1, 0.3, 0.2], "a2-full": [0.5, 0.4, 0.3]}
    best, states = [(float("inf"), None)] * 2, []
    for i in range(3):
        with torch.no_grad():
            for p in pack.parameters():
                p += 0.01
        states.append({k: v.clone() for k, v in pack.state_dict().items()})
        best = [TR.keep_best(b, scores[name][i], m) for b, name, m in zip(best, pack.sizes, pack.subs)]
    assert [b for b, _ in best] == [0.1, 0.3]
    combined = TR.pack_state(best)
    assert set(combined) == set(pack.state_dict())
    for k, v in combined.items():
        assert torch.equal(v, (states[0] if k.startswith("subs.0.") else states[2])[k]), k
    pack.load_state_dict(combined)


@pytest.mark.parametrize("n_tones", [0, 3])
def test_fused_training_matches_separate_sizes(n_tones):
    torch.manual_seed(0)
    pack = A2Pack(n_tones=n_tones)
    with torch.no_grad():
        for p in pack.parameters():  # non-zero tone embeddings too
            p += 0.05 * torch.randn_like(p)
    assert pack.fusable
    x = torch.randn(2, 2048 + pack.receptive_field - 1)
    mix = torch.softmax(torch.randn(2, 3), -1) if n_tones else None
    fused = pack.outputs(x, mix)
    separate = [m(x, mix) for m in pack.subs]
    for a, b in zip(fused, separate):
        assert torch.allclose(a, b, atol=1e-6)
    t = torch.randn(2, 2048)
    params = list(pack.parameters())
    g1 = torch.autograd.grad(sum(TR.esr(y, t) for y in fused), params, allow_unused=True)
    g2 = torch.autograd.grad(sum(TR.esr(y, t) for y in separate), params, allow_unused=True)
    for (name, _), a, b in zip(pack.named_parameters(), g1, g2):
        assert (a is None) == (b is None), name
        if a is not None:
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-7), name


def test_official_release_imports():
    d = json.loads((HERE / "upstream_a2_random.nam").read_text())
    pack = A2Pack.from_nam(d)
    assert pack.sizes == ["a2-lite", "a2-full"] and pack.max_values == [0.5, 1.0]
    # Its weights_hash is the trainer's own; ours computes the same value.
    assert weights_hash(d) == d["metadata"]["weights_hash"]


def test_release_import_rejects_bad_containers():
    d = json.loads((HERE / "upstream_a2_random.nam").read_text())
    bad = json.loads(json.dumps(d))
    bad["config"]["submodels"][0]["max_value"] = 1.0
    with pytest.raises(ValueError, match="rise strictly"):
        A2Pack.from_nam(bad)
    bad = json.loads(json.dumps(d))
    bad["config"]["submodels"][1]["max_value"] = 0.9
    with pytest.raises(ValueError, match="end at >= 1.0"):
        A2Pack.from_nam(bad)
    bad = json.loads(json.dumps(d))
    bad["version"] = "0.8.0"
    with pytest.raises(UnsupportedA2Feature, match="0.8.0"):
        A2Pack.from_nam(bad)
    with pytest.raises(UnsupportedA2Feature, match="SlimmableContainer"):
        A2Pack.from_nam(d["config"]["submodels"][0]["model"])


def test_export_rejects_a_file_that_fails_check(tmp_path, monkeypatch):
    """A container export that `check` fails is an error, not a silent bad file."""
    pack = A2Pack()
    monkeypatch.setattr(T, "check_failures", lambda result: [(0, "dial", "forced")])
    path = tmp_path / "x.nam"
    path.write_text(json.dumps(pack.export(None, dict(name="x"))))
    with pytest.raises(RuntimeError, match="check failed"):
        TR._verify(pack, path, None)


def test_pack_state_names_a_size_with_no_finite_score():
    with pytest.raises(RuntimeError, match="size 0 of the pack produced no finite"):
        TR.pack_state([(float("inf"), None), (0.1, {})])


def test_verify_rejects_non_finite_output(tmp_path):
    """A model whose output is NaN (both torch and the file) must not pass as "agreeing"."""
    m = A2Student("a2-lite")
    with torch.no_grad():
        m.head.bias.fill_(float("nan"))
    path = tmp_path / "nan.nam"
    path.write_text(json.dumps(m.export(None, dict(name="nan"))))
    # Either the runner refuses it (non-finite render) or the parity check does.
    with pytest.raises((RuntimeError, subprocess.CalledProcessError)):
        TR._verify(m, path, None)
