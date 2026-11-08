"""M1: the A2 student matches NAM exactly.

(a) importing NAM Core-oracled fixtures (and an export by the official trainer) and running
    torch reproduces their oracle outputs in the steady state (<= 1e-5);
(b) a random-weight student, exported and rendered by nam-qualification, matches torch;
(c) importing an export gives back the same weights.

The renderer tests need the Rust binary (qualification/runner, built on first use by
teachers.ensure_runner with `cargo build --release`); they fail, not skip, without it.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from distill import teachers as T
from distill.student_a2 import (A2_PRESETS, WEIGHT_COUNTS, A2Student, UnsupportedA2Feature, parse_config,
                                weights_hash)

TOL = 1e-5
CORE_FIXTURES = T.REPO / "qualification" / "pinned-core" / "tests" / "fixtures"
HERE = Path(__file__).resolve().parent / "fixtures"


def stream(model: A2Student, x: np.ndarray, mix=None) -> np.ndarray:
    """Torch output with zero history (as a streaming engine fed silence first)."""
    rf = model.receptive_field
    xp = torch.from_numpy(np.concatenate([np.zeros(rf - 1, np.float32), x.astype(np.float32)]))[None]
    m = None if mix is None else torch.tensor([mix], dtype=torch.float32)
    with torch.no_grad():
        return model(xp, m)[0].numpy()


def render(path: Path, x: np.ndarray, tmp: Path, width: int = 0) -> np.ndarray:
    src, out = tmp / "in.f32", tmp / "out.f32"
    x.astype("<f4").tofile(src)
    subprocess.run([str(T.ensure_runner()), "render", str(path), str(width), str(src), str(out), "512",
                    str(T.WARMUP)], check=True, capture_output=True)
    return np.fromfile(out, "<f4")


def check(path: Path, tmp: Path) -> dict:
    r = subprocess.run([str(T.ensure_runner()), "check", str(path), str(tmp / "check")],
                       capture_output=True, text=True)
    assert r.returncode == 0, f"nam-qualification check crashed: {r.stdout}{r.stderr}"
    return json.loads(r.stdout)


def failures(result: dict) -> list:
    """Everything a `nam-qualification check` row reports as failing."""
    bad = [] if result["load"] == "passed" else [result]
    for w in result["widths"]:
        bad += [(w["width_index"], k) for k, v in w.items() if isinstance(v, dict) and v.get("pass") is False]
        bad += [(w["width_index"], p["schedule"]) for p in w["partitions"] if not p["comparison"]["pass"]]
        bad += [(w["width_index"], "dial", d) for d in w["dial_selection"] if d["actual_index"] != d["expected_index"]]
        if w["processing_heap_operations_max"] != [0, 0]:
            bad.append((w["width_index"], "heap", w["processing_heap_operations_max"]))
    return bad


def signal(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 48000
    return (0.3 * rng.standard_normal(n) * (t < 0.05) + 0.4 * np.sin(2 * np.pi * 220 * t * (1 + 3 * t))).astype(np.float32)


# ---- (a) parity with NAM Core oracles --------------------------------------------------

# The NAM Core-oracled fixtures that use only what the A2 presets use (A2_SPEC.md §3):
# conv_head.nam is a miniature A2 (per-layer kernel sizes, LeakyReLU(0.01), layer1x1, a
# 4-tap conv head with bias); a2_bottleneck.nam covers layer1x1 mapping bottleneck -> channels.
@pytest.mark.parametrize("name,inp,expected", [
    ("conv_head.nam", "input_conv_head.json", "expected_conv_head.json"),
    ("a2_bottleneck.nam", "input_a2_bottleneck.json", "expected_a2_bottleneck.json"),
])
def test_imported_fixture_matches_namcore_oracle(name, inp, expected):
    d = json.loads((CORE_FIXTURES / name).read_text())
    m = A2Student.from_nam(d)
    x = np.array(json.loads((CORE_FIXTURES / inp).read_text()), np.float32)
    want = np.array(json.loads((CORE_FIXTURES / expected).read_text()), np.float32)
    y = stream(m, x)
    rf = m.receptive_field
    assert np.max(np.abs(y[rf:] - want[rf:])) <= TOL


# Fixtures exercising A2 features the presets do not use: the importer must refuse each one
# with a message naming the feature, never load it wrongly.
@pytest.mark.parametrize("name,feature", [
    ("a2_gated.nam", "gating"),
    ("a2_blended.nam", "gating"),
    ("a2_film.nam", "FiLM"),
    ("a2_grouped.nam", "grouped"),
    ("a2_head1x1.nam", "head1x1"),
    ("slimmable_wavenet.nam", "slimmable"),
    ("slimmable_container.nam", "SlimmableContainer"),
    ("post_stack_head.nam", "post-stack head"),
    ("wavenet_condition_dsp.nam", "condition_dsp"),
    ("reference.nam", "A1"),
])
def test_unsupported_fixture_is_rejected_clearly(name, feature):
    d = json.loads((CORE_FIXTURES / name).read_text())
    with pytest.raises(UnsupportedA2Feature, match=feature):
        A2Student.from_nam(d)


def _upstream():
    d = json.loads((HERE / "upstream_a2_random.nam").read_text())
    x = np.fromfile(HERE / "upstream_a2_input.f32", "<f4")
    return d, x


def test_runtime_head_scale_is_the_last_weight():
    """NAM runs on the blob's last weight, not config.head_scale. A file whose config field
    disagrees still plays like the oracle, and keeps its config value on export."""
    d = json.loads((CORE_FIXTURES / "conv_head.nam").read_text())
    d["config"]["head_scale"] = 7.0
    m = A2Student.from_nam(d)
    x = np.array(json.loads((CORE_FIXTURES / "input_conv_head.json").read_text()), np.float32)
    want = np.array(json.loads((CORE_FIXTURES / "expected_conv_head.json").read_text()), np.float32)
    rf = m.receptive_field
    assert np.max(np.abs(stream(m, x)[rf:] - want[rf:])) <= TOL
    assert m.config()["head_scale"] == 7.0
    assert m.export_weights()[-1] == pytest.approx(d["weights"][-1])


def _edit(edit):
    d = A2Student("a2-lite").export()
    edit(d["config"]["layers"][0], d)
    return d


@pytest.mark.parametrize("edit,error,match", [
    (lambda la, d: d.update(version="0.8.0"), UnsupportedA2Feature, "file version"),
    (lambda la, d: la.update(kernel_size=6), ValueError, "exactly one of kernel_size"),
    (lambda la, d: la.update(activation=la["activation"][:5]), ValueError, "5 activations"),
    (lambda la, d: la.update(kernel_sizes=la["kernel_sizes"][:5]), ValueError, "5 kernel_sizes"),
    (lambda la, d: la.pop("head"), ValueError, "no head"),
    (lambda la, d: la["head"].pop("kernel_size"), ValueError, "no kernel_size"),
    (lambda la, d: la["activation"].__setitem__(3, {"type": "Tanh"}), UnsupportedA2Feature, "different activations"),
    (lambda la, d: la.update(activation=[{"type": "ReLU"}] * 23), UnsupportedA2Feature, "ReLU"),
])
def test_malformed_or_unsupported_configs_fail_clearly(edit, error, match):
    with pytest.raises(error, match=match):
        A2Student.from_nam(_edit(edit))


@pytest.mark.parametrize("edit", [
    lambda la, d: la.pop("layer1x1"),                                       # defaults to active
    lambda la, d: la["activation"].__setitem__(0, {"type": "LeakyReLU"}),   # slope omitted = 0.01
    lambda la, d: la["activation"].__setitem__(1, {"type": "LeakyReLU", "negative_slope": None}),
    lambda la, d: la.update(activation="LeakyReLU"),                        # one string for all
])
def test_equivalent_spellings_import(edit):
    m = A2Student.from_nam(_edit(edit))
    assert m.preset == "a2-lite"
    assert m.spec["negative_slope"] == 0.01


def test_export_rejects_blend_weights_without_tones():
    with pytest.raises(ValueError, match="no tones"):
        A2Student("a2-lite").export([1.0])


@pytest.mark.parametrize("index,preset", [(0, "a2-lite"), (1, "a2-full")])
def test_official_trainer_export_matches_its_torch_output(index, preset):
    """A container exported by the official NAM trainer (make_upstream_a2_oracle.py):
    importing each submodel and running torch reproduces the trainer's own torch output."""
    d, x = _upstream()
    sub = d["config"]["submodels"][index]["model"]
    m = A2Student.from_nam(sub)
    assert m.preset == preset
    assert len(sub["weights"]) == WEIGHT_COUNTS[preset]
    want = np.fromfile(HERE / f"upstream_a2_expected_{index}.f32", "<f4")
    y = stream(m, x)
    rf = m.receptive_field
    assert rf == 6347
    assert np.max(np.abs(y[rf:] - want[rf:])) <= TOL


@pytest.mark.parametrize("index,preset", [(0, "a2-lite"), (1, "a2-full")])
def test_export_config_is_exactly_the_official_one(index, preset):
    """Our exported config equals the trainer's, key for key and in the same key order, so
    NAM Core's strict A2 detector (is_a2_shape) accepts Distill files too."""
    d, _ = _upstream()
    official = d["config"]["submodels"][index]["model"]["config"]
    ours = A2Student(preset).config()
    assert ours == official
    assert json.dumps(ours) == json.dumps(official)  # same key order


def test_weights_hash_matches_the_trainer():
    d, _ = _upstream()
    assert weights_hash(d) == d["metadata"]["weights_hash"]


# ---- (b) export -> Rust renderer agrees with torch -------------------------------------

@pytest.mark.parametrize("preset", list(A2_PRESETS))
def test_random_student_export_renders_like_torch(preset, tmp_path):
    torch.manual_seed(7)
    m = A2Student(preset).eval()
    # Spread the weights a little beyond the default init so every layer matters.
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    d = m.export(metadata=dict(name=f"random-{preset}"))
    assert len(d["weights"]) == WEIGHT_COUNTS[preset]
    path = tmp_path / f"{preset}.nam"
    path.write_text(json.dumps(d))
    x = signal(48000 // 2)
    y_torch = stream(m, x)
    y_rust = render(path, x, tmp_path)
    assert np.isfinite(y_torch).all() and np.abs(y_torch).max() > 1e-3
    assert np.max(np.abs(y_rust - y_torch)) <= TOL
    assert failures(check(path, tmp_path)) == []


# ---- (c) import(export) round-trips ----------------------------------------------------

@pytest.mark.parametrize("preset", list(A2_PRESETS))
def test_import_of_export_gives_back_the_same_weights(preset):
    torch.manual_seed(3)
    m = A2Student(preset)
    d = m.export()
    back = A2Student.from_nam(json.loads(json.dumps(d)))
    assert back.preset == preset
    a, b = m.state_dict(), back.state_dict()
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k
    assert back.export_weights() == d["weights"]
    assert back.config() == d["config"]


def test_import_of_official_file_round_trips_exactly():
    """An official file (any head_scale) exports back to the identical config and blob."""
    d, _ = _upstream()
    for s in d["config"]["submodels"]:
        sub = dict(s["model"])
        sub["config"] = json.loads(json.dumps(sub["config"]))
        sub["config"]["head_scale"] = 0.0123456  # as rescaled by the trainer's export hook
        sub["weights"] = sub["weights"][:-1] + [0.0123456]
        m = A2Student.from_nam(sub)
        assert m.config() == sub["config"]
        assert m.export_weights() == list(np.float32(sub["weights"]).astype(float))


# ---- morph: the tone offset folds exactly into the conv bias ---------------------------

def test_morph_fold_is_exact():
    torch.manual_seed(11)
    m = A2Student("a2-lite", n_tones=3, embed_dim=4).eval()
    with torch.no_grad():
        for layer in m.layers:
            layer.embed.weight.normal_(0, 0.5)  # trained embeddings are not zero
    mix = [0.2, 0.5, 0.3]
    folded = A2Student.from_nam(json.loads(json.dumps(m.export(mix))))
    assert folded.tones is None
    x = signal(16000, seed=5)
    a, b = stream(m, x, mix), stream(folded, x)
    assert np.abs(a).max() > 1e-3
    # Only float32 rounding differs: (conv + b) + e  vs  conv + (b + e).
    assert np.max(np.abs(a - b)) <= 1e-6


def test_morph_export_needs_blend_weights():
    with pytest.raises(ValueError, match="blend weights"):
        A2Student("a2-lite", n_tones=2).export()


# ---- monitor: neuron contributions add up to the output --------------------------------

@pytest.mark.parametrize("preset", list(A2_PRESETS))
def test_neuron_contributions_sum_to_output(preset):
    torch.manual_seed(2)
    m = A2Student(preset).eval()
    x = torch.from_numpy(signal(m.receptive_field - 1 + 2048))[None]
    c, const, layout = m.neuron_contributions(x)
    with torch.no_grad():
        y = m(x)[0]
    assert c.shape == (len(layout), y.shape[0]) == (23 * A2_PRESETS[preset]["bottleneck"], 2048)
    assert torch.max(torch.abs(c.sum(0) + const - y)) <= 1e-6


# ---- misc ------------------------------------------------------------------------------

def test_spec_constants():
    for preset, n in WEIGHT_COUNTS.items():
        m = A2Student(preset)
        assert len(m.export_weights()) == n
        assert m.receptive_field == 6347
    spec = parse_config(A2Student("a2-full").export())
    assert spec == A2_PRESETS["a2-full"]


def test_unknown_preset():
    with pytest.raises(ValueError, match="unknown A2 preset"):
        A2Student("a2-huge")
