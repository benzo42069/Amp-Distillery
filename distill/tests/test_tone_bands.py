"""Tone bands: each amp's share of Low / Mid / High (band_weights), set on the dashboard.

The shaping itself (distill/shaping.py) and train.py's use of it were already there; these checks
cover the checks every request goes through (validate.py, for the dashboard and the hosted API),
the page wiring (index.html / app.js), and the crossover filters the bands are cut with.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

from distill import shaping as SH
from distill import validate as V
from distill.teachers import REPO

STATIC = REPO / "distill" / "static"


def build(*bands, weights=None):
    weights = weights or [50] * len(bands)
    teachers = [dict(path=f"{i}.nam", label=f"m{i}", weight=w, **({} if b is None else dict(band_weights=b)))
                for i, (b, w) in enumerate(zip(bands, weights))]
    return V.build_recipe(dict(name="x", teachers=teachers), lambda t: t["path"])


def test_band_shares_reach_the_recipe():
    r = build([100, 30, 50], [0, 70, 50])
    assert [t["band_weights"] for t in r["teachers"]] == [[100.0, 30.0, 50.0], [0.0, 70.0, 50.0]]


def test_plain_blends_have_no_bands():
    assert all("band_weights" not in t for t in build(None, None)["teachers"])


@pytest.mark.parametrize("bad", [[1, 2], [1, 2, 3, 4], [1, -1, 1], [1, 2, 1001], [1, "2", 3], [True, 1, 1], "100"])
def test_malformed_bands_are_refused(bad):
    with pytest.raises(ValueError, match="Tone bands need 3 values"):
        build(bad, [50, 50, 50])


def test_every_band_needs_a_model():
    with pytest.raises(ValueError, match="Every tone band needs at least one model"):
        build([0, 50, 50], [0, 50, 50])
    # An amp without bands counts with its overall weight in every band.
    assert build([0, 50, 50], None)["teachers"][1].get("band_weights") is None


def test_equal_bands_sum_flat():
    """With equal shares the three bands add back up to the original sound (flat magnitude)."""
    h = sum(SH.band_irs())
    mag = np.abs(np.fft.rfft(h))
    freqs = np.fft.rfftfreq(len(h), 1 / SH.RATE)
    audible = (freqs > 20) & (freqs < 20000)
    assert np.max(np.abs(20 * np.log10(mag[audible]))) < 0.01


def test_a_band_from_one_amp_is_that_amp_in_that_band():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal(48000).astype(np.float32), rng.standard_normal(48000).astype(np.float32)
    irs = SH.band_irs()
    out, _ = SH.band_mix([a, b], [[1, 0, 0], [0, 1, 1]], irs)
    want = SH.convolve(a, irs[0]) + SH.convolve(b, irs[1]) + SH.convolve(b, irs[2])
    assert np.allclose(out, want, atol=1e-4)


def test_page_offers_the_band_controls():
    html = (STATIC / "index.html").read_text()
    for id_ in ("bandsBox", "bandsOn", "bandGrid"):
        assert f'id="{id_}"' in html
    assert "under 300 Hz" in html and "over 2 kHz" in html
    assert SH.DEFAULT_CROSSOVERS == [300.0, 2000.0]  # what the page says the bands are
    js = (STATIC / "app.js").read_text()
    assert len(re.findall(r'\{ name: "(Low|Mid|High)"', js)) == V.N_BANDS
    assert "band_weights: p.bands.slice()" in js  # sent with the run
    assert "t.band_weights" in js  # and restored by Train again


def test_morph_refuses_bands():
    teachers = [dict(path="a.nam", label="a", weight=1, band_weights=[100, 0, 0]),
                dict(path="b.nam", label="b", weight=1, band_weights=[0, 100, 100])]
    with pytest.raises(ValueError, match="only apply to Mix"):
        V.build_recipe(dict(name="x", mode="morph", teachers=teachers), lambda t: t["path"])


def test_band_amps_weigh_their_average_share():
    """The bands decide the blend: zero overall weights are fine, and an amp silent in every
    band is out of the blend (not heard, never the alignment reference)."""
    r = build([100, 0, 50], [0, 90, 60], [0, 0, 0], weights=[0, 0, 0])
    assert [t["weight"] for t in r["teachers"]] == [50.0, 50.0, 0.0]
    # An amp without bands keeps its weight, which is also its share of every band.
    assert build([0, 60, 30], None, weights=[5, 40])["teachers"][1]["weight"] == 40


def test_train_recipe_files_follow_the_same_rules(tmp_path):
    from distill import train as TR
    p = tmp_path / "r.json"
    p.write_text('{"mode": "mix", "teachers": [{"path": "a.nam", "weight": 0, "band_weights": [0, 30, 60]},'
                 ' {"path": "b.nam", "band_weights": [0, 0, 0]}]}')
    assert [t["weight"] for t in TR.load_recipe(p)["teachers"]] == [30.0, 0.0]
    p.write_text('{"mode": "morph", "teachers": [{"path": "a.nam", "band_weights": [1, 0, 0]},'
                 ' {"path": "b.nam", "band_weights": [0, 1, 1]}]}')
    with pytest.raises(ValueError, match="only apply to mix"):
        TR.load_recipe(p)
    for bad in ('"abc"', "[]", "[1, 2]", "[-5, 0, 0]", '[1, "x", 2]'):
        p.write_text('{"teachers": [{"path": "a.nam", "band_weights": %s}]}' % bad)
        with pytest.raises(ValueError, match="band_weights must be a list of 3"):
            TR.load_recipe(p)


@pytest.mark.parametrize("n", [2, 3, 8])
def test_uncorrelated_amps_keep_their_full_boost(n):
    """Blending n uncorrelated amps loses sqrt(n) in level; the cap must not cut that."""
    rng = np.random.default_rng(n)
    ys = [rng.standard_normal(48000).astype(np.float32) for _ in range(n)]
    _, gains = SH.band_mix(ys, [[1, 1, 1]] * n, SH.band_irs())
    assert np.allclose(gains, np.sqrt(n), rtol=0.05)


def test_cancelling_amps_get_a_capped_boost(capsys):
    rng = np.random.default_rng(1)
    a = rng.standard_normal(96000).astype(np.float32)
    b = (-0.9 * a + np.sqrt(1 - 0.81) * rng.standard_normal(96000)).astype(np.float32)
    _, gains = SH.band_mix([a, b], [[1, 1, 1], [1, 1, 1]], SH.band_irs())
    cap = SH.BAND_GAIN_MARGIN * np.sqrt(2)  # 1 / sqrt(0.5² + 0.5²) times the margin: +6 dB
    assert np.allclose(gains, cap)
    assert "capped" in capsys.readouterr().out


def test_unequal_amps_that_do_not_cancel_are_not_capped(capsys):
    """A quiet amp with a big share next to a loud one needs a big boost without cancelling:
    the cap is measured against these amps' own uncorrelated level, not equal levels."""
    rng = np.random.default_rng(2)
    loud = rng.standard_normal(96000).astype(np.float32)
    quiet = (0.1 * rng.standard_normal(96000)).astype(np.float32)  # 20 dB down
    irs = SH.band_irs()
    _, gains = SH.band_mix([quiet, loud], [[90, 90, 90], [10, 10, 10]], irs)
    w = np.array([0.9, 0.1]); e = np.array([0.01, 1.0])
    assert np.allclose(gains, np.sqrt((w @ e) / (w ** 2 @ e)), rtol=0.05)  # about +7.8 dB
    assert "capped" not in capsys.readouterr().out
