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
