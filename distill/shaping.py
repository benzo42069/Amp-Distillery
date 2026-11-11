"""Shape the Mix target: line the amps up in time and blend them band by band.

Everything here runs on the rendered teacher outputs before the student trains, so the
student simply learns the shaped target. All filters are causal (no lookahead), because
the student can only react to audio it has already heard.

Bands use Linkwitz-Riley 4th-order crossovers in a tree, with all-pass compensation on the
lower bands, so with equal weights the bands sum back to a flat magnitude response.
"""
from __future__ import annotations

import math

import numpy as np

RATE = 48000
DEFAULT_CROSSOVERS = [300.0, 2000.0]  # Low / Mid / High
IR_LEN = 1 << 15  # 0.68 s; the slowest filter here (LR4 at 300 Hz) has decayed far below audibility
MAX_LAG = 240  # 5 ms each way
MAX_DRIVE_DB = 24.0
# A band's level boost may go this far above what fully uncorrelated amps would need (+3 dB).
# Amps that partly cancel in a band would otherwise get that band turned up a lot, which
# mostly turns up what is left of the cancellation and tilts the tone toward that band.
BAND_GAIN_MARGIN = math.sqrt(2)


def _butter2(kind: str, fc: float) -> tuple[np.ndarray, np.ndarray]:
    """2nd-order Butterworth biquad (RBJ cookbook), normalized so a[0] = 1."""
    w = 2 * math.pi * fc / RATE
    c, al = math.cos(w), math.sin(w) / (2 * (1 / math.sqrt(2)))
    if kind == "lp":
        b = [(1 - c) / 2, 1 - c, (1 - c) / 2]
    else:
        b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]
    a = [1 + al, -2 * c, 1 - al]
    return np.array(b) / a[0], np.array(a) / a[0]


def _biquad(x: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Direct-form filter for short signals (impulse responses only)."""
    y = np.zeros_like(x)
    x1 = x2 = y1 = y2 = 0.0
    for n, v in enumerate(x):
        out = b[0] * v + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2
        x2, x1, y2, y1 = x1, v, y1, out
        y[n] = out
    return y


def _lr4(kind: str, fc: float, x: np.ndarray) -> np.ndarray:
    b, a = _butter2(kind, fc)
    return _biquad(_biquad(x, b, a), b, a)


def band_irs(crossovers: list[float] = DEFAULT_CROSSOVERS) -> list[np.ndarray]:
    """Impulse responses of each band, lowest first: len(crossovers) + 1 bands."""
    cs = sorted(float(c) for c in crossovers)
    if not cs or cs[0] <= 20 or cs[-1] >= RATE / 2 * 0.9:
        raise ValueError("crossovers must be between 20 Hz and about 21 kHz")
    imp = np.zeros(IR_LEN)
    imp[0] = 1.0
    irs = []
    for i in range(len(cs) + 1):
        h = imp.copy()
        for j, c in enumerate(cs):
            if j < i:
                h = _lr4("hp", c, h)
            elif j == i:
                h = _lr4("lp", c, h)
            else:  # all-pass with the same phase as the crossover the higher bands go through
                h = _lr4("lp", c, h) + _lr4("hp", c, h)
        irs.append(h)
    return irs


def convolve(y: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Causal convolution, output the same length as y."""
    n = len(y) + len(h) - 1
    size = 1 << (n - 1).bit_length()
    out = np.fft.irfft(np.fft.rfft(y, size) * np.fft.rfft(h, size), size)[:len(y)]
    return out.astype(np.float32)


def find_offset(ref: np.ndarray, y: np.ndarray, max_lag: int = MAX_LAG) -> tuple[int, int, float]:
    """Delay (samples, positive = y is late) and polarity that best line y up with ref.

    Compares the two below 1 kHz, where amps driven by the same input agree most; the top
    end is mostly distortion products that differ from amp to amp. Returns (lag, polarity,
    correlation at that lag).
    """
    lp = _lr4("lp", 1000.0, np.eye(1, 4096)[0])
    n = min(len(ref), len(y), 20 * RATE)
    start = (min(len(ref), len(y)) - n) // 2
    a = convolve(ref[start:start + n].astype(np.float64), lp)
    b = convolve(y[start:start + n].astype(np.float64), lp)
    size = 1 << (2 * n - 1).bit_length()
    xc = np.fft.irfft(np.fft.rfft(b, size) * np.conj(np.fft.rfft(a, size)), size)
    lags = np.r_[0:max_lag + 1, -max_lag:0]
    vals = np.r_[xc[:max_lag + 1], xc[-max_lag:]]
    k = int(np.argmax(np.abs(vals)))
    norm = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b))) or 1.0
    return int(lags[k]), (1 if vals[k] >= 0 else -1), float(vals[k] / norm)


def align(ys: list[np.ndarray], ref: int = 0) -> list[dict]:
    """Delays and polarities that line every output up with ys[ref], all delays >= 0.

    A late amp cannot be pulled earlier without lookahead, so the others are delayed to
    meet the latest one instead.
    """
    found = [(0, 1, 1.0) if i == ref else find_offset(ys[ref], y) for i, y in enumerate(ys)]
    latest = max(lag for lag, _, _ in found)
    return [dict(delay=latest - lag, polarity=pol, correlation=round(corr, 3), lag=lag) for lag, pol, corr in found]


def apply_offset(y: np.ndarray, delay: int, polarity: int) -> np.ndarray:
    if delay:
        y = np.concatenate([np.zeros(delay, y.dtype), y[:len(y) - delay]])
    return y * np.float32(polarity) if polarity < 0 else y


def band_mix(ys: list[np.ndarray], band_weights: list[list[float]], irs: list[np.ndarray],
             band_gains: list[float] | None = None) -> tuple[np.ndarray, list[float]]:
    """Mix outputs band by band. band_weights[amp][band]; each band is normalized across amps.

    Distorted amps are largely uncorrelated, so blending two of them in a band loses up to
    3 dB there, and a band taken from one amp alone does not. Each band is therefore scaled
    to the weighted average energy of the amps in it, so "lows from amp A" keeps amp A's
    low-end level. The gains come from the training audio; pass them back in (band_gains)
    to shape the validation audio identically. Returns (mix, band_gains).

    Amps that partly cancel in a band would need more than that; the boost is capped at
    BAND_GAIN_MARGIN above what the same amps would need if they were uncorrelated there.
    """
    w = np.array(band_weights, np.float64)
    if w.shape != (len(ys), len(irs)):
        raise ValueError(f"need {len(irs)} band weights for each of the {len(ys)} amps")
    if (w < 0).any():
        raise ValueError("band weights must not be negative")
    totals = w.sum(axis=0)
    if (totals <= 0).any():
        raise ValueError("every band needs at least one amp above zero")
    w = w / totals
    parts = [[convolve(y, h) if w[a, b] > 0 else None for b, h in enumerate(irs)] for a, y in enumerate(ys)]
    out, gains = np.zeros(len(ys[0]), np.float32), []
    for b in range(len(irs)):
        mixed = sum(w[a, b] * parts[a][b] for a in range(len(ys)) if parts[a][b] is not None)
        if band_gains is None:
            want = sum(w[a, b] * float(np.mean(np.square(parts[a][b], dtype=np.float64)))
                       for a in range(len(ys)) if parts[a][b] is not None)
            got = float(np.mean(np.square(mixed, dtype=np.float64)))
            g = math.sqrt(want / got) if got > 0 else 1.0
            # What the band would need if the amps in it were uncorrelated: their energies add.
            apart = sum(w[a, b] ** 2 * float(np.mean(np.square(parts[a][b], dtype=np.float64)))
                        for a in range(len(ys)) if parts[a][b] is not None)
            cap = BAND_GAIN_MARGIN * (math.sqrt(want / apart) if apart > 0 else 1.0)
            if g > cap:
                print(f"Band {b + 1}: the amps partly cancel here; level boost capped at "
                      f"{20 * math.log10(cap):+.1f} dB (would be {20 * math.log10(g):+.1f} dB).", flush=True)
                g = cap
        else:
            g = band_gains[b]
        gains.append(g)
        out += np.float32(g) * mixed
    return out, gains
