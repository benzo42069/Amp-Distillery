"""Monitor helpers that need only numpy: which excerpt to show, and how much of each
teacher the student currently sounds like.

Both are display-only. Nothing here affects training.
"""
from __future__ import annotations

import numpy as np

MAX_TEACHERS = 8


def pick_excerpt(target: np.ndarray, n: int) -> int:
    """Start of a readable, note-like excerpt of `target`: loud, sustained (low
    peak-to-RMS ratio) and low in pitch (2-15 cycles in the window), so each snapshot
    draws as a distinct wave rather than a blur of a high-frequency sweep."""
    starts = np.arange(0, max(1, len(target) - n), n // 4)

    def score(s):
        w = target[s:s + n]
        rms = np.sqrt(np.mean(w ** 2))
        cycles = np.count_nonzero(np.diff(np.signbit(w - w.mean()))) / 2
        return rms, np.max(np.abs(w)) / max(rms, 1e-9), cycles

    stats = np.array([score(s) for s in starts])
    loud = stats[:, 0] >= np.percentile(stats[:, 0], 40)
    readable = loud & (stats[:, 2] >= 2) & (stats[:, 2] <= 15)
    pool = readable if readable.any() else loud
    return int(starts[np.where(pool)[0][np.argmin(stats[pool, 1])]])


def blend_shares(bases: np.ndarray, y: np.ndarray, target: np.ndarray) -> tuple[list[float], float]:
    """Explain the student's output `y` as a weighted sum of the teachers' outputs.

    bases: (n_teachers, L), each teacher's level-matched output on the excerpt, scaled so
    that the mix target is exactly sum(weight_i * bases_i). A student that has learned the
    blend therefore gets shares equal to the recipe weights.

    Returns (shares, unexplained). `unexplained` is the energy of what no mix of teachers
    accounts for, relative to the target's energy.

    Similar-sounding amps give nearly parallel bases, which makes a plain least-squares fit
    swing wildly between them. A small ridge term keeps the shares steady; it is scaled to
    the bases so it means the same for quiet and loud excerpts.
    """
    b = np.asarray(bases, np.float64)
    y = np.asarray(y, np.float64)
    g = b @ b.T
    lam = 1e-3 * np.trace(g) / len(b)
    c = np.linalg.solve(g + lam * np.eye(len(b)), b @ y)
    rest = y - c @ b
    unexplained = float(np.sum(rest ** 2) / (np.sum(np.asarray(target, np.float64) ** 2) + 1e-12))
    return [float(v) for v in c], unexplained


def neuron_stats(contrib: np.ndarray, bases: np.ndarray, target: np.ndarray, y: np.ndarray) -> dict:
    """Per-neuron readings for the monitor's atom view.

    contrib: (N, L), each neuron's exact contribution to the output y (they sum to y up to
    a constant; see Student.neuron_contributions).

    Returns lists of length N:
      t  teacher whose waveform this neuron's contribution most resembles (index), using the
         same ridge fit as blend_shares so similar amps don't all claim every neuron
      h  how much the error would grow without this neuron, relative to the target's energy.
         Positive: it helps. Negative: the output would match better without it right now.
         Exact, because the contributions add up: |e + c|^2 - |e|^2 with e = target - y.
      m  the neuron's energy relative to the target's, for size and brightness
      s  how much of the target this neuron supplies: its contribution projected onto the
         target, as a fraction of the target. Starts near 0 and grows as the neuron learns
         its part; across all neurons it adds up to how much of the target the output covers.
    """
    c = np.asarray(contrib, np.float64)
    b = np.asarray(bases, np.float64)
    t = np.asarray(target, np.float64)
    e = t - np.asarray(y, np.float64)
    energy = np.sum(t ** 2) + 1e-12
    cc = np.sum(c ** 2, axis=1)
    helps = (2 * c @ e + cc) / energy
    g = b @ b.T
    lam = 1e-3 * np.trace(g) / len(b)
    coef = np.linalg.solve(g + lam * np.eye(len(b)), b @ c.T)          # (n_teachers, N)
    score = np.abs(coef) * np.sqrt(np.sum(b ** 2, axis=1))[:, None]
    return dict(t=[int(v) for v in np.argmax(score, axis=0)],
                h=[round(float(v), 5) for v in helps],
                m=[round(float(v), 5) for v in cc / energy],
                s=[round(float(v), 5) for v in (c @ t) / energy])


def distinctness(bases: np.ndarray) -> list[float]:
    """For each teacher, the fraction of its excerpt that no mix of the other teachers can
    reproduce. Near 0 means it sounds like a blend of the others here, so its share in
    blend_shares can't be told apart from theirs and is only approximate."""
    b = np.asarray(bases, np.float64)
    if len(b) < 2:
        return [1.0] * len(b)
    out = []
    for i in range(len(b)):
        others = np.delete(b, i, 0)
        c, *_ = np.linalg.lstsq(others.T, b[i], rcond=None)
        r = b[i] - c @ others
        out.append(float(r @ r / (b[i] @ b[i] + 1e-12)))
    return out
