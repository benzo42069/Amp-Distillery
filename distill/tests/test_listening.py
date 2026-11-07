"""The Listen menu's file budget: every clip keeps its dry, A and B files; the amps alone only
fill what is left (first clip first)."""
from pathlib import Path

import numpy as np

from distill import train as TR


def test_amps_alone_never_cost_a_clip(monkeypatch):
    n = TR.LISTEN_SECONDS * TR.RATE
    clips = [dict(path=Path(f"/clip{i}.wav"), name=f"Clip {i}", own=i < 5) for i in range(9)]
    monkeypatch.setattr(TR, "listen_clips", lambda r: clips)
    monkeypatch.setattr(TR, "load_di", lambda p, rate: np.full(n, 0.1, np.float32))
    monkeypatch.setattr(TR.T, "sha256", lambda p: str(p))  # the clips aren't real files
    amps = 8
    data = dict(val_sources=[np.zeros(n, np.float32)] * amps,
                render_targets=lambda x, tag, workers: ([x * 0.5], [x * 0.25] * amps))
    out = TR.listening_targets({}, data, 1)
    assert len(out) == 9  # all nine clips, each with dry, A and B (27 files)
    with_amps = [len(c["sources"]) for c in out]
    assert with_amps == [8, 8, 8, 8, 0, 0, 0, 0, 0]  # 37 files left: four clips' worth of amps
    assert 3 * len(out) + sum(with_amps) <= TR.MAX_LISTEN_FILES
