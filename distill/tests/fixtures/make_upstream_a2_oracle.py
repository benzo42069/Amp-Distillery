"""Make the upstream-trainer A2 oracle used by test_student_a2.py.

Run with the official trainer installed (neural-amp-modeler at commit
e680deaf4ed1d28ea260e7267680b9f10fed24b8, CPU torch); see distill/A2_SPEC.md §7:

    python make_upstream_a2_oracle.py <out_dir>

Writes:
  upstream_a2_random.nam        random-weight A2 container (A2-Lite, A2-Full), exactly as
                                the trainer's export_container writes it (seed 0)
  upstream_a2_input.f32         deterministic test signal (little-endian float32)
  upstream_a2_expected_0.f32    the trainer's own torch output for submodel 0 (A2-Lite)
  upstream_a2_expected_1.f32    ... and submodel 1 (A2-Full)

The torch forward pre-pads the input with zeros (pad_start=True), so outputs equal a
streaming engine's only after the receptive field (6,347 samples); compare steady state.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from nam.models._from_nam import init_from_nam
from nam.models.wavenet import PackedWaveNet
from nam.train.core import _get_packed_model_config

N = 12288


def signal(n: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    t = np.arange(n) / 48000
    noise = 0.3 * rng.standard_normal(n) * (t < 0.08)
    sweep = 0.5 * np.sin(2 * np.pi * (40 * t + 0.5 * 4000 * t ** 2 / t[-1]))
    return (noise + sweep * (t >= 0.08)).astype(np.float32)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    m = PackedWaveNet.init_from_config(_get_packed_model_config()["net"]["config"])
    m.export_container(out, basename="upstream_a2_random")
    d = json.loads((out / "upstream_a2_random.nam").read_text())
    x = signal(N)
    x.astype("<f4").tofile(out / "upstream_a2_input.f32")
    for i, sub in enumerate(d["config"]["submodels"]):
        net = init_from_nam(sub["model"]).eval()  # loads the exported file, not the packed tensors
        with torch.no_grad():
            y = net(torch.from_numpy(x)[None], pad_start=True)[0].numpy()
        assert y.shape == x.shape
        y.astype("<f4").tofile(out / f"upstream_a2_expected_{i}.f32")
        print(f"submodel {i}: max_value {sub['max_value']}, {len(sub['model']['weights'])} weights, "
              f"receptive field {net.receptive_field}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
