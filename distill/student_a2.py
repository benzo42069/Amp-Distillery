"""A2 student: NAM's A2 WaveNet (A2-Lite / A2-Full), in PyTorch, with exact .nam export
and import.

The layout follows distill/A2_SPEC.md exactly (§2 configs, §4 weight order), so an exported
file passes NAM Core's strict A2 detector and runs on its A2 fast path:

    x   = rechannel(input)                       1x1, no bias
    for each layer (k_i, d_i):
        z   = conv_{k_i,d_i}(x) + mixin(input)   (+ tone offset, morph only)
        a   = LeakyReLU_0.01(z)
        acc = acc + a
        x   = x + layer1x1(a)
    out = head_scale * head_conv_k16(acc)

Only the features the A2 presets use are implemented (plus Tanh and bottleneck < channels,
so NAM Core oracles in qualification/pinned-core/tests/fixtures can test the same code
path). `A2Student.from_nam` rejects anything else with a message naming the feature.

Morph mode adds a learned tone vector per teacher, mapped per layer to an offset on `z`.
`z` is the dilated conv's output plus the mixin, and the conv has a bias, so for a fixed
blend the offset is a constant added where the conv bias is added: it folds exactly into
that bias (see `export`).
"""
from __future__ import annotations

import copy
import hashlib
from datetime import datetime

import numpy as np
import torch
from torch import nn

A2_VERSION = "0.7.0"
A2_KERNEL_SIZES = [6] * 14 + [15, 15] + [6] * 7
A2_DILATIONS = [1, 3, 7, 17, 41, 101, 239] * 2 + [1, 13] + [1, 3, 7, 17, 41, 101, 239]
A2_HEAD_KERNEL = 16
A2_HEAD_SCALE = 0.01
LEAKY_SLOPE = 0.01


def _spec(channels: int) -> dict:
    return dict(channels=channels, bottleneck=channels, kernel_sizes=list(A2_KERNEL_SIZES),
                dilations=list(A2_DILATIONS), activation="LeakyReLU", negative_slope=LEAKY_SLOPE,
                head_kernel_size=A2_HEAD_KERNEL, head_bias=True, head_scale=A2_HEAD_SCALE)


# NAM's official A2 sizes (A2_SPEC.md §2): only the channel count differs.
A2_PRESETS = {"a2-lite": _spec(3), "a2-full": _spec(8)}
WEIGHT_COUNTS = {"a2-lite": 1871, "a2-full": 12146}

_FILMS = ("conv_pre_film", "conv_post_film", "input_mixin_pre_film", "input_mixin_post_film",
          "activation_pre_film", "activation_post_film", "layer1x1_post_film", "head1x1_post_film")


class UnsupportedA2Feature(ValueError):
    """A .nam file uses a feature the Distill A2 student does not implement."""


def _activation(name: str, slope: float | None) -> nn.Module:
    if name == "LeakyReLU":
        return nn.LeakyReLU(slope)
    if name == "Tanh":
        return nn.Tanh()
    raise UnsupportedA2Feature(f"activation {name!r} (supported: LeakyReLU, Tanh)")


class _A2Layer(nn.Module):
    def __init__(self, channels, bottleneck, kernel, dilation, act, embed_dim):
        super().__init__()
        self.conv = nn.Conv1d(channels, bottleneck, kernel, dilation=dilation)
        self.mixin = nn.Conv1d(1, bottleneck, 1, bias=False)
        self.layer1x1 = nn.Conv1d(bottleneck, channels, 1)
        self.act = act
        self.embed = nn.Linear(embed_dim, bottleneck, bias=False) if embed_dim else None
        if self.embed is not None:
            nn.init.zeros_(self.embed.weight)

    def forward(self, x, cond, e):
        z = self.conv(x)
        n = z.shape[-1]
        z = z + self.mixin(cond[..., -n:])
        if e is not None:
            z = z + self.embed(e).unsqueeze(-1)
        a = self.act(z)
        return x[..., -n:] + self.layer1x1(a), a


class A2Student(nn.Module):
    """One A2 layer array. `preset` is "a2-lite" or "a2-full"; `spec` (a dict shaped like an
    A2_PRESETS entry) is for imported files."""

    def __init__(self, preset: str | None = "a2-full", n_tones: int = 0, embed_dim: int = 8,
                 spec: dict | None = None):
        super().__init__()
        if spec is None:
            if preset not in A2_PRESETS:
                raise ValueError(f"unknown A2 preset {preset!r} (choose from {', '.join(A2_PRESETS)})")
            spec = A2_PRESETS[preset]
        self.preset = preset
        self.spec = copy.deepcopy(spec)
        s = self.spec
        if len(s["kernel_sizes"]) != len(s["dilations"]):
            raise ValueError("kernel_sizes and dilations must have one entry per layer")
        if s["bottleneck"] > s["channels"]:
            raise UnsupportedA2Feature("bottleneck larger than channels")
        self.embed_dim = embed_dim if n_tones else 0
        self.tones = nn.Parameter(torch.randn(n_tones, embed_dim) * 0.5) if n_tones else None
        c, b = s["channels"], s["bottleneck"]
        self.rechannel = nn.Conv1d(1, c, 1, bias=False)
        self.layers = nn.ModuleList(
            _A2Layer(c, b, k, d, _activation(s["activation"], s.get("negative_slope")), self.embed_dim)
            for k, d in zip(s["kernel_sizes"], s["dilations"]))
        self.head = nn.Conv1d(b, 1, s["head_kernel_size"], bias=s["head_bias"])
        # The runtime multiplies by the blob's last weight; the config field is kept separately
        # so an imported file round-trips exactly (the two can differ in the last float32 bits).
        self.register_buffer("head_scale", torch.tensor(float(s["head_scale"]), dtype=torch.float32))
        self._head_scale_config = float(s["head_scale"])

    # ---- shape ---------------------------------------------------------------------------

    @property
    def receptive_field(self) -> int:
        s = self.spec
        return 1 + sum((k - 1) * d for k, d in zip(s["kernel_sizes"], s["dilations"])) + s["head_kernel_size"] - 1

    @property
    def neuron_layout(self) -> list[tuple[int, int]]:
        """(array, layer) for every neuron: one per bottleneck channel of each layer."""
        return [(0, li) for li in range(len(self.layers)) for _ in range(self.spec["bottleneck"])]

    def tone_vector(self, mix: torch.Tensor | None):
        if self.tones is None or mix is None:
            return None
        return mix @ self.tones

    # ---- forward -------------------------------------------------------------------------

    def _stack(self, x, mix):
        """Returns (head accumulator, per-layer activations)."""
        x = x.unsqueeze(1)
        cond, h, acc, acts = x, self.rechannel(x), None, []
        e = self.tone_vector(mix)
        for layer in self.layers:
            h, a = layer(h, cond, e)
            acts.append(a)
            acc = a if acc is None else acc[..., -a.shape[-1]:] + a
        return acc, acts

    def forward(self, x, mix=None):
        """x: (B, L) audio including receptive_field-1 samples of history.
        Returns (B, L - receptive_field + 1)."""
        acc, _ = self._stack(x, mix)
        return self.head_scale * self.head(acc)[:, 0]

    @torch.no_grad()
    def neuron_contributions(self, x, mix=None):
        """Split the output into one waveform per neuron (each layer's bottleneck channel).

        The head is a linear causal FIR (kernel 16) over the sum of every layer's activations,
        so the output is exactly
            sum over neurons of  head_scale * FIR_c(activation)  +  head_scale * head bias,
        where FIR_c is the head's kernel for that neuron's channel. Nothing here depends on
        the activation function.
        x: (1, L) with receptive_field-1 samples of history.
        Returns (contributions (N, L_out), constant (L_out,), layout [(array, layer)] * N).
        """
        _, acts = self._stack(x, mix)
        w = self.head.weight[0]                                     # (bottleneck, K)
        k = w.shape[-1]
        n_out = acts[-1].shape[-1] - k + 1
        rows = []
        for a in acts:
            a = a[0, :, -(n_out + k - 1):]                          # (bottleneck, n_out + K - 1)
            # Per-channel FIR: grouped conv with the head's own taps for each channel.
            y = torch.nn.functional.conv1d(a[None], w[:, None, :], groups=a.shape[0])[0]
            rows.append(self.head_scale * y)
        contrib = torch.cat(rows)
        b = self.head.bias[0] if self.head.bias is not None else torch.zeros((), device=contrib.device)
        const = self.head_scale * b * torch.ones(n_out, device=contrib.device)
        return contrib, const, self.neuron_layout

    # ---- export / import -----------------------------------------------------------------

    def config(self) -> dict:
        """The WaveNet `config`, key for key as the NAM trainer writes it (A2_SPEC.md §2)."""
        s, n = self.spec, len(self.layers)
        act = {"type": s["activation"]}
        if s["activation"] == "LeakyReLU":
            act["negative_slope"] = s["negative_slope"]
        film = {"active": False, "shift": True, "groups": 1}
        layer = {
            "input_size": 1, "condition_size": 1,
            "head": {"out_channels": 1, "kernel_size": int(s["head_kernel_size"]), "bias": bool(s["head_bias"])},
            "channels": int(s["channels"]),
            "kernel_sizes": [int(k) for k in s["kernel_sizes"]],
            "dilations": [int(d) for d in s["dilations"]],
            "activation": [dict(act) for _ in range(n)],
            "bottleneck": int(s["bottleneck"]),
            "head1x1": {"active": False, "out_channels": 1, "groups": 1},
            "layer1x1": {"active": True, "groups": 1},
            "groups_input": 1, "groups_input_mixin": 1,
            **{f: dict(film) for f in _FILMS},
            "gating_mode": ["none"] * n,
            "secondary_activation": [None] * n,
            "slimmable": None,
        }
        return {"layers": [layer], "head": None, "head_scale": self._head_scale_config}

    @torch.no_grad()
    def export_weights(self, mix: list[float] | None = None) -> list[float]:
        """The flat weight blob in NAM Core order (A2_SPEC.md §4), tone folded into biases."""
        e = None
        if self.tones is None and mix is not None:
            raise ValueError("this student has no tones; export it without blend weights")
        if self.tones is not None:
            if mix is None:
                raise ValueError("this student has tones; pass blend weights to export")
            w = torch.tensor(mix, dtype=torch.float32, device=self.tones.device)
            e = (w @ self.tones).cpu()
        parts = [self.rechannel.weight]
        for layer in self.layers:
            bias = layer.conv.bias.detach().cpu().clone()
            if e is not None:
                bias += layer.embed.weight.detach().cpu() @ e
            parts += [layer.conv.weight, bias, layer.mixin.weight, layer.layer1x1.weight, layer.layer1x1.bias]
        parts.append(self.head.weight)
        if self.head.bias is not None:
            parts.append(self.head.bias)
        parts.append(self.head_scale.reshape(1))
        return torch.cat([p.detach().float().cpu().flatten() for p in parts]).tolist()

    def export(self, mix: list[float] | None = None, metadata: dict | None = None,
               sample_rate: int = 48000) -> dict:
        """A single A2 WaveNet .nam dict (version 0.7.0)."""
        now = datetime.now()
        meta = {"date": dict(year=now.year, month=now.month, day=now.day, hour=now.hour,
                             minute=now.minute, second=now.second)}
        meta.update(metadata or {})
        return {"version": A2_VERSION, "metadata": meta, "architecture": "WaveNet",
                "config": self.config(), "weights": self.export_weights(mix), "sample_rate": sample_rate}

    @classmethod
    def from_nam(cls, d: dict) -> "A2Student":
        """Import a single A2 WaveNet .nam dict. Raises UnsupportedA2Feature, naming the
        feature, for anything outside what the A2 presets use (A2_SPEC.md §3)."""
        spec = parse_config(d)
        m = cls(preset=_preset_name(spec), spec=spec)
        load_weights(m, d["weights"])
        return m.eval()


def _preset_name(spec: dict) -> str | None:
    for name, p in A2_PRESETS.items():
        if all(spec[k] == p[k] for k in p if k != "head_scale"):
            return name
    return None


def parse_config(d: dict) -> dict:
    """Validate an A2 WaveNet .nam dict and return its spec."""
    def no(feature):
        raise UnsupportedA2Feature(f"{feature} is not supported by the Distill A2 student")

    def bad(problem):
        raise ValueError(f"malformed A2 .nam file: {problem}")

    if d.get("architecture") != "WaveNet":
        no(f"architecture {d.get('architecture')!r} (only a single WaveNet; containers are split first)")
    try:
        major, minor = (int(v) for v in str(d.get("version", "0.0.0")).split(".")[:2])
    except ValueError:
        bad(f"version {d.get('version')!r}")
    if (major, minor) > (0, 7):  # NAM Core v0.6.0 refuses these too (A2_SPEC.md §5)
        no(f"file version {d['version']} (NAM players load up to 0.7.x)")
    c = d["config"]
    if c.get("condition_dsp") is not None:
        no("condition_dsp")
    if c.get("head") is not None:
        no("a post-stack head")
    if c.get("in_channels", 1) != 1:
        no("multi-channel input")
    layers = c["layers"]
    if any(la.get("slimmable") is not None for la in layers):
        no("slimmable channel slicing")
    if any("head_size" in la and "head" not in la for la in layers):
        no("the A1 layer-array schema (head_size); load it with distill.student.Student")
    if len(layers) != 1:
        no(f"{len(layers)} layer arrays (A2 has one)")
    la = layers[0]
    if la.get("input_size") != 1 or la.get("condition_size") != 1:
        no("input_size/condition_size other than 1")
    if la.get("groups_input", 1) != 1 or la.get("groups_input_mixin", 1) != 1:
        no("grouped convolutions")
    gm = la.get("gating_mode")
    if la.get("gated") is True or (gm is not None and any(g != "none" for g in gm)):
        no("gating/blending")
    for f in _FILMS:
        v = la.get(f)
        if v is True or (isinstance(v, dict) and v.get("active")):
            no(f"FiLM ({f})")
    if (la.get("head1x1") or {}).get("active"):
        no("head1x1")
    l1 = la.get("layer1x1") or {}  # NAM Core defaults layer1x1 to active, groups 1
    if not l1.get("active", True) or l1.get("groups", 1) != 1:
        no("an inactive or grouped layer1x1")
    head = la.get("head")
    if not isinstance(head, dict):
        bad("the layer array has no head object")
    if "kernel_size" not in head:
        bad("the layer-array head has no kernel_size")
    if head.get("out_channels") != 1 or head.get("head_dilation", 1) != 1:
        no("a layer-array head other than one output channel, dilation 1")
    dil = la.get("dilations") or bad("no dilations")
    if ("kernel_size" in la) == ("kernel_sizes" in la):
        bad("a layer array needs exactly one of kernel_size and kernel_sizes")
    ks = la["kernel_sizes"] if "kernel_sizes" in la else [la["kernel_size"]] * len(dil)
    if len(ks) != len(dil):
        bad(f"{len(ks)} kernel_sizes for {len(dil)} layers")
    acts = la["activation"] if isinstance(la["activation"], list) else [la["activation"]] * len(dil)
    if len(acts) != len(dil):
        bad(f"{len(acts)} activations for {len(dil)} layers")

    def norm(a):
        a = {"type": a} if isinstance(a, str) else a
        if a.get("type") == "LeakyReLU":  # an omitted or null slope means 0.01, as in NAM Core
            slope = a.get("negative_slope")
            return ("LeakyReLU", LEAKY_SLOPE if slope is None else float(slope))
        return (a.get("type"), None)

    acts = [norm(a) for a in acts]
    if any(a != acts[0] for a in acts):
        no("different activations per layer")
    name, slope = acts[0]
    _activation(name, slope)  # rejects unsupported activations
    channels = la["channels"]
    return dict(channels=channels, bottleneck=la.get("bottleneck", channels), kernel_sizes=list(ks),
                dilations=list(dil), activation=name, negative_slope=slope,
                head_kernel_size=head["kernel_size"], head_bias=head.get("bias", True),
                head_scale=c.get("head_scale", A2_HEAD_SCALE))


@torch.no_grad()
def load_weights(m: A2Student, weights: list[float]) -> None:
    """Fill `m` from a flat NAM blob (the inverse of export_weights)."""
    w = torch.tensor(weights, dtype=torch.float32)
    i = 0

    def take(p: torch.Tensor):
        nonlocal i
        n = p.numel()
        if i + n > len(w):
            raise ValueError("the .nam file has fewer weights than its config needs")
        p.copy_(w[i:i + n].reshape(p.shape))
        i += n

    take(m.rechannel.weight)
    for layer in m.layers:
        for p in (layer.conv.weight, layer.conv.bias, layer.mixin.weight, layer.layer1x1.weight, layer.layer1x1.bias):
            take(p)
    take(m.head.weight)
    if m.head.bias is not None:
        take(m.head.bias)
    take(m.head_scale.view(1))
    if i != len(w):
        raise ValueError(f"the .nam file has {len(w) - i} more weights than its config needs")


def weights_hash(model_dict: dict) -> str:
    """`metadata.weights_hash` with the NAM trainer's recipe `nam-content-v1`
    (A2_SPEC.md §5): SHA-256 over every leaf's u64le(N) || float32le weights, depth first,
    container submodels from the smallest max_value up, -0 written as +0."""
    h = hashlib.sha256(b"nam-content-v1\0")

    def leaves(m):
        if m.get("architecture") == "SlimmableContainer":
            for s in sorted(m["config"]["submodels"], key=lambda s: s["max_value"]):
                yield from leaves(s["model"])
        else:
            yield m["weights"]

    for weights in leaves(model_dict):
        f = np.asarray(weights, np.float64).astype("<f4")
        f[f == 0] = 0.0
        h.update(len(f).to_bytes(8, "little"))
        h.update(f.tobytes())
    return f"nam-content-v1:{h.hexdigest()}"
