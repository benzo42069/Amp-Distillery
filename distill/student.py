"""Student network: the standard NAM WaveNet, plus an optional "tone embedding".

The network is laid out exactly like a classic NAM WaveNet (the same layers, the same
weight order), so a trained student exports to a normal `.nam` file that any NAM player
loads.

Morph mode adds a small learned vector per teacher. Each layer turns that vector into an
offset added before its activation. For any fixed vector (one teacher, or a weighted mix
of several) that offset is a constant, so it folds exactly into the layer's existing
convolution bias. The exported file therefore needs no extra inputs: one `.nam` per
blend point.
"""
from __future__ import annotations

import json
from datetime import datetime

import torch
from torch import nn

_D = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
_SHORT = [1, 2, 4, 8, 16, 32, 64]
_LONG = [128, 256, 512, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]

# Same shapes as the NAM trainer's presets.
PRESETS = {
    "standard": [dict(channels=16, head_size=8, kernel_size=3, dilations=_D),
                 dict(channels=8, head_size=1, kernel_size=3, dilations=_D)],
    "lite": [dict(channels=12, head_size=6, kernel_size=3, dilations=_SHORT),
             dict(channels=6, head_size=1, kernel_size=3, dilations=_LONG)],
    "feather": [dict(channels=8, head_size=4, kernel_size=3, dilations=_SHORT),
                dict(channels=4, head_size=1, kernel_size=3, dilations=_LONG)],
    "nano": [dict(channels=4, head_size=2, kernel_size=3, dilations=_SHORT),
             dict(channels=2, head_size=1, kernel_size=3, dilations=_LONG)],
}
HEAD_SCALE = 0.02


class _Layer(nn.Module):
    def __init__(self, channels: int, kernel: int, dilation: int, embed_dim: int):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.mixin = nn.Conv1d(1, channels, 1, bias=False)
        self.out1x1 = nn.Conv1d(channels, channels, 1)
        self.embed = nn.Linear(embed_dim, channels, bias=False) if embed_dim else None
        if self.embed is not None:
            nn.init.zeros_(self.embed.weight)

    def forward(self, x, cond, e):
        z = self.conv(x)
        n = z.shape[-1]
        z = z + self.mixin(cond[..., -n:])
        if e is not None:
            z = z + self.embed(e).unsqueeze(-1)
        a = torch.tanh(z)
        return x[..., -n:] + self.out1x1(a), a


class _Array(nn.Module):
    def __init__(self, input_size, channels, head_size, kernel_size, dilations, embed_dim):
        super().__init__()
        self.cfg = dict(input_size=input_size, condition_size=1, channels=channels,
                        head_size=head_size, kernel_size=kernel_size, dilations=list(dilations),
                        activation="Tanh", gated=False)
        self.rechannel = nn.Conv1d(input_size, channels, 1, bias=False)
        self.layers = nn.ModuleList(_Layer(channels, kernel_size, d, embed_dim) for d in dilations)
        self.head = nn.Conv1d(channels, head_size, 1, bias=False)  # bias set per array below

    def forward(self, x, cond, head_in, e):
        x = self.rechannel(x)
        acc = head_in
        for layer in self.layers:
            x, a = layer(x, cond, e)
            acc = a if acc is None else acc[..., -a.shape[-1]:] + a
        return x, self.head(acc)


class Student(nn.Module):
    def __init__(self, preset: str = "standard", n_tones: int = 0, embed_dim: int = 8):
        super().__init__()
        spec = PRESETS[preset]
        self.preset = preset
        self.embed_dim = embed_dim if n_tones else 0
        self.tones = nn.Parameter(torch.randn(n_tones, embed_dim) * 0.5) if n_tones else None
        arrays, prev = [], 1
        for i, a in enumerate(spec):
            arr = _Array(prev, a["channels"], a["head_size"], a["kernel_size"], a["dilations"], self.embed_dim)
            if i == len(spec) - 1:  # NAM presets: only the last head has a bias
                arr.head = nn.Conv1d(a["channels"], a["head_size"], 1, bias=True)
            arr.cfg["head_bias"] = i == len(spec) - 1
            arrays.append(arr)
            prev = a["channels"]
        self.arrays = nn.ModuleList(arrays)

    @property
    def neuron_layout(self) -> list[tuple[int, int]]:
        """(array, layer) for every neuron, in the order neuron_contributions returns them."""
        return [(i, li) for i, arr in enumerate(self.arrays) for li, _ in enumerate(arr.layers)
                for _ in range(arr.cfg["channels"])]

    @property
    def receptive_field(self) -> int:
        return 1 + sum((a.cfg["kernel_size"] - 1) * d for a in self.arrays for d in a.cfg["dilations"])

    def tone_vector(self, mix: torch.Tensor | None):
        """mix: (B, n_tones) weights, or None for a model without tones."""
        if self.tones is None or mix is None:
            return None
        return mix @ self.tones

    def forward(self, x, mix=None):
        """x: (B, L) audio including receptive_field-1 samples of history.
        Returns (B, L - receptive_field + 1)."""
        x = x.unsqueeze(1)
        cond, h, head = x, x, None
        e = self.tone_vector(mix)
        for arr in self.arrays:
            h, head = arr(h, cond, head, e)
        return HEAD_SCALE * head[:, 0]

    @torch.no_grad()
    def neuron_contributions(self, x, mix=None):
        """Split the output into one waveform per neuron (each layer's channel).

        Every layer's tanh activations add into the array's head accumulator, and the
        heads are linear 1x1 convolutions, so the output is exactly
            sum over neurons of (effective head weight) * activation  +  last head's bias.
        x: (1, L) with receptive_field-1 samples of history.
        Returns (contributions (N, L_out), constant (L_out,), layout [(array, layer)] * N).
        """
        x = x.unsqueeze(1)
        cond, h, head = x, x, None
        e = self.tone_vector(mix)
        acts = []  # per array: list of (C, n) activations
        for arr in self.arrays:
            h = arr.rechannel(h)
            acc, layer_acts = head, []
            for layer in arr.layers:
                h, a = layer(h, cond, e)
                layer_acts.append(a[0])
                acc = a if acc is None else acc[..., -a.shape[-1]:] + a
            head = arr.head(acc)
            acts.append(layer_acts)
        n_out = head.shape[-1]
        # Effective weight from each array's channels to the output, last array first.
        eff = [None] * len(self.arrays)
        m = HEAD_SCALE * self.arrays[-1].head.weight[0, :, 0]          # (C_last,)
        eff[-1] = m
        w_down = HEAD_SCALE * self.arrays[-1].head.weight[:, :, 0]     # (1, C_last)
        for i in range(len(self.arrays) - 2, -1, -1):
            w_down = w_down @ self.arrays[i].head.weight[:, :, 0]      # (1, C_i)
            eff[i] = w_down[0]
        rows, layout = [], []
        for i, layer_acts in enumerate(acts):
            for li, a in enumerate(layer_acts):
                rows.append(eff[i][:, None] * a[:, -n_out:])
                layout += [(i, li)] * a.shape[0]
        contrib = torch.cat(rows)
        const = HEAD_SCALE * self.arrays[-1].head.bias[0] * torch.ones(n_out, device=contrib.device)
        return contrib, const, layout

    @torch.no_grad()
    def export(self, mix: list[float] | None = None, metadata: dict | None = None) -> dict:
        """Standard NAM WaveNet .nam dict, with the tone embedding folded into biases."""
        e = None
        if self.tones is not None:
            if mix is None:
                raise ValueError("this student has tones; pass blend weights to export")
            w = torch.tensor(mix, dtype=torch.float32, device=self.tones.device)
            e = (w @ self.tones).cpu()
        weights: list[torch.Tensor] = []
        layers_cfg = []
        for arr in self.arrays:
            layers_cfg.append(dict(arr.cfg))
            weights.append(arr.rechannel.weight.flatten())
            for layer in arr.layers:
                bias = layer.conv.bias.detach().cpu().clone()
                if e is not None:
                    bias += layer.embed.weight.detach().cpu() @ e
                weights += [layer.conv.weight.flatten(), bias, layer.mixin.weight.flatten(),
                            layer.out1x1.weight.flatten(), layer.out1x1.bias]
            weights.append(arr.head.weight.flatten())
            if arr.head.bias is not None:
                weights.append(arr.head.bias)
        weights.append(torch.tensor([HEAD_SCALE]))
        flat = torch.cat([w.detach().float().cpu().flatten() for w in weights]).tolist()
        now = datetime.now()
        meta = {"date": dict(year=now.year, month=now.month, day=now.day, hour=now.hour,
                             minute=now.minute, second=now.second)}
        meta.update(metadata or {})
        return {"version": "0.5.4", "architecture": "WaveNet",
                "config": {"layers": layers_cfg, "head": None, "head_scale": HEAD_SCALE},
                "weights": flat, "sample_rate": 48000, "metadata": meta}


def save_nam(model: dict, path) -> None:
    with open(path, "w") as f:
        json.dump(model, f)
