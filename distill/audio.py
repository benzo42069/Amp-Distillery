"""Minimal WAV reading/writing with no dependencies beyond NumPy.

Reads mono or multichannel PCM 16/24/32-bit and float32/64 WAV files (including
WAVE_FORMAT_EXTENSIBLE). `read_wav` reduces multichannel files to their first channel,
because NAM capture signals and guitar DIs are mono. `load_di` is the forgiving reader for
uploaded DIs: any rate from 44.1 to 192 kHz, mono or stereo, returned as 48 kHz mono.
"""
from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np

PCM = 1
FLOAT = 3
EXTENSIBLE = 0xFFFE


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Return (mono float32 samples in [-1, 1], sample rate)."""
    x, rate = read_wav_channels(path)
    return np.ascontiguousarray(x[:, 0]), rate


def read_wav_channels(path: str | Path) -> tuple[np.ndarray, int]:
    """Return (float32 samples in [-1, 1] shaped (frames, channels), sample rate)."""
    data = Path(path).read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a RIFF/WAVE file")
    pos = 12
    fmt = None
    payload = None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = body
        elif cid == b"data":
            payload = body
        pos += 8 + size + (size & 1)
    if fmt is None or payload is None:
        raise ValueError(f"{path}: missing fmt or data chunk")
    tag, channels, rate, _, align, bits = struct.unpack("<HHIIHH", fmt[:16])
    if tag == EXTENSIBLE:
        tag = struct.unpack("<H", fmt[24:26])[0]
    frames = len(payload) // align
    payload = payload[:frames * align]
    if tag == FLOAT and bits == 32:
        x = np.frombuffer(payload, "<f4").astype(np.float32)
    elif tag == FLOAT and bits == 64:
        x = np.frombuffer(payload, "<f8").astype(np.float32)
    elif tag == PCM and bits == 16:
        x = np.frombuffer(payload, "<i2").astype(np.float32) / 32768.0
    elif tag == PCM and bits == 24:
        b = np.frombuffer(payload, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v.astype(np.float32) / float(1 << 23)
    elif tag == PCM and bits == 32:
        x = np.frombuffer(payload, "<i4").astype(np.float32) / float(1 << 31)
    else:
        raise ValueError(f"{path}: unsupported WAV encoding (format {tag}, {bits} bits)")
    return x.reshape(-1, channels), rate


def load_di(path: str | Path, rate: int = 48000) -> np.ndarray:
    """An uploaded DI as mono float32 at `rate`. Stereo keeps the louder channel (a DI recorded
    on one input of a stereo pair is often silent on the other), then resamples if needed."""
    x, src = read_wav_channels(path)
    if x.shape[1] > 1:
        x = x[:, int(np.argmax(np.mean(np.square(x, dtype=np.float64), axis=0)))]
    else:
        x = x[:, 0]
    return resample(np.ascontiguousarray(x), src, rate)


def resample(x: np.ndarray, src: int, dst: int, zeros: int = 32, beta: float = 8.6) -> np.ndarray:
    """Band-limited resampling by a rational ratio, with a Kaiser-windowed sinc (NumPy only).

    Output sample n sits at input position n*src/dst. Only dst/gcd distinct fractional
    positions exist, so one filter is built per phase and applied to all outputs that share it."""
    if src == dst:
        return x.astype(np.float32, copy=False)
    g = math.gcd(src, dst)
    up, down = dst // g, src // g
    c = min(1.0, dst / src) * 0.97                  # cutoff, as a fraction of the input Nyquist
    half = int(math.ceil(zeros / c))                # filter half-width in input samples
    taps = np.arange(-half + 1, half + 1)           # input offsets around floor(position)
    n_out = int(len(x) * dst // src)
    xp = np.concatenate([np.zeros(half, np.float32), x.astype(np.float32), np.zeros(half + 1, np.float32)])
    y = np.empty(n_out, np.float32)
    n = np.arange(n_out, dtype=np.int64)
    num = n * down
    base, phase = num // up, num % up
    for j in range(up):
        idx = np.nonzero(phase == j)[0]
        if not len(idx):
            continue
        t = j / up - taps                           # distance from each tap to the output position
        w = np.i0(beta * np.sqrt(np.clip(1 - (t / half) ** 2, 0, None))) / np.i0(beta)
        h = (c * np.sinc(c * t) * w).astype(np.float32)
        for k in range(0, len(idx), 1 << 15):  # bounded memory: 32k outputs x taps at a time
            i = idx[k:k + (1 << 15)]
            y[i] = xp[base[i, None] + half + taps[None, :]] @ h
    return y


def write_wav(path: str | Path, x: np.ndarray, rate: int = 48000) -> None:
    """Write mono 32-bit float WAV (lossless for listening and re-use)."""
    x = np.asarray(x, dtype="<f4")
    body = x.tobytes()
    fmt = struct.pack("<HHIIHH", FLOAT, 1, rate, rate * 4, 4, 32)
    out = b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(body)) + b"WAVE"
    out += b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(body)) + body
    Path(path).write_bytes(out)


def write_wav16(path: str | Path, x: np.ndarray, rate: int = 48000) -> None:
    """Write mono 16-bit PCM WAV: half the size of float, plenty for listening previews.
    Samples past full scale are clipped, so scale loud signals down first."""
    q = np.round(np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0) * 32767).astype("<i2")
    body = q.tobytes()
    fmt = struct.pack("<HHIIHH", PCM, 1, rate, rate * 2, 2, 16)
    out = b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(body)) + b"WAVE"
    out += b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(body)) + body
    Path(path).write_bytes(out)


def rms_db(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return 20 * np.log10(max(r, 1e-12))
