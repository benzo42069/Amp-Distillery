"""Minimal WAV reading/writing with no dependencies beyond NumPy.

Reads mono or multichannel PCM 16/24/32-bit and float32/64 WAV files (including
WAVE_FORMAT_EXTENSIBLE). Multichannel files are reduced to their first channel,
because NAM capture signals and guitar DIs are mono.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

PCM = 1
FLOAT = 3
EXTENSIBLE = 0xFFFE


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Return (mono float32 samples in [-1, 1], sample rate)."""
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
    return np.ascontiguousarray(x.reshape(-1, channels)[:, 0]), rate


def write_wav(path: str | Path, x: np.ndarray, rate: int = 48000) -> None:
    """Write mono 32-bit float WAV (lossless for listening and re-use)."""
    x = np.asarray(x, dtype="<f4")
    body = x.tobytes()
    fmt = struct.pack("<HHIIHH", FLOAT, 1, rate, rate * 4, 4, 32)
    out = b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(body)) + b"WAVE"
    out += b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(body)) + body
    Path(path).write_bytes(out)


def rms_db(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return 20 * np.log10(max(r, 1e-12))
