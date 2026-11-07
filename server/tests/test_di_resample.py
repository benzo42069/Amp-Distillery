"""Uploaded DIs at other rates or in stereo become 48 kHz mono (distill.audio.load_di)."""
import struct

import numpy as np
import pytest

from distill.audio import load_di, resample


def _wav(p, x, rate):
    """x: (frames, channels) float in [-1, 1], written as 24-bit PCM."""
    frames, ch = x.shape
    v = np.round(np.clip(x, -1, 1 - 2 ** -23) * (1 << 23)).astype("<i4").reshape(-1)
    body = np.stack([v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF], 1).astype(np.uint8).tobytes()
    fmt = struct.pack("<HHIIHH", 1, ch, rate, rate * 3 * ch, 3 * ch, 24)
    p.write_bytes(b"RIFF" + struct.pack("<I", 36 + len(body)) + b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt
                  + b"data" + struct.pack("<I", len(body)) + body)
    return p


def _peak_hz(y, rate):
    w = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    return np.argmax(w) * rate / len(y)


@pytest.mark.parametrize("src", [44100, 88200, 96000, 192000])
def test_tone_keeps_its_pitch_level_and_length(src):
    t = np.arange(src) / src
    y = resample((0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32), src, 48000)
    assert len(y) == 48000
    mid = y[4800:-4800]
    assert abs(_peak_hz(mid, 48000) - 1000) < 2
    assert abs(np.sqrt(np.mean(mid ** 2)) - 0.5 / np.sqrt(2)) < 0.005


def test_content_above_48k_nyquist_is_removed():
    src = 96000
    t = np.arange(src) / src
    y = resample((0.5 * np.sin(2 * np.pi * 30000 * t)).astype(np.float32), src, 48000)  # would alias to 18 kHz
    assert np.sqrt(np.mean(y[4800:-4800] ** 2)) < 0.005


def test_48k_is_unchanged():
    x = np.random.default_rng(0).uniform(-0.5, 0.5, 1000).astype(np.float32)
    assert np.array_equal(resample(x, 48000, 48000), x)


def test_stereo_keeps_the_louder_channel(tmp_path):
    t = np.arange(44100) / 44100
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    x = np.stack([np.zeros_like(tone), tone], 1)  # DI on the right input, left silent
    y = load_di(_wav(tmp_path / "di.wav", x, 44100))
    assert len(y) == 48000
    assert abs(_peak_hz(y[4800:-4800], 48000) - 440) < 2
    assert np.sqrt(np.mean(y[4800:-4800] ** 2)) > 0.3
