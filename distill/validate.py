"""Checks shared by the local dashboard and the hosted GPU worker.

`build_recipe` turns a blend request (what the dashboard's Train button or the hosted
API sends) into a recipe dict for `train.py`, rejecting anything out of range. The caller
says how a teacher or input reference becomes a local file: the dashboard looks paths up
in the library, the worker maps upload ids to files it downloaded.

`check_nam` and `check_di` are the extra checks for files that came from strangers.
"""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path
from typing import Callable

import numpy as np

from .shaping import DEFAULT_CROSSOVERS, MAX_DRIVE_DB
from .shares import MAX_TEACHERS

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,63}$")
LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,31}$")
N_BANDS = len(DEFAULT_CROSSOVERS) + 1  # Low / Mid / High
# The model sizes the dashboard and the hosted API offer ("a2" is the default): "a2" is NAM's official A2 release
# layout (A2-Lite + A2-Full in one file, for plugins, sized by the Slim knob); "a2-full" / "a2-lite"
# are one A2 size on its own (faster to train, no Slim knob); the rest are single A1 models (any
# player, pedals included).
STUDENTS = ("a2", "a2-full", "a2-lite", "standard", "lite", "feather", "nano")
MIN_STEPS, MAX_STEPS = 100, 200_000

RATE = 48000
MAX_NAM_BYTES = 5 * 1024 * 1024
ARCHITECTURES = ("WaveNet", "LSTM", "SlimmableContainer")  # what the Rust renderer runs
MAX_DI_BYTES = 50 * 1024 * 1024
MAX_LISTEN_DIS = 4  # the user's own DIs each run renders listening previews on
MAX_DI_SECONDS = 4 * 60
MIN_DI_RATE, MAX_DI_RATE = 44_100, 192_000  # resampled to 48 kHz when used (audio.load_di)
MAX_CAB_BYTES = 4 * 1024 * 1024  # a cab impulse response: a short WAV, played in the browser
MAX_CAB_SECONDS = 3
# Speaker cabs every signed-in user can play previews through, as (file, name). They live in
# distill/cabs, outside the public static files: they are served only to play, never to download.
# The IR files are not part of the source repository (see distill/cabs/README.md); only the ones
# present are offered.
STOCK_CAB_DIR = Path(__file__).resolve().parent / "cabs"
STOCK_CABS = tuple((f, n) for f, n in (("mesa-v30-4x12.wav", "Mesa 4x12 V30"),
                                       ("ampeg-svt-8x10.wav", "Ampeg SVT 8x10 (bass)"))
                   if (STOCK_CAB_DIR / f).is_file())


def build_recipe(body: dict, teacher_path: Callable[[dict], str],
                 input_path: Callable[[str, str], str] | None = None) -> dict:
    """Validate a blend request and return the recipe.

    teacher_path(entry) returns the local path for one teacher entry, or raises ValueError.
    input_path(key, value) does the same for 'input' / 'validation_input'; None means the
    request may not choose its own inputs."""
    name = (body.get("name") or "").strip()
    if not NAME_RE.match(name):
        raise ValueError("Give the run a short name (letters, numbers, spaces, - _ .).")
    teachers = body.get("teachers") or []
    if not isinstance(teachers, list) or not teachers:
        raise ValueError("Add at least one model.")
    if len(teachers) > MAX_TEACHERS:
        raise ValueError(f"A blend can use up to {MAX_TEACHERS} models.")
    morph = body.get("mode") == "morph"
    if morph and len(teachers) < 2:
        raise ValueError("Morph needs at least two models.")
    labels = set()
    clean = []
    for t in teachers:
        if not isinstance(t, dict):
            raise ValueError("Each model must be an object.")
        label = str(t.get("label") or "").strip()
        if not LABEL_RE.match(label) or label in labels:
            raise ValueError(f"Each model needs a short unique label (letters, numbers, - _ .): {label!r}")
        labels.add(label)
        w = _number(t.get("weight", 1), "weight")
        if not 0 <= w <= 1000:
            raise ValueError("weights must be between 0 and 1000")
        entry = dict(path=teacher_path(t), label=label, weight=w)
        drive = _number(t.get("drive_db", 0), "drive_db")
        if not -MAX_DRIVE_DB <= drive <= MAX_DRIVE_DB:
            raise ValueError(f"Drive must be within ±{MAX_DRIVE_DB:g} dB.")
        if drive:
            entry["drive_db"] = drive
        bands = t.get("band_weights")
        if bands is not None:
            if (not isinstance(bands, list) or len(bands) != N_BANDS
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1000
                               for v in bands)):
                raise ValueError(f"Tone bands need {N_BANDS} values between 0 and 1000.")
            if morph:
                raise ValueError("Tone bands only apply to Mix runs, not Morph.")
            entry["band_weights"] = [float(v) for v in bands]
            # The bands decide the blend, so the amp's overall weight is its average share
            # (as the dashboard sends it). An amp with every band at zero is then out of the blend.
            entry["weight"] = sum(entry["band_weights"]) / N_BANDS
        clean.append(entry)
    if any("band_weights" in t for t in clean):
        shares = [t.get("band_weights") or [t["weight"]] * N_BANDS for t in clean]
        if any(sum(s[b] for s in shares) <= 0 for b in range(N_BANDS)):
            raise ValueError("Every tone band needs at least one model above zero.")
    if not morph and sum(t["weight"] for t in clean) <= 0:
        raise ValueError("At least one weight must be above zero.")
    steps = int(_number(body.get("steps", 12000), "steps"))
    student = body.get("student") or "a2"
    if student not in STUDENTS:  # never swap in a different size behind the user's back
        raise ValueError(f"Unknown model size {student!r}; choose one of: {', '.join(STUDENTS)}.")
    recipe = dict(name=name, mode="morph" if morph else "mix", student=student,
                  steps=min(max(steps, MIN_STEPS), MAX_STEPS),
                  teachers=clean)
    for key in ("input", "validation_input"):
        v = str(body.get(key) or "").strip()
        if v:
            if input_path is None:
                raise ValueError(f"'{key}' is not allowed here.")
            recipe[key] = input_path(key, v)
    listen = body.get("listen") or []
    if listen:
        if input_path is None:
            raise ValueError("'listen' is not allowed here.")
        if not isinstance(listen, list) or len(listen) > MAX_LISTEN_DIS:
            raise ValueError(f"Up to {MAX_LISTEN_DIS} DIs can be used for listening.")
        recipe["listen"] = []
        for e in listen:
            if not isinstance(e, dict):
                raise ValueError("Each listening DI must be an object.")
            name = re.sub(r"[\x00-\x1f\x7f]", "", str(e.get("name") or "")).strip()[:60]
            recipe["listen"].append(dict(path=input_path("listen", str(e.get("file") or "").strip()),
                                         name=name or "Your DI"))
    if body.get("calibrate_input_dbu") not in (None, ""):
        dbu = _number(body["calibrate_input_dbu"], "calibrate_input_dbu")
        if not -40 <= dbu <= 40:
            raise ValueError("calibrate_input_dbu must be between -40 and 40.")
        recipe["calibrate_input_dbu"] = dbu
    return recipe


def _number(v, what: str) -> float:
    if isinstance(v, bool):
        raise ValueError(f"{what} must be a number")
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number") from None
    if f != f or f in (float("inf"), float("-inf")):
        raise ValueError(f"{what} must be a finite number")
    return f


def check_nam(path: str | Path) -> dict:
    """Reject a .nam that is too big, not JSON of the right shape, or not something the
    renderer runs at 48 kHz. Returns the parsed top level (without weights checked)."""
    p = Path(path)
    if p.stat().st_size > MAX_NAM_BYTES:
        raise ValueError(f"{p.name} is larger than {MAX_NAM_BYTES // (1024 * 1024)} MB.")
    try:
        d = json.loads(p.read_bytes())
    except (ValueError, UnicodeDecodeError):
        raise ValueError(f"{p.name} is not a valid .nam file (not JSON).") from None
    if not isinstance(d, dict) or not isinstance(d.get("config"), dict):
        raise ValueError(f"{p.name} is not a valid .nam file (no config).")
    arch = d.get("architecture")
    if arch not in ARCHITECTURES:
        raise ValueError(f"{p.name}: architecture {arch!r} is not supported.")
    if arch == "SlimmableContainer":
        subs = d["config"].get("submodels")
        if not isinstance(subs, list) or not subs or not all(
                isinstance(s, dict) and isinstance(s.get("model"), dict)
                and s["model"].get("architecture") in ("WaveNet", "LSTM") for s in subs):
            raise ValueError(f"{p.name}: malformed SlimmableContainer.")
    elif not isinstance(d.get("weights"), list):
        raise ValueError(f"{p.name} has no weights.")
    if d.get("sample_rate") not in (None, RATE):
        raise ValueError(f"{p.name} is a {d.get('sample_rate')} Hz model; only 48 kHz models are supported.")
    return d


def check_di(path: str | Path) -> None:
    """A DI (capture input) must be a mono or stereo WAV at 44.1 to 192 kHz, at most 4 minutes
    and 50 MB, in a sample format audio.read_wav understands."""
    p = Path(path)
    size = p.stat().st_size
    if size > MAX_DI_BYTES:
        raise ValueError(f"{p.name} is larger than {MAX_DI_BYTES // (1024 * 1024)} MB.")
    with open(p, "rb") as f:
        head = f.read(12)
        if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise ValueError(f"{p.name} is not a WAV file.")
        fmt, data_bytes, data_at = None, None, 0
        # Walk every chunk: the reader (audio.py) uses the last fmt and data chunks it finds, so a
        # file with two of either could pass here and decode as something else on the GPU.
        while True:
            h = f.read(8)
            if len(h) < 8:
                break
            cid, n = h[:4], struct.unpack("<I", h[4:])[0]
            if cid in (b"fmt ", b"data") and (fmt if cid == b"fmt " else data_bytes) is not None:
                raise ValueError(f"{p.name}'s header is damaged; re-export it from your DAW.")
            if cid == b"fmt ":
                fmt = f.read(min(n, 64))
                f.seek(n - len(fmt) + (n & 1), 1)
            elif cid == b"data":
                data_at = f.tell()
                data_bytes = max(0, min(n, size - data_at))  # a header can claim more than the file holds
                f.seek(n + (n & 1), 1)
            else:
                f.seek(n + (n & 1), 1)
            if f.tell() >= size:
                break
    if fmt is None or len(fmt) < 16 or data_bytes is None:
        raise ValueError(f"{p.name} is missing its format or audio data.")
    tag, channels, rate, _, align, bits = struct.unpack("<HHIIHH", fmt[:16])
    if tag == 0xFFFE and len(fmt) >= 26:  # WAVE_FORMAT_EXTENSIBLE: the real format is in the sub-format
        tag = struct.unpack("<H", fmt[24:26])[0]
    if channels not in (1, 2):
        raise ValueError(f"{p.name} has {channels} channels; it must be mono or stereo.")
    if not MIN_DI_RATE <= rate <= MAX_DI_RATE:
        raise ValueError(f"{p.name} is {rate} Hz; it must be between 44.1 and 192 kHz.")
    if (tag, bits) not in ((1, 16), (1, 24), (1, 32), (3, 32), (3, 64)):
        raise ValueError(f"{p.name} must be 16, 24 or 32-bit PCM, or 32/64-bit float.")
    # The reader steps through the data by the frame size, so a header whose block size doesn't
    # match its channels and bits decodes wrongly (or not at all) on the GPU, after we've paid for it.
    if align != channels * bits // 8:
        raise ValueError(f"{p.name}'s header is damaged; re-export it from your DAW.")
    if data_bytes // align > MAX_DI_SECONDS * rate:
        raise ValueError(f"{p.name} is longer than {MAX_DI_SECONDS // 60} minutes.")
    if data_bytes < align:
        raise ValueError(f"{p.name} has no audio in it.")
    if tag == 3:  # float: some plugins write NaN or Inf on overload, which would poison training
        frames = data_bytes // align
        x = np.memmap(p, dtype="<f4" if bits == 32 else "<f8", mode="r", offset=data_at, shape=(frames * channels,))
        try:
            for i in range(0, len(x), 1 << 20):
                if not np.isfinite(x[i:i + (1 << 20)]).all():
                    raise ValueError(f"{p.name} has broken samples (NaN or infinity); re-export it from your DAW.")
        finally:
            del x


def check_cab(path: str | Path) -> float:
    """A cab impulse response: a WAV as check_di allows, at most MAX_CAB_SECONDS and
    MAX_CAB_BYTES, and not silent. Returns its length in seconds."""
    p = Path(path)
    if p.stat().st_size > MAX_CAB_BYTES:
        raise ValueError(f"{p.name} is larger than {MAX_CAB_BYTES // (1024 * 1024)} MB; a cab IR is a short WAV.")
    check_di(p)
    from .audio import read_wav_channels
    x, rate = read_wav_channels(p)
    seconds = len(x) / rate
    if seconds > MAX_CAB_SECONDS:
        raise ValueError(f"{p.name} is {seconds:.1f} s long; a cab IR is at most {MAX_CAB_SECONDS} s.")
    if not np.abs(x).max() > 1e-4:
        raise ValueError(f"{p.name} is silent; it doesn't look like a cab IR.")
    return seconds
