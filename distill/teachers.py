"""Find teacher .nam files and render audio through them with the repo's Rust NAM runner.

Renders are cached by (model bytes, input bytes, width, input gain), so re-running a
recipe only renders teachers it has not seen before.
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
RUNNER_DIR = REPO / "qualification" / "runner"
# A container ships a prebuilt renderer and points DISTILL_RUNNER at it.
RUNNER_BIN = Path(os.environ.get("DISTILL_RUNNER") or RUNNER_DIR / "target" / "release" / "nam-qualification")
# Teacher models live outside the repo: ~/NAM by default, or the folder in DISTILL_TEACHERS.
# One subfolder per pack shows up as one group in the dashboard.
LIBRARY = Path(os.environ.get("DISTILL_TEACHERS") or Path.home() / "NAM").expanduser()
# Hosted worker: every file is downloaded into a scratch folder and named by absolute path,
# so never fall back to the library or the repo, and give each render hard limits.
WORKER_MODE = os.environ.get("DISTILL_WORKER") == "1"
RENDER_TIMEOUT = float(os.environ.get("DISTILL_RENDER_TIMEOUT") or 0) or None  # seconds per teacher
RENDER_MEMORY_MB = int(os.environ.get("DISTILL_RENDER_MEMORY_MB") or 0)  # address-space cap, Linux only
SKIP_DIRS = {"gain", "qualification", "triage", "distill", ".git", "runs"}
WARMUP = 8192  # zero samples fed before rendering; above every corpus model's receptive field


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ensure_runner() -> Path:
    """Build the Rust renderer the first time it is needed."""
    if not RUNNER_BIN.exists():
        if os.environ.get("DISTILL_RUNNER"):
            raise FileNotFoundError(f"DISTILL_RUNNER points at {RUNNER_BIN}, which does not exist")
        print("Building the Rust NAM renderer (one-time, about a minute)...", flush=True)
        subprocess.run(["cargo", "build", "--release"], cwd=RUNNER_DIR, check=True)
    return RUNNER_BIN


def check(path: str | Path, out_dir: str | Path) -> dict:
    """`nam-qualification check` on one .nam: every width, block-size partitions, reset,
    container vs standalone submodel, and (containers) every dial position."""
    r = subprocess.run([str(ensure_runner()), "check", str(path), str(out_dir)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"nam-qualification check crashed on {Path(path).name}: {r.stdout}{r.stderr}")
    return json.loads(r.stdout)


def check_failures(result: dict) -> list:
    """Everything a `check` result reports as failing (empty when the file passes)."""
    bad = [] if result["load"] == "passed" else [result]
    for w in result["widths"]:
        bad += [(w["width_index"], k) for k, v in w.items() if isinstance(v, dict) and v.get("pass") is False]
        bad += [(w["width_index"], p["schedule"]) for p in w["partitions"] if not p["comparison"]["pass"]]
        bad += [(w["width_index"], "dial", d) for d in w["dial_selection"] if d["actual_index"] != d["expected_index"]]
        if not w["output_finite"]:
            bad.append((w["width_index"], "output_finite"))
        for k in ("processing_heap_operations_max", "reset_heap_operations", "cold_reset_heap_operations"):
            if w[k] != [0, 0]:
                bad.append((w["width_index"], k, w[k]))
    return bad


def describe(path: str | Path) -> dict:
    """Summarize one .nam file without loading its weights into a model."""
    d = json.loads(Path(path).read_text())
    meta = d.get("metadata") or {}
    widths = 1
    if d.get("architecture") == "SlimmableContainer":
        subs = d["config"].get("submodels", [])
        widths = len(subs)
        if not meta and subs:
            meta = subs[-1]["model"].get("metadata") or {}
    return {
        "path": str(Path(path)),
        "name": meta.get("name") or Path(path).stem,
        "architecture": d.get("architecture"),
        "widths": widths,
        "sample_rate": d.get("sample_rate"),
        "gear_type": meta.get("gear_type"),
        "gear_make": meta.get("gear_make"),
        "gear_model": meta.get("gear_model"),
        "modeled_by": meta.get("modeled_by"),
        "input_level_dbu": meta.get("input_level_dbu"),
        "loudness": meta.get("loudness"),
    }


def catalog(root: str | Path | None = None, find: str | None = None) -> list[dict]:
    """Every .nam under `root` (default: the teacher library). Paths are relative to the
    library, or absolute for any other root."""
    root = Path(root).expanduser() if root else LIBRARY
    if not root.is_dir():
        return []
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel = Path(dirpath).relative_to(root)
        if rel.parts and rel.parts[0] in SKIP_DIRS:
            dirnames[:] = []
            continue
        for fn in filenames:
            if fn.endswith(".nam"):
                p = Path(dirpath) / fn
                if find and find.lower() not in str(p.relative_to(root)).lower():
                    continue
                info = describe(p)
                info["path"] = str(p.relative_to(root)) if root == LIBRARY else str(p)
                out.append(info)
    return sorted(out, key=lambda r: r["path"])


def resolve(path: str) -> Path:
    if WORKER_MODE:
        p = Path(path)
        if not p.is_absolute() or not p.is_file():
            raise FileNotFoundError(path)
        return p
    p = Path(path).expanduser()
    if not p.is_absolute() and not p.exists():
        p = LIBRARY / p if (LIBRARY / p).exists() else REPO / p
    if not p.exists():
        raise FileNotFoundError(path)
    return p


def input_gain_db(model_dbu: float | None, interface_dbu: float | None) -> float:
    """Gain the NAM plugin applies when input calibration is on.

    `model_dbu` is the level that corresponded to digital full scale when the capture
    was made; `interface_dbu` is the same for the interface feeding the model.
    """
    if model_dbu is None or interface_dbu is None:
        return 0.0
    return float(interface_dbu) - float(model_dbu)


def render(nam: str | Path, x: np.ndarray, cache_dir: Path, width: int = -1,
           gain_db: float = 0.0, input_tag: str = "") -> np.ndarray:
    """Run `x` through a teacher. width=-1 picks the largest available width."""
    nam = Path(nam)
    info = describe(nam)
    if width < 0:
        width = info["widths"] - 1
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{sha256(nam)}|{input_tag}|{width}|{gain_db:.6f}".encode()).hexdigest()[:24]
    out = cache_dir / f"{key}.f32"
    if out.exists() and out.stat().st_size == 4 * len(x):
        return np.fromfile(out, "<f4")
    src = cache_dir / f"{key}.in.f32"
    (x * np.float32(10 ** (gain_db / 20))).astype("<f4").tofile(src)
    tmp = out.with_suffix(".tmp")
    proc = subprocess.Popen([str(ensure_runner()), "render", str(nam), str(width), str(src), str(tmp),
                             "512", str(WARMUP)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if RENDER_MEMORY_MB and hasattr(resource, "prlimit"):  # Linux only; the worker image is Linux
        cap = RENDER_MEMORY_MB * 1024 * 1024
        try:
            resource.prlimit(proc.pid, resource.RLIMIT_AS, (cap, cap))
        except ProcessLookupError:
            pass  # already finished
    try:
        stdout, stderr = proc.communicate(timeout=RENDER_TIMEOUT)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise RuntimeError(f"render of {nam.name} took longer than {RENDER_TIMEOUT:.0f} s") from None
    finally:
        src.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"render failed for {nam}: {stdout}{stderr}")
    tmp.rename(out)
    return np.fromfile(out, "<f4")


def render_workers() -> int:
    """How many teacher renders run at once by default: one per core, less one for the rest."""
    return int(os.environ.get("DISTILL_RENDER_WORKERS") or 0) or max(1, (os.cpu_count() or 2) - 1)


def render_many(jobs: list[dict], x: np.ndarray, cache_dir: Path, input_tag: str,
                workers: int | None = None, on_done=None) -> list[np.ndarray]:
    """jobs: dicts with 'path' and 'gain_db'. Renders in parallel, preserves order."""
    ensure_runner()
    workers = workers or render_workers()

    def one(job):
        y = render(job["path"], x, cache_dir, gain_db=job.get("gain_db", 0.0), input_tag=input_tag)
        print(f"  rendered {Path(job['path']).name}", flush=True)
        if on_done:
            on_done(job)
        return y

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, jobs))
