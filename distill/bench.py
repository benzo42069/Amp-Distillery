"""Time Distill on this machine, for pricing and for checking one device against another.

    python -m distill bench                      synthetic teachers, Quick + Normal runs
    python -m distill bench --teacher a.nam --teacher b.nam
    python -m distill bench --steps 2000 --device cpu
    python -m distill bench --parallel 1 2 4      also run 1, 2 and 4 trainings at once

Without --teacher it makes its own teachers: Standard students with random weights,
exported as .nam files. They are not amps, but rendering and training cost the same, so
the timings hold. Pass real teachers when you also want to listen to the result.

Runs train on the TONE3000 sweep in distill/signals when it is there. Without it (a fresh
clone: the sweep isn't redistributed) they use a synthetic signal of the same length and rate,
so timings still compare, but ESR values only compare between runs on the same signal.

Each run uses a fresh render cache, so render time is the uncached (first-time) cost.
Results print as a table and are saved to bench-result.json in the output folder. Run
the same command, with the same teachers, on another machine (for example the Mac) and
compare: the steps/s tell you speed; best val ESR should agree closely (not exactly,
since GPUs and CPUs round differently).

--parallel N [N ...] answers "how many users can one GPU serve?": it starts N trainings at
the same moment, each its own process with its own render cache (like N separate users),
and reports runs per hour and cost per run for each N. If 4 at once finish in barely more
time than 1, one GPU can serve about 4 users at a time.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

from . import teachers as T
from .audio import write_wav
from .student import Student, save_nam
from .train import DEFAULT_SIGNAL, pick_device, train

PRICE_PER_HOUR = 0.58  # RunPod Serverless, 16 GB Flex tier (Nov 2026); override with --price


def synthetic_teachers(folder: Path, n: int) -> list[Path]:
    paths = []
    for i in range(n):
        torch.manual_seed(1000 + i)
        m = Student("standard")
        p = folder / f"synthetic-teacher-{i + 1}.nam"
        save_nam(m.export(metadata=dict(name=p.stem)), p)
        paths.append(p)
    return paths


def _watch(run_dir: Path, marks: dict, done: threading.Event) -> None:
    """Record when the run first reaches each phase (rendering, training, exporting)."""
    prog = run_dir / "progress.json"
    while not done.is_set():
        try:
            phase = json.loads(prog.read_text()).get("phase")
            if phase and phase not in marks:
                marks[phase] = time.time()
        except (OSError, ValueError):
            pass
        time.sleep(0.1)


def bench_signal(out: Path) -> Path | None:
    """None (the recipe default, the TONE3000 sweep) when the sweep is present; otherwise a
    deterministic synthetic stand-in of the same shape: 190 s at 48 kHz, log sweeps at several
    levels plus band-limited noise bursts."""
    if DEFAULT_SIGNAL.is_file():
        return None
    p = out / "synthetic-signal.wav"
    if not p.is_file():
        rate, seconds = 48000, 190
        rng = np.random.default_rng(0)
        t = np.arange(10 * rate) / rate
        f0, f1 = 20.0, 20000.0
        k = np.log(f1 / f0) / t[-1]
        sweep = np.sin(2 * np.pi * f0 * (np.exp(k * t) - 1) / k)
        parts = []
        while sum(len(x) for x in parts) < seconds * rate:
            parts.append(sweep * 10 ** (rng.uniform(-30, 0) / 20))
            noise = np.convolve(rng.standard_normal(5 * rate), np.ones(8) / 8, mode="same")
            parts.append(noise / np.abs(noise).max() * 10 ** (rng.uniform(-30, -3) / 20))
        write_wav(p, np.concatenate(parts)[: seconds * rate].astype(np.float32), rate)
    print(f"No {DEFAULT_SIGNAL.name} in distill/signals; using a synthetic signal ({p.name}).", flush=True)
    return p


def _input(signal: Path | None) -> dict:
    return dict(input=str(signal)) if signal else {}


def run_one(name: str, teachers: list[Path], steps: int, student: str, device: str,
            out: Path, seed: int, signal: Path | None = None) -> dict:
    recipe_dir = out / "recipes"
    recipe_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(tempfile.mkdtemp(prefix="render-cache-", dir=out))
    recipe = dict(name=name, mode="mix", student=student, steps=steps, device=device, seed=seed,
                  cache_dir=str(cache), **_input(signal),
                  teachers=[dict(path=str(p.resolve()), weight=1.0, label=p.stem) for p in teachers])
    rp = recipe_dir / f"{name}.json"
    rp.write_text(json.dumps(recipe, indent=2))
    run_dir = out / "runs" / name
    marks: dict = {}
    done = threading.Event()
    watcher = threading.Thread(target=_watch, args=(run_dir, marks, done), daemon=True)
    t0 = time.time()
    watcher.start()
    try:
        train(rp, out / "runs")
    finally:
        done.set()
        watcher.join()
    t_end = time.time()
    report = json.loads((run_dir / "report.json").read_text())
    t_train = marks.get("training", t0)
    t_export = marks.get("exporting", t_end)
    train_s = max(t_export - t_train, 1e-9)
    total_s = t_end - t0
    return dict(name=name, steps=steps, student=student, teachers=len(teachers),
                device=report["device"], render_and_load_s=round(t_train - t0, 2),
                train_s=round(train_s, 2), export_s=round(t_end - t_export, 2),
                total_s=round(total_s, 2), steps_per_s=round(steps / train_s, 1),
                best_val_esr=report["best_mean_val_esr"])


def run_parallel(n: int, teachers: list[Path], steps: int, student: str, device: str,
                 out: Path, seed: int, price: float, signal: Path | None = None) -> dict:
    """Start n identical trainings at once, as separate processes, and time them."""
    base = out / f"parallel-{n}"
    recipes, runs = base / "recipes", base / "runs"
    recipes.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in range(n):
        name = f"p{n}-{i + 1}"
        cache = Path(tempfile.mkdtemp(prefix="render-cache-", dir=base))
        recipe = dict(name=name, mode="mix", student=student, steps=steps, device=device, seed=seed + i,
                      cache_dir=str(cache), **_input(signal),
                      teachers=[dict(path=str(p.resolve()), weight=1.0, label=p.stem) for p in teachers])
        rp = recipes / f"{name}.json"
        rp.write_text(json.dumps(recipe, indent=2))
        jobs.append(dict(name=name, recipe=rp, run_dir=runs / name, marks={}))
    done = threading.Event()
    watchers = [threading.Thread(target=_watch, args=(j["run_dir"], j["marks"], done), daemon=True) for j in jobs]
    for w in watchers:
        w.start()
    # Give each run an equal share of the CPU cores (rendering and data loading run there),
    # as separate worker containers on one machine would get. Without this the runs fight
    # over every core and all of them slow down.
    share = str(max(1, (os.cpu_count() or 1) // n))
    env = dict(os.environ, OMP_NUM_THREADS=share, MKL_NUM_THREADS=share, DISTILL_RENDER_WORKERS=share)
    t0 = time.time()
    for j in jobs:
        log = open(base / f"{j['name']}.log", "w")
        j["proc"] = subprocess.Popen([sys.executable, "-m", "distill", "train", str(j["recipe"]), "--out", str(runs)],
                                     stdout=log, stderr=subprocess.STDOUT, cwd=str(T.REPO), env=env)
    for j in jobs:
        j["proc"].wait()
        j["end"] = time.time()
    done.set()
    for w in watchers:
        w.join()
    failed = [j["name"] for j in jobs if j["proc"].returncode != 0]
    if failed:
        raise RuntimeError(f"parallel run(s) failed: {', '.join(failed)}; see the .log files in {base}")
    wall = max(j["end"] for j in jobs) - t0
    train_s = [j["marks"].get("exporting", j["end"]) - j["marks"].get("training", t0) for j in jobs]
    return dict(parallel=n, steps=steps, wall_s=round(wall, 1),
                mean_train_s=round(sum(train_s) / n, 1),
                steps_per_s_each=round(steps / (sum(train_s) / n), 1),
                steps_per_s_total=round(n * steps / max(train_s), 1),
                runs_per_hour=round(n / wall * 3600, 1),
                cost_per_run_usd=round(wall / 3600 * price / n, 4))


def main(a) -> None:
    out = Path(a.out or "bench-output").resolve()
    out.mkdir(parents=True, exist_ok=True)
    T.ensure_runner()
    if a.teacher:
        teachers = [T.resolve(p) for p in a.teacher]
    else:
        tdir = out / "synthetic-teachers"
        tdir.mkdir(exist_ok=True)
        teachers = synthetic_teachers(tdir, a.teachers)
    signal = bench_signal(out)
    device = str(pick_device(a.device))
    gpu = torch.cuda.get_device_name(0) if device.startswith("cuda") else None
    print(f"Device: {device}{f' ({gpu})' if gpu else ''}; {len(teachers)} teacher(s)", flush=True)

    steps_list = a.steps or [2000, 12000]
    results = [run_one(f"bench-{s}", teachers, s, a.student, device, out, a.seed, signal) for s in steps_list]
    for r in results:
        r["gpu_cost_usd"] = round(r["total_s"] / 3600 * a.price, 4)

    parallel = []
    for n in a.parallel or []:
        print(f"\nParallel: {n} training(s) of {a.parallel_steps} steps at once...", flush=True)
        parallel.append(run_parallel(n, teachers, a.parallel_steps, a.student, device, out, a.seed, a.price, signal))

    summary = dict(machine=platform.node(), platform=platform.platform(), torch=torch.__version__,
                   device=device, gpu=gpu, cpus=os.cpu_count(), price_per_hour=a.price,
                   signal=str(signal or DEFAULT_SIGNAL),
                   results=results, parallel=parallel)
    (out / "bench-result.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{'run':<12}{'steps/s':>9}{'render':>9}{'train':>9}{'total':>9}{'cost':>9}  best val ESR")
    for r in results:
        print(f"{r['name']:<12}{r['steps_per_s']:>9}{r['render_and_load_s']:>8.0f}s{r['train_s']:>8.0f}s"
              f"{r['total_s']:>8.0f}s{'$' + format(r['gpu_cost_usd'], '.3f'):>9}  {r['best_val_esr']:.5f}")
    if parallel:
        one = parallel[0]["runs_per_hour"]
        print(f"\n{'at once':<9}{'wall':>8}{'each steps/s':>14}{'runs/hour':>11}{'vs first':>10}{'cost/run':>10}")
        for p in parallel:
            print(f"{p['parallel']:<9}{p['wall_s']:>7.0f}s{p['steps_per_s_each']:>14}{p['runs_per_hour']:>11}"
                  f"{p['runs_per_hour'] / one:>9.1f}x{'$' + format(p['cost_per_run_usd'], '.3f'):>10}")
        print(f"(each parallel run is {a.parallel_steps} steps; 'vs first' compares runs/hour with the first row)")
    print(f"\nCost assumes ${a.price}/hr for the whole run. Saved {out / 'bench-result.json'}")
