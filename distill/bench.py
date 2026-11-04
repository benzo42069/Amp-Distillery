"""Time Distill on this machine, for pricing and for checking one device against another.

    python -m distill bench                      synthetic teachers, Quick + Normal runs
    python -m distill bench --teacher a.nam --teacher b.nam
    python -m distill bench --steps 2000 --device cpu

Without --teacher it makes its own teachers: Standard students with random weights,
exported as .nam files. They are not amps, but rendering and training cost the same, so
the timings hold. Pass real teachers when you also want to listen to the result.

Each run uses a fresh render cache, so render time is the uncached (first-time) cost.
Results print as a table and are saved to bench-result.json in the output folder. Run
the same command, with the same teachers, on another machine (for example the Mac) and
compare: the steps/s tell you speed; best val ESR should agree closely (not exactly,
since GPUs and CPUs round differently).
"""
from __future__ import annotations

import json
import platform
import tempfile
import threading
import time
from pathlib import Path

import torch

from . import teachers as T
from .student import Student, save_nam
from .train import pick_device, train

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


def run_one(name: str, teachers: list[Path], steps: int, student: str, device: str,
            out: Path, seed: int) -> dict:
    recipe_dir = out / "recipes"
    recipe_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(tempfile.mkdtemp(prefix="render-cache-", dir=out))
    recipe = dict(name=name, mode="mix", student=student, steps=steps, device=device, seed=seed,
                  cache_dir=str(cache),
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
    device = str(pick_device(a.device))
    gpu = torch.cuda.get_device_name(0) if device.startswith("cuda") else None
    print(f"Device: {device}{f' ({gpu})' if gpu else ''}; {len(teachers)} teacher(s)", flush=True)

    steps_list = a.steps or [2000, 12000]
    results = [run_one(f"bench-{s}", teachers, s, a.student, device, out, a.seed) for s in steps_list]
    for r in results:
        r["gpu_cost_usd"] = round(r["total_s"] / 3600 * a.price, 4)

    summary = dict(machine=platform.node(), platform=platform.platform(), torch=torch.__version__,
                   device=device, gpu=gpu, price_per_hour=a.price, results=results)
    (out / "bench-result.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{'run':<12}{'steps/s':>9}{'render':>9}{'train':>9}{'total':>9}{'cost':>9}  best val ESR")
    for r in results:
        print(f"{r['name']:<12}{r['steps_per_s']:>9}{r['render_and_load_s']:>8.0f}s{r['train_s']:>8.0f}s"
              f"{r['total_s']:>8.0f}s{'$' + format(r['gpu_cost_usd'], '.3f'):>9}  {r['best_val_esr']:.5f}")
    print(f"\nCost assumes ${a.price}/hr for the whole run. Saved {out / 'bench-result.json'}")
