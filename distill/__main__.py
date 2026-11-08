"""python -m distill <command>

  dashboard [--port 8770]                      local web app: pick models, train, listen, export
  list   [--find TEXT] [--recipe-out FILE]    show teacher models; optionally start a recipe
  train  RECIPE.json [--steps N] [--out DIR]   render teachers, train, export .nam file(s)
  export RUN_DIR --blend LABEL=W [...] --name NAME
                                               morph runs: write a new blend point as a .nam
  bench  [--teacher A.nam ...] [--steps N ...]  time renders and training on this machine
  worker [--once JOB.json]                     hosted GPU worker (RunPod Serverless handler)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Every student size train.py accepts (train.STUDENTS; named here so --help needs no torch).
STUDENTS = ("standard", "lite", "feather", "nano", "a2-lite", "a2-full", "a2")
STUDENT_HELP = ("model size (default: the recipe's, else a2). a2 = A2 (plugins): A2-Lite + A2-Full in "
                "one file, like NAM's official A2 releases. standard/lite/feather/nano = one A1 model for any "
                "player (pedals, e.g. nano). a2-full / a2-lite = one A2 size on its own (no Slim knob)")


def cmd_list(a):
    from . import teachers as T
    rows = T.catalog(find=a.find)
    for r in rows:
        print(f"{r['modeled_by'] or '?':<20} {r['gear_type'] or '?':<8} "
              f"{'' if r['input_level_dbu'] is None else round(r['input_level_dbu'], 1):>6}  {r['path']}")
    print(f"\n{len(rows)} model(s)")
    if a.recipe_out:
        recipe = {
            "name": Path(a.recipe_out).stem,
            "mode": "mix",
            "input": "PATH/TO/capture-signal.wav",
            "validation_input": None,
            "student": "a2",
            "teachers": [{"path": r["path"], "weight": 1.0, "label": Path(r["path"]).stem} for r in rows],
        }
        Path(a.recipe_out).write_text(json.dumps(recipe, indent=2))
        print(f"Wrote {a.recipe_out}: set 'input', adjust weights/labels, then run train.")


def cmd_train(a):
    from .train import train
    train(a.recipe, a.out, a.steps, a.student)


def cmd_export(a):
    from .train import export, load_student
    model, ck = load_student(Path(a.run_dir))
    if not ck["n_tones"]:
        sys.exit("This run is a 'mix' run: its single .nam is already in the run folder.")
    weights = [0.0] * len(ck["labels"])
    for item in a.blend:
        label, _, w = item.rpartition("=")
        if label not in ck["labels"]:
            sys.exit(f"unknown label {label!r}; this run has: {', '.join(ck['labels'])}")
        weights[ck["labels"].index(label)] = float(w)
    export(Path(a.run_dir), weights, f"{a.name}.nam", model)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m distill", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("list")
    s.add_argument("--find")
    s.add_argument("--recipe-out")
    s.set_defaults(fn=cmd_list)
    s = sub.add_parser("train")
    s.add_argument("recipe")
    s.add_argument("--steps", type=int)
    s.add_argument("--student", choices=STUDENTS, help=STUDENT_HELP)
    s.add_argument("--out")
    s.set_defaults(fn=cmd_train)
    s = sub.add_parser("dashboard")
    s.add_argument("--port", type=int, default=8770)
    s.add_argument("--no-browser", action="store_true")
    s.set_defaults(fn=lambda a: __import__("distill.dashboard", fromlist=["serve"]).serve(a.port, not a.no_browser))
    s = sub.add_parser("export")
    s.add_argument("run_dir")
    s.add_argument("--blend", nargs="+", required=True, metavar="LABEL=WEIGHT")
    s.add_argument("--name", required=True)
    s.set_defaults(fn=cmd_export)
    s = sub.add_parser("bench")
    s.add_argument("--teacher", action="append", help="a teacher .nam (repeat); default: synthetic")
    s.add_argument("--teachers", type=int, default=2, help="how many synthetic teachers (default 2)")
    s.add_argument("--steps", type=int, action="append", help="run length (repeat); default 2000 and 12000")
    s.add_argument("--student", default="standard", choices=list(STUDENTS), help=STUDENT_HELP)
    s.add_argument("--device", default="auto")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--parallel", type=int, nargs="+", metavar="N",
                   help="also run N trainings at once, for each N given (e.g. --parallel 1 2 4)")
    s.add_argument("--parallel-steps", type=int, default=2000, help="steps per parallel run (default 2000)")
    s.add_argument("--price", type=float, default=0.58, help="GPU $/hour for the cost column")
    s.add_argument("--out", help="output folder (default ./bench-output)")
    s.set_defaults(fn=lambda a: __import__("distill.bench", fromlist=["main"]).main(a))
    s = sub.add_parser("worker")
    s.add_argument("--once", metavar="JOB.json", help="run one job from a file instead of serving RunPod")
    s.set_defaults(fn=lambda a: __import__("distill.worker", fromlist=["main"]).main(a))
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
