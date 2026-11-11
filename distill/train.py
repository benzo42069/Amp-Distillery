"""Train one student from several teacher NAM models.

Two modes:
  mix    The student learns a single target: the teachers run in parallel on the same
         input, each level-matched, then mixed by the recipe weights. One .nam out.
  morph  The student learns every teacher at once, each tagged with a learned tone
         vector. Any weighted mix of those vectors can then be exported as its own .nam
         (including mixes it never heard during training).
"""
from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import torch

from . import shaping as S
from . import teachers as T
from .shares import MAX_TEACHERS, blend_shares, distinctness, neuron_stats, pick_excerpt
from .audio import load_di, read_wav, rms_db, write_wav16
from .student import PRESETS, Student, save_nam
from .student_a2 import A2_PRESETS, A2Pack, A2Student

RATE = 48000
# Every student size: the A1 sizes (single-file, any NAM player), the single A2 sizes, and
# "a2": the official A2 release layout, one file holding A2-Lite and A2-Full (A2_SPEC.md §6).
A2_RELEASE = "a2"
STUDENTS = (*PRESETS, *A2_PRESETS, A2_RELEASE)
DEFAULT_SIGNAL = Path(__file__).resolve().parent / "signals" / "T3K-sweep-v3.wav"
# Built-in DI clips the Listen section plays every run through (the capture sweep is never used).
LISTEN_DIR = Path(__file__).resolve().parent / "signals" / "listen"
LISTEN_CLIPS = (("guitar-1.wav", "Guitar 1"), ("guitar-2.wav", "Guitar 2"),
                ("bass-1.wav", "Bass guitar 1"), ("bass-2.wav", "Bass guitar 2"))
LISTEN_SECONDS = 12   # each clip is cut to this length
MAX_LISTEN_FILES = 64  # preview WAVs per run; morph runs with many tones get fewer clips
DEFAULTS = dict(
    mode="mix", student="a2", steps=12000, batch=16, segment=8192, lr=0.004,
    lr_final=0.00005, preemph=0.85, embed_dim=8, validation_fraction=0.1,
    normalize_loudness=True, target_rms_db=-18.0, calibrate_input_dbu=None,
    eval_every=500, seed=0, device="auto", exports=[], align=True, crossovers=None,
)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_recipe(path: str | Path, student: str | None = None) -> dict:
    """Read and check a recipe; `student` (e.g. `train --student`) replaces the recipe's size."""
    path = Path(path)
    r = dict(DEFAULTS)
    r.update(json.loads(path.read_text()))
    if student:
        r["student"] = student
    r["_dir"] = str(path.resolve().parent)
    if not r.get("input"):
        r["input"] = str(DEFAULT_SIGNAL)
    if r["mode"] not in ("mix", "morph"):
        raise ValueError("mode must be 'mix' or 'morph'")
    if r["student"] not in STUDENTS:
        raise ValueError(f"unknown student {r['student']!r}; choose from {', '.join(STUDENTS)}")
    if not r.get("teachers"):
        raise ValueError("recipe has no teachers")
    if len(r["teachers"]) > MAX_TEACHERS:
        raise ValueError(f"recipe has {len(r['teachers'])} teachers; the most a blend can use is {MAX_TEACHERS}")
    for t in r["teachers"]:
        t.setdefault("weight", 1.0)
        t.setdefault("label", Path(t["path"]).stem)
        t["drive_db"] = float(t.get("drive_db", 0.0))
        if abs(t["drive_db"]) > S.MAX_DRIVE_DB:
            raise ValueError(f"drive_db must be within ±{S.MAX_DRIVE_DB:g} dB")
        if t.get("band_weights") is not None:
            bw, n = t["band_weights"], len(r["crossovers"] or S.DEFAULT_CROSSOVERS) + 1
            if (not isinstance(bw, list) or len(bw) != n
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 for v in bw)):
                raise ValueError(f"band_weights must be a list of {n} numbers, none below zero")
            if r["mode"] != "mix":
                raise ValueError("band_weights (tone bands) only apply to mix runs")
            # The bands decide the blend: the amp's overall weight (used to pick the alignment
            # reference and reported as its share) is its average band share.
            t["weight"] = float(np.mean(t["band_weights"]))
    return r


def _resolve(r: dict, p: str) -> Path:
    q = Path(p).expanduser()
    if not q.is_absolute() and (Path(r["_dir"]) / q).exists():
        q = Path(r["_dir"]) / q
    return T.resolve(str(q))


def _load_input(r: dict, key: str) -> tuple[np.ndarray, str] | None:
    if not r.get(key):
        return None
    p = _resolve(r, r[key])
    return load_di(p, RATE), T.sha256(p)


def esr(y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return ((y - t) ** 2).mean() / ((t ** 2).mean() + 1e-10)


def preemph(x: torch.Tensor, c: float) -> torch.Tensor:
    return x[..., 1:] - c * x[..., :-1]


@torch.no_grad()
def predict(model: Student | A2Student | A2Pack, x: np.ndarray, mix, device, chunk: int = 1 << 16) -> np.ndarray:
    """Run a long signal through the student in chunks, with exact history."""
    rf = model.receptive_field
    xp = np.concatenate([np.zeros(rf - 1, np.float32), x])
    out = []
    m = None if mix is None else torch.tensor([mix], dtype=torch.float32, device=device)
    for s in range(0, len(x), chunk):
        seg = torch.from_numpy(xp[s:s + chunk + rf - 1]).to(device)[None]
        out.append(model(seg, m)[0].cpu().numpy())
    return np.concatenate(out)


def prepare(r: dict, run_dir: Path) -> dict:
    """Render teachers and build training targets."""
    train_in = _load_input(r, "input")
    if train_in is None:
        raise ValueError("recipe needs an 'input' WAV (the capture signal)")
    x, tag = train_in
    val_in = _load_input(r, "validation_input")
    cache = Path(r.get("cache_dir") or (T.REPO / "runs" / "_render_cache"))
    jobs = []
    for t in r["teachers"]:
        p = _resolve(r, t["path"])
        info = T.describe(p)
        if info["sample_rate"] not in (None, RATE):
            raise ValueError(f"{p} is not a 48 kHz model")
        gain = T.input_gain_db(info["input_level_dbu"], r["calibrate_input_dbu"]) + t["drive_db"]
        jobs.append(dict(path=str(p), gain_db=gain, drive_db=t["drive_db"], label=t["label"],
                         weight=float(t["weight"]), band_weights=t.get("band_weights"), info=info))
    print(f"Rendering {len(jobs)} teacher(s) on {len(x) / RATE:.1f} s of input...", flush=True)
    done, lock = [], threading.Lock()

    def rendered(_):
        with lock:
            done.append(1)
            write_progress(run_dir, dict(phase="rendering", teachers=len(jobs), rendered=len(done)))

    # The validation DI renders alongside the capture signal, on the cores those renders leave
    # free (at least one), instead of waiting for them to finish.
    # The same file as both (same tag) is rendered once: two renders of one input would race on
    # its cache file.
    val_render = None
    if val_in is not None and val_in[1] != tag:
        T.ensure_runner()  # built once, before two threads could both try
        spare = max(1, T.render_workers() - len(jobs))
        val_render = _background(T.render_many, jobs, val_in[0], cache, val_in[1], spare)
    ys = T.render_many(jobs, x, cache, tag, on_done=rendered)
    if val_in is not None and val_render is None:
        val_render = (lambda raw: lambda: raw)(ys)

    # Hold out the end of the capture signal unless a separate validation file is given.
    n_val = int(len(x) * r["validation_fraction"]) if val_in is None else 0
    n_train = len(x) - n_val
    gains = []
    for j, y in zip(jobs, ys):
        level = rms_db(y[:n_train])
        g = 10 ** ((r["target_rms_db"] - level) / 20) if r["normalize_loudness"] else 1.0
        j["teacher_rms_db"] = level
        j["level_gain_db"] = 20 * math.log10(g)
        gains.append(np.float32(g))
    ys = [y * g for y, g in zip(ys, gains)]
    mix = r["mode"] == "mix"
    bands = None  # (band weights, crossover IRs, band gains) when the blend is per band

    # Line the amps up in time and polarity so mixing them does not thin the sound out.
    offsets = None
    if mix and r["align"] and len(jobs) > 1:
        ref = int(np.argmax([j["weight"] for j in jobs]))
        offsets = S.align([y[:n_train] for y in ys], ref)
        ys = [S.apply_offset(y, o["delay"], o["polarity"]) for y, o in zip(ys, offsets)]
        for j, o in zip(jobs, offsets):
            j["alignment"] = o
        print("Aligned: " + ", ".join(f"{j['label']} {o['delay']} samples{' inverted' if o['polarity'] < 0 else ''}"
                                      for j, o in zip(jobs, offsets)), flush=True)

    if val_in is not None:
        xv, vtag = val_in
        print("Waiting for the validation input renders...", flush=True)
        yv = [y * g for y, g in zip(val_render(), gains)]
        if offsets:
            yv = [S.apply_offset(y, o["delay"], o["polarity"]) for y, o in zip(yv, offsets)]
    else:
        xv, yv = x[n_train:], [y[n_train:] for y in ys]
    x, ys = x[:n_train], [y[:n_train] for y in ys]

    if mix:
        w = np.array([j["weight"] for j in jobs], np.float32)
        w = w / w.sum()
        if any(j["band_weights"] is not None for j in jobs):
            irs = S.band_irs(r["crossovers"] or S.DEFAULT_CROSSOVERS)
            # An amp without its own band weights uses its overall weight in every band, on the
            # same scale as the band weights it sits next to.
            bw = [j["band_weights"] if j["band_weights"] is not None else [j["weight"]] * len(irs) for j in jobs]
            t, band_gains = S.band_mix(ys, bw, irs)
            bands = (bw, irs, band_gains)
            tv, _ = S.band_mix(yv, bw, irs, band_gains)
            print("Band levels kept: " + ", ".join(f"{20 * math.log10(g):+.1f} dB" for g in band_gains), flush=True)
            totals = np.array(bw, np.float64).sum(axis=0)
            for j, b in zip(jobs, bw):
                j["band_mix"] = [float(v / s) for v, s in zip(b, totals)]
        else:
            t = sum(wi * y for wi, y in zip(w, ys))
            tv = sum(wi * y for wi, y in zip(w, yv))
        fix = np.float32(10 ** ((r["target_rms_db"] - rms_db(t)) / 20)) if r["normalize_loudness"] else 1.0
        targets, val_targets = [t * fix], [tv * fix]
        # Each amp alone, level-matched and aligned: the Listen menu's other A choices. One amp
        # alone is the target already.
        heard = [i for i, j in enumerate(jobs) if j["weight"] > 0 or any(b > 0 for b in j["band_weights"] or [])]
        val_sources = [yv[i] for i in heard] if len(heard) > 1 else []
        for j, wi in zip(jobs, w):
            j["mix_weight"] = float(wi)
        # The monitor shows each teacher on the same short excerpt as the target, scaled so
        # that target == sum(weight_i * teacher_i). Only the excerpt is kept, not whole renders.
        # A band blend is not a plain weighted sum, so its goal per teacher is the average of
        # that teacher's band shares, and the monitor's fit reports the rest as unexplained.
        goal = [float(np.mean(j["band_mix"])) if "band_mix" in j else float(wi) for j, wi in zip(jobs, w)]
        s = pick_excerpt(targets[0], SNAPSHOT_LEN)
        excerpt = dict(start=s, teachers=[dict(label=j["label"], weight=g, y=y[s:s + SNAPSHOT_LEN] * fix)
                                          for j, g, y in zip(jobs, goal, ys)])
    else:
        targets, val_targets, excerpt = ys, yv, None
        val_sources, heard = [], []  # a morph run's targets already are the amps
    for j in jobs:
        j.pop("info")
        if j["band_weights"] is None:
            j.pop("band_weights")

    def render_targets(xc: np.ndarray, ctag: str, workers: int | None = None) -> tuple[list, list]:
        """The run's target(s) on another input, made the same way as the training targets, and
        (mix runs) each amp alone at the same level."""
        yc = [y * g for y, g in zip(T.render_many(jobs, xc, cache, ctag, workers=workers), gains)]
        if offsets:
            yc = [S.apply_offset(y, o["delay"], o["polarity"]) for y, o in zip(yc, offsets)]
        if not mix:
            return yc, []
        tc = S.band_mix(yc, *bands)[0] if bands else sum(wi * y for wi, y in zip(w, yc))
        return [tc * fix], ([yc[i] for i in heard] if len(heard) > 1 else [])

    return dict(x=x, targets=targets, xv=xv, val_targets=val_targets, val_sources=val_sources, jobs=jobs,
                source_labels=[jobs[i]["label"] for i in heard] if val_sources else [],
                excerpt=excerpt, render_targets=render_targets)


def listen_clips(r: dict) -> list[dict]:
    """What the Listen section plays: the run's own DIs (the scoring DI first), then the
    built-in clips. Paths are deduplicated; a listening DI that can't be found is skipped."""
    clips, seen = [], set()

    def find(entry):
        try:
            return _resolve(r, entry["path"] if isinstance(entry, dict) else entry).resolve()
        except (KeyError, TypeError, OSError) as e:
            print(f"Skipping a listening DI that can't be found: {e!r}", flush=True)
            return None

    def add(path, name, own):
        if path is not None and str(path) not in seen:
            seen.add(str(path))
            clips.append(dict(path=path, name=name or path.stem, own=own))

    own = [(find(e), e.get("name") if isinstance(e, dict) else None) for e in r.get("listen") or []]
    if r.get("validation_input"):
        p = find(r["validation_input"])
        add(p, next((n for q, n in own if q is not None and q == p), None), True)
    for p, name in own:
        add(p, name, True)
    for f, name in LISTEN_CLIPS:
        if (LISTEN_DIR / f).is_file():
            add((LISTEN_DIR / f).resolve(), name, False)
    return clips


def _background(fn, *args):
    """Start fn(*args) on a daemon thread (a run that fails doesn't wait for it to exit). Returns a
    function that waits for the result, re-raising whatever fn raised."""
    box: dict = {}

    def run():
        try:
            box["value"] = fn(*args)
        except BaseException as e:
            box["error"] = e

    t = threading.Thread(target=run, name=getattr(fn, "__name__", "background"), daemon=True)
    t.start()

    def result():
        t.join()
        if "error" in box:
            raise box["error"]
        return box["value"]
    return result


def listening_targets(r: dict, data: dict, n_tones: int, workers=lambda: None) -> list[dict]:
    """Each listening clip's input and target(s), up to MAX_LISTEN_FILES files. None of it depends
    on the student, so train() renders it in the background while the model trains, one teacher at
    a time to leave the CPU to training (workers() is asked before each clip; once training is
    over it gives the whole machine). The scoring DI reuses its validation render: teachers
    are causal, so the first seconds of the full render are the clip's render."""
    n = LISTEN_SECONDS * RATE
    per_clip = 1 + 2 * n_tones  # the amps alone come on top, only while the budget allows
    scoring = None
    if r.get("validation_input"):
        try:
            scoring = _resolve(r, r["validation_input"]).resolve()
        except (KeyError, TypeError, OSError):
            pass
    out = []
    for c in listen_clips(r):
        if (len(out) + 1) * per_clip > MAX_LISTEN_FILES:
            print(f"Skipping the listening clip {c['name']}: this run already has {len(out)} clips.", flush=True)
            continue
        try:
            reuse = scoring is not None and c["path"] == scoring
            xc = data["xv"][:n].copy() if reuse else load_di(c["path"], RATE)[:n]
            if len(xc) < RATE // 2:
                raise ValueError("it is shorter than half a second")
            if reuse:
                targets = [t[:n].copy() for t in data["val_targets"]]
                sources = [y[:n].copy() for y in data["val_sources"]]
            else:
                print(f"Rendering the listening clip {c['name']}...", flush=True)
                targets, sources = data["render_targets"](xc, f"{T.sha256(c['path'])}|listen{LISTEN_SECONDS}", workers())
        except Exception as e:  # one bad clip must not cost the run its other previews
            print(f"Skipping the listening clip {c['name']}: {e}", flush=True)
            continue
        out.append(dict(c, x=xc, targets=targets, sources=sources))
    # Every clip keeps its dry, A and B files; the amps alone fill what is left of the budget,
    # first clip first, so many amps never cost a clip.
    room = MAX_LISTEN_FILES - per_clip * len(out)
    for c in out:
        if len(c["sources"]) > room:
            c["sources"] = []
        room -= len(c["sources"])
    return out


def write_listening(run_dir: Path, clips: list[dict], model, device, labels: list[str], mixes,
                    source_labels: list[str] = ()) -> list[dict]:
    """Preview WAVs for every listening clip: the dry clip, then per tone the target (A) and the
    student (B) at the same level, and (mix runs) each amp alone, so any of them can be A.
    Returns the manifest the dashboard's Listen menu reads."""
    out = []
    for c in clips:
        k = f"c{len(out) + 1}"
        xc = c["x"]
        sources = c.get("sources") or []
        entry = dict(name=c["name"], own=c["own"], input=f"preview-{k}-input.wav", tones=[])
        write_wav16(run_dir / entry["input"], xc)
        for i, (label, t) in enumerate(zip(labels, c["targets"])):
            y = predict(model, xc, mixes[i], device)
            # What is compared gets one gain, and only if something would clip, so the comparison
            # stays fair: A and B, and on a mix run (one tone) the amps alone too.
            peak = float(max(float(np.abs(v).max()) for v in [t, y, *sources]))
            g = 0.98 / peak if peak > 0.98 else 1.0
            files = dict(label=label, teacher=f"preview-{k}-t{i + 1}-teacher.wav", student=f"preview-{k}-t{i + 1}-student.wav")
            write_wav16(run_dir / files["teacher"], t * g)
            write_wav16(run_dir / files["student"], y * g)
            entry["tones"].append(files)
        if sources:
            entry["sources"] = []
            for i, (label, y) in enumerate(zip(source_labels, sources)):
                f = f"preview-{k}-s{i + 1}.wav"
                write_wav16(run_dir / f, y * g)
                entry["sources"].append(dict(label=label, file=f))
        out.append(entry)
    return out


def train(recipe_path: str | Path, out_root: str | Path | None = None, steps: int | None = None,
          student: str | None = None) -> Path:
    r = load_recipe(recipe_path, student)
    if steps:
        r["steps"] = steps
    name = r.get("name") or Path(recipe_path).stem
    run_dir = Path(out_root or (T.REPO / "runs")) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "recipe.json").write_text(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, indent=2))
    write_progress(run_dir, dict(phase="rendering", teachers=len(r["teachers"]), rendered=0))
    torch.manual_seed(r["seed"])
    rng = np.random.default_rng(r["seed"])
    device = pick_device(r["device"])
    data = prepare(r, run_dir)
    morph = r["mode"] == "morph"
    n_tones = len(data["targets"]) if morph else 0
    # The listening clips' targets render while the model trains, so the run ends sooner.
    trained = threading.Event()
    listening = _background(listening_targets, r, data, len(data["targets"]),
                            lambda: None if trained.is_set() else 1)
    model = make_student(r["student"], n_tones=n_tones, embed_dim=r["embed_dim"]).to(device)
    rf = model.receptive_field
    print(f"Student '{r['student']}' ({sum(p.numel() for p in model.parameters())} params) on {device}; "
          f"{len(data['x']) / RATE:.1f} s training audio, {len(data['targets'])} target(s)", flush=True)

    xp = torch.from_numpy(np.concatenate([np.zeros(rf - 1, np.float32), data["x"]])).to(device)
    tg = torch.from_numpy(np.stack(data["targets"])).to(device)
    seg, batch = r["segment"], r["batch"]
    if len(data["x"]) < seg:
        raise ValueError("training input is shorter than one segment")
    idx = torch.arange(seg + rf - 1, device=device)
    eye = torch.eye(max(n_tones, 1), device=device)
    opt = torch.optim.Adam(model.parameters(), lr=r["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (r["lr_final"] / r["lr"]) ** (s / max(1, r["steps"])))

    def evaluate(m=model):
        model.eval()
        scores = []
        for i, t in enumerate(data["val_targets"]):
            mix = eye[i].tolist() if morph else None
            y = predict(m, data["xv"], mix, device)
            scores.append(float(np.mean((y - t) ** 2) / (np.mean(t ** 2) + 1e-10)))
        model.train()
        return scores

    # A pack (the "a2" student) trains every size on the same batches, summing their losses,
    # and keeps each size's own best weights (A2_SPEC.md §6). Its log and best are the largest
    # size's; every size's scores are logged as well.
    pack = isinstance(model, A2Pack)
    best_sizes = [(float("inf"), None)] * len(model.subs) if pack else None

    def loss_of(y, t):
        return esr(y, t) + esr(preemph(y, r["preemph"]), preemph(t, r["preemph"]))

    log, best, t0 = [], (float("inf"), None), time.time()
    stop_file = run_dir / "STOP"
    stop_file.unlink(missing_ok=True)
    status = dict(phase="training", steps=r["steps"], device=str(device), log=log)
    snap = Snapshots(run_dir, data["x"], data["targets"][0], rf, device,
                     label=data["jobs"][0]["label"] if morph else "blend",
                     mix=eye[0:1] if morph else None, excerpt=data["excerpt"], layout=model.neuron_layout)
    write_progress(run_dir, dict(status, step=0, elapsed=0.0))
    for step in range(1, r["steps"] + 1):
        if snapshot_due(step):
            snap.take(model, step - 1)
        starts = torch.from_numpy(rng.integers(0, len(data["x"]) - seg + 1, batch)).to(device)
        xb = xp[starts[:, None] + idx]
        which = torch.from_numpy(rng.integers(0, tg.shape[0], batch)).to(device)
        tb = tg[which[:, None], starts[:, None] + idx[:seg]]
        if pack:
            loss = sum(loss_of(yb, tb) for yb in model.outputs(xb, eye[which] if morph else None))
        else:
            yb = model(xb, eye[which] if morph else None)
            loss = esr(yb, tb) + esr(preemph(yb, r["preemph"]), preemph(tb, r["preemph"]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        snap.live_frame(model, step)
        stopping = step % 25 == 0 and stop_file.exists()
        if step % 25 == 0:
            elapsed = time.time() - t0
            status.update(step=step, loss=float(loss.detach()), elapsed=elapsed,
                          eta=elapsed / step * (r["steps"] - step))
            write_progress(run_dir, status)
        evaluating = step % r["eval_every"] == 0 or step == r["steps"] or stopping
        if step % 100 == 0 and not evaluating:
            print(f"step {step:6d}  loss {float(loss.detach()):.4f}  "
                  f"({status['elapsed'] / 60:.1f} min, ~{status['eta'] / 60:.0f} min left)", flush=True)
        if evaluating:
            if pack:
                by_size = [evaluate(m) for m in model.subs]
                best_sizes = [keep_best(b, float(np.mean(sc)), m) for b, sc, m in zip(best_sizes, by_size, model.subs)]
                scores = by_size[-1]
            else:
                scores = evaluate()
            mean = float(np.mean(scores))
            log.append(dict(step=step, loss=float(loss.detach()), val_esr=scores, seconds=time.time() - t0))
            if pack:
                log[-1]["val_esr_by_size"] = dict(zip(model.sizes, by_size))
            flag = ""
            if pack:
                if best_sizes[-1][0] < best[0]:
                    flag = "  *best"
                best = (best_sizes[-1][0], pack_state(best_sizes))
            elif mean < best[0]:
                best = (mean, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                flag = "  *best"
            eta = (time.time() - t0) / step * (r["steps"] - step)
            print(f"step {step:6d}  loss {float(loss.detach()):.4f}  val ESR {mean:.4f}  "
                  f"({(time.time() - t0) / 60:.1f} min, ~{eta / 60:.0f} min left){flag}", flush=True)
            status.update(best=best[0])
            write_progress(run_dir, status)
        if stopping:
            print(f"Stopped early at step {step}; keeping the best model so far.", flush=True)
            break

    if step % SNAPSHOT_EVERY:
        snap.take(model, step)
    stop_file.unlink(missing_ok=True)
    status.update(phase="exporting")
    write_progress(run_dir, status)
    model.load_state_dict(best[1])
    torch.save(dict(state=best[1], preset=r["student"], n_tones=n_tones, embed_dim=r["embed_dim"],
                    labels=[j["label"] for j in data["jobs"]]), run_dir / "student.pt")
    labels = [j["label"] for j in data["jobs"]] if morph else ["blend"]
    # Listening files on the DI clips (never the capture sweep), all at the same scale.
    trained.set()
    try:
        clips = listening()
    except Exception as e:  # previews are a bonus: never fail a trained run over them
        print(f"Skipping the listening clips: {e!r}", flush=True)
        clips = []
    listen = write_listening(run_dir, clips, model, device, labels,
                             [eye[i].tolist() if morph else None for i in range(len(labels))],
                             data["source_labels"])
    report = dict(name=name, mode=r["mode"], student=r["student"], device=str(device),
                  best_mean_val_esr=best[0], teachers=data["jobs"], log=log, listen=listen,
                  recipe={k: v for k, v in r.items() if not k.startswith("_")})
    if pack:
        report["best_mean_val_esr_by_size"] = dict(zip(model.sizes, (b for b, _ in best_sizes)))
    (run_dir / "report.json").write_text(json.dumps(report, indent=1))

    # Exports: the blend itself (mix), or each tone plus any requested blends (morph).
    if morph:
        for i, label in enumerate(labels):
            export(run_dir, [1.0 if k == i else 0.0 for k in range(n_tones)], f"{_safe(label)}.nam", model)
        for ex in r["exports"]:
            export(run_dir, ex["weights"], f"{_safe(ex['name'])}.nam", model)
    else:
        export(run_dir, None, f"{_safe(name)}.nam", model)
    status.update(phase="done")
    write_progress(run_dir, status)
    print(f"Done. Best validation ESR {best[0]:.4f}. Results in {run_dir}", flush=True)
    return run_dir


SNAPSHOT_EVERY = 50
# Extra snapshots in the first steps, where the network changes fastest, so the monitor can
# show its neurons forming instead of jumping straight to a half-trained network.
SNAPSHOT_EARLY = (0, 4, 8, 12, 16, 20, 25, 30, 35, 40, 45)


def snapshot_due(step: int) -> bool:
    """Whether to snapshot before training step `step` (1-based), i.e. at step - 1."""
    return (step - 1) in SNAPSHOT_EARLY or step % SNAPSHOT_EVERY == 0
SNAPSHOT_LEN = 2048  # about 43 ms at 48 kHz: a few cycles of a low guitar note
# Live frames: between history snapshots, a light output-only reading for the monitor's front
# line, up to 4 a second. Each frame's own cost sets the gap to the next, so they never take more
# than about LIVE_SHARE of training time (a slow GPU or CPU gets fewer). Decimated to 512 points;
# the last few are kept in live.json (rewritten atomically), so the file never grows.
LIVE_SECONDS = 0.25
LIVE_SHARE = 0.05
LIVE_DECIMATE = 4
LIVE_KEEP = 24


class Snapshots:
    """Every few steps, record the student's output on one fixed excerpt.

    The dashboard's monitor window draws these as a 3D waterfall converging on the
    target. Files: snapshot-target.json (input and target, written once) and
    snapshots.jsonl (one line per snapshot). This is display-only; it does not affect
    training.
    """

    def __init__(self, run_dir, x, target, rf, device, label, mix, excerpt=None, layout=None):
        n = SNAPSHOT_LEN
        s = excerpt["start"] if excerpt else pick_excerpt(target, n)
        hist = x[max(0, s - rf + 1):s + n]
        hist = np.concatenate([np.zeros(rf - 1 + n - len(hist), np.float32), hist])
        self.xin = torch.from_numpy(hist).to(device)[None]
        self.mix = mix
        self.path = run_dir / "snapshots.jsonl"
        self.path.unlink(missing_ok=True)
        self.live_path = run_dir / "live.json"
        self.live_path.unlink(missing_ok=True)
        self.live, self.next_live, self.live_t0 = [], 0.0, time.monotonic()
        r4 = lambda a: [round(float(v), 4) for v in a]
        info = dict(label=label, start=s, rate=RATE, input=r4(x[s:s + n]), target=r4(target[s:s + n]))
        # Mix runs also record each teacher on the excerpt, so the monitor can show how much
        # of each one the student has picked up (see shares.blend_shares).
        self.bases = None
        if excerpt:
            self.bases = np.stack([t["y"] for t in excerpt["teachers"]])
            info["teachers"] = [dict(label=t["label"], weight=round(t["weight"], 4), y=r4(t["y"]), distinct=round(d, 4))
                                for t, d in zip(excerpt["teachers"], distinctness(self.bases))]
            if layout:
                info["neurons"] = dict(array=[a for a, _ in layout], layer=[li for _, li in layout])
        (run_dir / "snapshot-target.json").write_text(json.dumps(info))
        self.target = target[s:s + n]
        self.target_t = torch.from_numpy(np.ascontiguousarray(self.target, dtype=np.float32)).to(self.xin.device)

    @torch.no_grad()
    def live_frame(self, model, step):
        """A light reading for the monitor's live front line (see LIVE_SECONDS and LIVE_SHARE)."""
        if time.monotonic() < self.next_live:
            return
        _sync(self.xin.device)  # let queued training work finish, so the timing below is this frame's own
        t0 = time.monotonic()
        y = model(self.xin, self.mix)[0]
        err = float(torch.mean((y - self.target_t) ** 2) / (torch.mean(self.target_t ** 2) + 1e-10))
        y = y[::LIVE_DECIMATE].cpu().numpy()
        cost = time.monotonic() - t0
        self.next_live = t0 + max(LIVE_SECONDS, cost / LIVE_SHARE)
        if not (np.isfinite(y).all() and math.isfinite(err)):
            return
        self.live.append(dict(step=step, t=round(t0 - self.live_t0, 3), esr=round(err, 6),
                              y=[round(float(v), 4) for v in y]))
        del self.live[:-LIVE_KEEP]
        tmp = self.live_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.live))
        tmp.replace(self.live_path)

    @torch.no_grad()
    def take(self, model, step):
        contrib = None
        if self.bases is not None:
            # Mix runs: split the output into each neuron's exact contribution (for the
            # monitor's atom view). They sum to the output, so this one pass is also the
            # snapshot; no separate forward pass is needed.
            c, const, _ = model.neuron_contributions(self.xin, self.mix)
            y = (c.sum(0) + const).cpu().numpy()
            contrib = c.cpu().numpy()
        else:
            y = model(self.xin, self.mix)[0].cpu().numpy()
        err = float(np.mean((y - self.target) ** 2) / (np.mean(self.target ** 2) + 1e-10))
        snap = dict(step=step, esr=round(err, 6), y=[round(float(v), 4) for v in y])
        if contrib is not None:
            shares, rest = blend_shares(self.bases, y, self.target)
            snap.update(shares=[round(v, 4) for v in shares], unexplained=round(rest, 4))
            snap["neurons"] = neuron_stats(contrib, self.bases, self.target, y)
        line = json.dumps(snap)
        with open(self.path, "a") as f:
            f.write(line + "\n")


def _sync(device) -> None:
    """Wait for work queued on a GPU (CUDA or Apple MPS); a no-op on the CPU."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def write_progress(run_dir: Path, status: dict) -> None:
    """Small JSON heartbeat the dashboard reads; replaced atomically."""
    tmp = run_dir / "progress.json.tmp"
    tmp.write_text(json.dumps(status))
    tmp.replace(run_dir / "progress.json")


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_. " else "_" for c in s).strip()


def keep_best(best: tuple, score: float, module: torch.nn.Module) -> tuple:
    """(score, weights) of whichever is better: `best` so far, or `module` as it is now."""
    if score < best[0]:
        return score, {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
    return best


def pack_state(best_sizes: list[tuple]) -> dict:
    """An A2Pack state dict made of each size's own best weights."""
    for i, (score, st) in enumerate(best_sizes):
        if st is None:
            raise RuntimeError(f"size {i} of the pack produced no finite validation score (training diverged)")
    return {f"subs.{i}.{k}": v for i, (_, st) in enumerate(best_sizes) for k, v in st.items()}


def make_student(preset: str, n_tones: int = 0, embed_dim: int = 8) -> Student | A2Student | A2Pack:
    """The student for a recipe's `student` name: the A2 release pack, an A2 size, or an A1 size."""
    if preset == A2_RELEASE:
        return A2Pack(n_tones=n_tones, embed_dim=embed_dim)
    if preset in A2_PRESETS:
        return A2Student(preset, n_tones=n_tones, embed_dim=embed_dim)
    return Student(preset, n_tones=n_tones, embed_dim=embed_dim)


def load_student(run_dir: Path) -> tuple[Student | A2Student | A2Pack, dict]:
    ck = torch.load(Path(run_dir) / "student.pt", map_location="cpu")
    m = make_student(ck["preset"], n_tones=ck["n_tones"], embed_dim=ck["embed_dim"])
    m.load_state_dict(ck["state"])
    return m.eval(), ck


def export(run_dir: Path, weights, filename: str, model: Student | A2Student | A2Pack | None = None) -> Path:
    """Write a .nam for a blend point and check it against the Rust runtime."""
    run_dir = Path(run_dir)
    if model is None:
        model, _ = load_student(run_dir)
    model = model.cpu().eval()
    if weights is not None:
        w = np.array(weights, np.float64)
        if len(w) != model.tones.shape[0] or w.sum() <= 0:
            raise ValueError(f"need {model.tones.shape[0]} non-negative weights")
        weights = (w / w.sum()).tolist()
    report = json.loads((run_dir / "report.json").read_text()) if (run_dir / "report.json").exists() else {}
    meta = dict(name=Path(filename).stem, modeled_by="Abyssal distill",
                gear_type="amp", tone_type="hi_gain",
                training=dict(distilled_from=[t["label"] for t in report.get("teachers", [])],
                              mode=report.get("mode"), blend_weights=weights))
    nam = model.export(weights, meta)
    # Loudness metadata in NAM's convention is not computed here; leave it unset.
    out = run_dir / filename
    save_nam(nam, out)
    _verify(model, out, weights)
    print(f"  exported {out.name}", flush=True)
    return out


def _verify(model: Student | A2Student | A2Pack, path: Path, weights) -> None:
    """Every width of the file must play its own trained model (torch vs the Rust runtime). A
    container also has to pass `nam-qualification check`: every width, every dial position,
    container vs standalone submodel, reset and block sizes."""
    rng = np.random.default_rng(1)
    x = (0.3 * rng.standard_normal(RATE // 2)).astype(np.float32)
    widths = list(model.subs) if isinstance(model, A2Pack) else [model]
    tmp = path.with_suffix(".verify.f32")
    x.astype("<f4").tofile(tmp)
    try:
        import subprocess
        for w, m in enumerate(widths):
            y_torch = predict(m, x, weights, torch.device("cpu"))
            subprocess.run([str(T.ensure_runner()), "render", str(path), str(w), str(tmp), str(tmp) + ".out",
                            "512", str(T.WARMUP)], check=True, capture_output=True)
            y_rust = np.fromfile(str(tmp) + ".out", "<f4")
            err = float(np.max(np.abs(y_rust - y_torch)))
            if not np.isfinite(err) or err > 1e-4:
                which = f" (width {w}, {m.preset})" if len(widths) > 1 else ""
                raise RuntimeError(f"{path.name}: exported file disagrees with the trained model{which} (max error {err})")
    finally:
        tmp.unlink(missing_ok=True)
        Path(str(tmp) + ".out").unlink(missing_ok=True)
    if len(widths) > 1:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="distill-check-") as d:
            bad = T.check_failures(T.check(path, d))
        if bad:
            raise RuntimeError(f"{path.name}: nam-qualification check failed: {bad[:5]}")
