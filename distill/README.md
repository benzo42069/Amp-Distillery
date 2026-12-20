# The Amp Distillery

Blend several NAM models into one. `distill` is the engine and command-line name.

Pick some of your `.nam` models, give each a weight, and train **one new
student model** that produces the blended tone. The output is an ordinary `.nam` file
that loads in the normal NAM plugin. Choose an **A2 (plugins)** file, NAM's official A2
release layout, or a single **A1** model for any player, pedals included (see *Model sizes*).

It reuses one piece from the rest of the repo: the Rust NAM renderer in
`qualification/runner`, which runs the teacher models.

## Two blend modes

| Mode | What the student learns | What you get |
|---|---|---|
| `mix` | The teachers run side by side on the same input, each level-matched, then mixed by your weights, like amps in parallel. | One `.nam` of that blend. |
| `morph` | Every teacher separately, each tagged with a small learned "tone vector". | One `.nam` per teacher, plus a `.nam` for **any** weighted mix of the tone vectors, exportable later without retraining. |

`mix` is predictable: the result aims to sound like the parallel blend. `morph` is the
experimental one: a 50/50 morph is the network's own in-between tone, not a parallel
mix, and can sound like neither parent. That is where the unusual tones are.

## Dashboard (the easy way)

1. Install Rust once. It builds the renderer that runs the teacher models:
   `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`
2. Double-click **`Distill Dashboard.command`** in the repo folder. The first launch sets
   up Python (a few minutes); later launches open in seconds. If macOS blocks it,
   right-click → Open.

The dashboard opens at `http://127.0.0.1:8770`, and only this Mac can reach it.

- **Library:** the `.nam` files in `~/NAM`, one group per subfolder. Set `DISTILL_TEACHERS`
  to use another folder. Search them, then click to add them to a blend (up to 8 per blend).
- **New blend:** set the percentages, choose a size (*Model sizes* below) and length, and press **Train**.
  The dashboard trains Mix blends; Morph is available from the command line. The TONE3000 sweep (`signals/T3K-sweep-v3.wav`, not included in the repo: see
  [`signals/README.md`](signals/README.md)) is the default training signal. Under *Advanced* you can point it at your guitar DI for testing.
- **Tone bands** (two or more models): tick *Set each amp's share of the lows, mids and highs* to
  give each amp its own Low (under 300 Hz), Mid and High (over 2 kHz) sliders, e.g. one amp's
  lows with another's mids. The bands then decide the blend (`band_weights` below).
- **Runs:** live progress and time left, an error chart, A/B players (target vs. your
  new model on held-out audio), `.nam` downloads and *Show in Finder*. **Stop and keep
  best** ends a run early and still exports the best model so far. For finished morph
  runs, **Make a new blend point** exports any slider mix as a new `.nam`.

**3D monitor:** *Open monitor* on any run, or leave "Open the 3D monitor" ticked
when you press Train. A pop-out window shows a three.js waterfall with the live numbers
floating across the top:
- The bright ribbon is the target waveform on one short excerpt of the sweep (about 43 ms).
- Each coloured line is the new model's output on that excerpt, saved every 50 steps.
  Newer lines sit in front, and the colour moves from red to green as the error falls.
- Red marks show the difference that remains, on the waveform and as bars on the floor.
- For Mix runs, the teachers sit on an arc above the waterfall, each drawn as its own
  waveform on the same excerpt. A stream of light runs from each teacher into the target,
  brighter as the model picks that amp up. The panel on the right shows how much of each
  teacher the model's output currently contains, against the blend's goal, and a radar
  whose shape grows toward the goal shape. "Not from any teacher" is what no mix of the
  teachers explains. (These shares are a best-fit reading of the output; similar-sounding
  amps can trade a little share early in training. Amps marked ≈ sound like a mix of the
  others on this excerpt, so their shares can't be told apart and are approximate.)
- **Neurons view** (Mix runs; the default, switch with *Neurons / Waveform*): the student's
  neurons (one per channel of each layer: 240 for Standard, 162 Lite, 108 Feather, 54 Nano) form two
  slowly spinning shells, one per block of layers (A2 has one block, so one shell: 184 neurons,
  the A2-Full size; an A2 (plugins) run shows its Full size, as do the waveforms and previews), with the teachers orbiting outside. All of
  them are on screen from the first step, because the network's size is fixed; what changes is
  what they have learned. Snapshots come every 50 steps, and more often in the first 50, where
  the network changes fastest. Each snapshot splits the output into each neuron's exact
  contribution and checks it:
  - **growing**: a neuron starts as a faint seed and grows as it learns its part of the tone,
    measured as how much of the target it supplies (full size at about an even share). As it
    forms, a thread reaches out to it from the teacher its contribution most resembles, and it
    takes on that teacher's colour. Once training settles, only the strongest helpers keep a
    faint thread;
  - **hurting** (a formed neuron the output would match better without, right now): turns red,
    lets go and falls out of the sphere, and floats back if it starts helping again;
  - **not formed yet**: small and grey.
  The counts under the share panel give the total, how many have formed and how many are
  hurting. Nothing is pruned; this only shows what each neuron is doing. Neurons work as a team,
  so one that hurts on its own can still be part of a fix that is forming.
- **Log** opens the training log in a drawer; Escape closes it, and Escape again (or
  **Dashboard**) goes back to the dashboard.

Drag to orbit, scroll to zoom. The monitor redraws only as often as needed, so it
competes as little as possible with training for the GPU. three.js 0.170 is bundled
in `static/vendor/`, so it works offline.

**Mix controls:** Select two or more models to unlock **Equal mix** and **Tone bands**.
Equal mix resets the active sliders to equal shares, including each frequency band
when Tone bands is on. Expand **Advanced audio settings** for your own DI recording,
training signal and input calibration.

One run trains at a time. Closing the dashboard does not stop a run already training.
Training uses the M4's GPU (PyTorch "mps") automatically.

## Command line

Everything the dashboard does is also available from the terminal:

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r distill/requirements.txt
python -m distill dashboard        # same as the double-click launcher
```

1. **Find models** and start a recipe:

   ```sh
   python -m distill list --find "5150"
   python -m distill list --find "Uberschall" --recipe-out my-blend.json
   ```

2. **Edit the recipe** (see `examples/two-amp-blend.json`): set `input` to the capture
   signal WAV, choose `mode`, and set the weights and short labels. Keep the
   teachers you want and delete the rest.

3. **Train:**

   ```sh
   python -m distill train my-blend.json
   ```

   `--student a2` (or any size below) overrides the recipe's `student`.

   Results go to `runs/<name>/`: the `.nam` file(s), `report.json` (settings, levels,
   validation scores) and `preview-*.wav` files. The preview files are the teacher target
   and the student on held-out audio at the same level, so you can A/B them.

4. **Morph runs only:** export more blend points at any time:

   ```sh
   python -m distill export runs/my-blend --blend 6505=0.3 5150=0.7 --name 5150-70
   ```

## Inputs

- **`input`: the training signal.** Defaults to the TONE3000 sweep v3
  (`signals/T3K-sweep-v3.wav`, 190 s, 48 kHz), which you add yourself (`signals/README.md`). The teachers were trained on that signal,
  so they are most accurate on it. 48 kHz is required; other rates are rejected rather
  than silently resampled.
- **`validation_input` (optional): your guitar DI.** When it is set, the scores and
  preview files use real playing that the student never trained on. When it is
  not set, the last 10% of `input` is held out instead.

## Recipe settings

| Key | Default | Meaning |
|---|---|---|
| `mode` | `mix` | `mix` or `morph` (above). |
| `student` | `a2` | A1: `standard` (13.8k weights), `lite`, `feather` or `nano`, the NAM trainer's size presets. A2: `a2` (A2-Lite and A2-Full in one file, the official release layout), or one A2 size, `a2-lite` (1,871 weights) or `a2-full` (12,146). See *Model sizes*. |
| `steps` | 12000 | Training steps. ESR in the log should keep falling; raise it if it still is. |
| `batch`, `segment`, `lr`, `lr_final` | 16, 8192, 0.004, 5e-5 | Optimizer settings. |
| `normalize_loudness` | true | Level-match teachers before mixing, so weights mean tone proportions, not loudness. |
| `target_rms_db` | -18 | Level the student is trained to. |
| `calibrate_input_dbu` | null | Your interface's dBu at full scale. When set, each teacher's input is scaled like the NAM plugin's input calibration. Captures in this repo declare different levels (some −6 dBu, some +19 dBu), which changes how hard each amp is driven. |
| `exports` | [] | Morph runs: extra blends to write at the end, e.g. `{"name": "half", "weights": [0.5, 0.5]}`. |
| `align` | true | Mix runs: line the amps up in time and polarity before mixing (delays only, up to 5 ms), so they do not partly cancel. The log prints each amp's delay. |
| `crossovers` | `[300, 2000]` | Mix runs with tone bands: crossover frequencies in Hz, giving Low / Mid / High. |

Per teacher, besides `path`, `label` and `weight`:

| Key | Default | Meaning |
|---|---|---|
| `drive_db` | 0 | Push this amp harder (positive) or back it off (negative) before mixing, like its input knob. Up to ±24 dB. |
| `band_weights` | none | Mix runs: this amp's share of each tone band, e.g. `[100, 0, 50]` for Low / Mid / High (the dashboard's *Tone bands* sliders). Each band is shared out across the amps, and each band keeps the level of the amps in it. An amp without `band_weights` uses its `weight` in every band, on the same scale. An amp with `band_weights` gets their average as its `weight`. Not allowed in Morph runs. A band's level boost is capped at +3 dB above what the same amps would need if they were uncorrelated in that band, so amps that partly cancel there don't tilt the tone. |

## Model sizes

| Size | What you get | Plays in |
|---|---|---|
| **A2 (plugins)**, `a2` (the default) | One `.nam` holding A2-Lite and A2-Full, laid out exactly like NAM's official A2 releases (a `SlimmableContainer`, format 0.7.0). The A2 that works with the Slim knob. | The NAM plugin. Its **Slim** knob picks the size: below halfway (including its default, 0) A2-Lite, from halfway A2-Full. |
| A1 `standard` (recommended A1), `lite`, `feather` | One model. | Any NAM player, including older plugins. |
| A1 `nano` | The smallest single model. | Pedals and other hardware players, and any plugin. |
| `a2-full`, `a2-lite` ("A2-Full only", "A2-Lite only") | One A2 size on its own, a plain WaveNet file. Faster to train than `a2` (one size, not two). | The NAM plugin; the **Slim** knob does nothing (only `a2` has both sizes). |

An `a2` run trains both sizes together on the same audio (one combined network, the same as two
separate runs but faster): about 1.3x the time of a Standard run on the GPU measured (1.6x on a CPU). Each size keeps its
own best checkpoint; the log's `val ESR` and the chart are A2-Full's, and `report.json` has both
sizes under `val_esr_by_size` and `best_mean_val_esr_by_size`. Every A2 (plugins) export is also
checked with `nam-qualification check` (every width and every Slim position) before it is written.

## How good is it?

`val ESR` is the error relative to the target (0 is perfect). Rough guide from NAM
practice: below 0.01 is excellent, 0.01–0.05 is usually hard to tell apart, and above
0.1 is clearly different. Morph runs share one network between all their teachers, so
expect higher error than a single model. The default, `a2`, is a sensible start for 2–4 teachers;
for a single A1 file, `standard`.

Every exported `.nam` is automatically re-run through the Rust NAM runtime and
compared with the trained network. Export fails if they disagree.
