# A2 student spec

What Distill must produce for its students to be genuine NAM **A2** models. Every value
below is copied from a source, cited by URL (pinned commit) or by `file:line` in this
repo. Nothing here is inferred unless it is marked **Decision** (a Distill product choice,
not a claim about NAM) or listed under **Open questions**.

## Sources (pinned)

| Short name | Repository | Commit |
| --- | --- | --- |
| **trainer** | [sdatkinson/neural-amp-modeler](https://github.com/sdatkinson/neural-amp-modeler) | `e680deaf4ed1d28ea260e7267680b9f10fed24b8` (`v0.13.0-14`, 2026-10-28) |
| **core** | [sdatkinson/NeuralAmpModelerCore](https://github.com/sdatkinson/NeuralAmpModelerCore) | `0b3d3c97b0859a3a8c92a8628c4dd89a25eb5842` (tag `v0.6.0`) |
| **plugin** | [sdatkinson/NeuralAmpModelerPlugin](https://github.com/sdatkinson/NeuralAmpModelerPlugin) | `fee982a86096ea17e7a6b004577207ab7c460e0c` (2026-11-03); its `NeuralAmpModelerCore` submodule is pinned to the **core** commit above |
| **pinned-core** | this repo, `qualification/pinned-core` (nam-rs 0.3.0) | the weight-order authority for Distill |

Links below use these short names; `T:` = trainer, `C:` = core, `P:` = plugin.

- `T:` = `https://github.com/sdatkinson/neural-amp-modeler/blob/e680deaf4ed1d28ea260e7267680b9f10fed24b8/`
- `C:` = `https://github.com/sdatkinson/NeuralAmpModelerCore/blob/0b3d3c97b0859a3a8c92a8628c4dd89a25eb5842/`
- `P:` = `https://github.com/sdatkinson/NeuralAmpModelerPlugin/blob/fee982a86096ea17e7a6b004577207ab7c460e0c/`

## 1. What "A2" is

- The trainer's simplified trainers (GUI and Colab) train **only** A2, from one fixed
  config file: `T:nam/train/_resources/config_model_packed.json`, loaded by
  `_get_packed_model_config()` at `T:nam/train/core.py#L882-L887` and used at
  `T:nam/train/core.py#L914` (training) and `#L1684` (data checks). Introduced by trainer
  commit `b8c4f4a` "Update simplified trainers to use A2 (#661)".
  Docs: `T:docs/source/tutorials/colab.rst#L72` ("The Colab trainer uses NAM's A2
  configuration"), `T:docs/source/tutorials/packed-training.rst#L9-L11`.
- That config is a `PackedWaveNet` with two submodels, `channels_3` and `channels_8`
  (`config_model_packed.json`, `submodels[0].name` / `submodels[1].name`).
- The core names them: **A2-Lite = 3 channels, A2-Full = 8 channels**, same shape
  otherwise — `C:NAM/wavenet/a2_fast.h#L3-L5` and `#L47`
  ("Out-param set to 3 (A2-Lite) or 8 (A2-Full)").

## 2. Exact A2-Full and A2-Lite configs

Both: one layer array, 23 layers. Only `channels` / `bottleneck` differ.

| Field | A2-Lite | A2-Full | Source |
| --- | --- | --- | --- |
| layer arrays | 1 | 1 | `C:NAM/wavenet/a2_fast.cpp#L834-L837` (exactly one) |
| `input_size`, `condition_size` | 1, 1 | 1, 1 | `config_model_packed.json`; `C:a2_fast.cpp#L867-L870` |
| `channels` | **3** | **8** | `config_model_packed.json`; `C:a2_fast.cpp#L872-L877` |
| `bottleneck` | 3 (= channels) | 8 (= channels) | `C:a2_fast.cpp#L874-L875` (`ch != bn` rejected) |
| `kernel_sizes` (23) | `[6×14, 15, 15, 6×7]` | same | `C:a2_fast.h#L38-L39`; `C:a2_fast.cpp#L879-L887`; `config_model_packed.json` |
| `dilations` (23) | `[1,3,7,17,41,101,239, 1,3,7,17,41,101,239, 1,13, 1,3,7,17,41,101,239]` | same | `C:a2_fast.h#L42-L43`; `C:a2_fast.cpp#L889-L897`; `config_model_packed.json` |
| activation | `LeakyReLU`, `negative_slope` 0.01, every layer | same | `C:a2_fast.h#L35`; `C:a2_fast.cpp#L899-L909` |
| gating | none: `gating_mode` all `"none"`, `secondary_activation` all `null`; no `gated` key in the export (the training config's `"gated": false` is accepted if present) | same | `C:a2_fast.cpp#L911-L917`, `#L923-L925`, `#L927-L933`; exported JSON (§7) |
| `layer1x1` | active, groups 1, with bias | same | `C:a2_fast.cpp#L940-L947` (active, groups); bias read by the fast-path loader, `#L202`, `#L259-L260` |
| `head1x1` | inactive | same | `C:a2_fast.cpp#L935-L938` |
| layer-array head | `out_channels` 1, `kernel_size` **16**, `bias` true; no `head_dilation` key (checked as default 1) | same | `C:a2_fast.h#L33`; `C:a2_fast.cpp#L949-L960` (`head_dilation` at `#L957`); `config_model_packed.json` |
| FiLM (all 8 sites) | inactive | same | `C:a2_fast.cpp#L962-L968` |
| `groups_input`, `groups_input_mixin` | 1, 1 | same | `C:a2_fast.cpp#L970-L974` |
| `slimmable` | `null` | same | `C:a2_fast.cpp#L976-L979` ("Not slimmable") |
| top-level `head` (post-stack) | `null` | same | `C:a2_fast.cpp#L839-L842` |
| `condition_dsp` | absent / `null` | same | `C:a2_fast.cpp#L844-L853` |
| `head_scale` | 0.01 in the training config; **rescaled on official exports** (see below). Written both as `config.head_scale` and as the last weight; the runtime uses the last weight | same | `config_model_packed.json` (`"head_scale": 0.01`); `C:a2_fast.cpp#L857-L859` (field must be a number, any value), `#L275-L276` (value taken from the last weight) |
| weight count | **1,871** | **12,146** | computed below; matches a trainer export (§7) |
| receptive field | 6,347 samples | 6,347 | `1 + Σ(k−1)·d + (16−1)`; reported by `nam-qualification check` on a trainer export (§7) |

`is_a2_shape` (`C:a2_fast.cpp#L832-L985`) is a strict detector: when a WaveNet config
matches it exactly, the core (and so the plugin) runs the specialised `A2FastModel`
instead of the generic WaveNet (`C:NAM/wavenet/model.cpp#L1321-L1322`). The plugin builds
with `NAM_ENABLE_A2_FAST` on macOS and Windows
(`P:NeuralAmpModeler/config/NeuralAmpModeler-mac.xcconfig#L27`,
`P:NeuralAmpModeler/config/NeuralAmpModeler-win.props#L6`). **Distill must emit configs
that pass `is_a2_shape`**, or plugins fall back to the slower generic path (still
correct, but not what an official A2 file gets). Traps when writing the JSON (Distill's
A1 exporter, `distill/student.py:163-193`, writes only `config.head_scale` and integer
`dilations` of these; the rest are new for A2):

- `bottleneck` must be written explicitly: a missing key reads as 0 and fails `ch != bn`
  (`C:a2_fast.cpp#L873-L875`).
- `activation` must be a list of 23 objects, each with `type: "LeakyReLU"` and
  `negative_slope: 0.01`; the plain string `"LeakyReLU"` used in the training config is
  rejected (`C:a2_fast.cpp#L900-L908`).
- The layer-array head must be a `head` object `{out_channels, kernel_size, bias}`, not
  A1's `head_size` / `head_bias` keys (`C:a2_fast.cpp#L950-L960`).
- `layer1x1` must be present and `active: true` (`C:a2_fast.cpp#L941-L945`).
- `config.head_scale` must be present as a number (`C:a2_fast.cpp#L857-L859`).
- `kernel_sizes` and `dilations` entries must be JSON integers (`6`, not `6.0`):
  `is_number_integer` rejects floats (`C:a2_fast.cpp#L885`, `#L895`).

### `head_scale` on real official files

The simplified trainer normalises the target audio to −18 dBFS RMS
(`T:nam/train/core.py#L875-L877`, `T:nam/data.py#L1031-L1072`, `normalize_joint_dataset_output` at `#L1069`). The dataset handshake
then registers `_ScaleOutputHook(1/scale)` (`T:nam/data.py#L602-L619`). At export that
hook multiplies every submodel's `config.head_scale` and last weight by `1/scale`, and
shifts `loudness` (`T:nam/data.py#L339-L388`). So a released A2 file has `config.head_scale`
= 0.01 · rms(train target) / 10^(−18/20), with the RMS taken over the training split only
(`T:nam/data.py#L1047-L1066`), not 0.01. The last weight is the float32 value
float32(0.01) times the same factor, so it can differ from `config.head_scale` in the last
float32 bits. The random-weight export in §7 has no dataset,
so this hook does not run there.

Consequences for Distill:

- The importer must accept any `head_scale` value.
- **Decision:** Distill writes `head_scale` 0.01 (config and last weight) and does not
  undo its normalisation. Distill's own targets are already level-matched to
  `target_rms_db` (−18 dBFS by default) whenever `normalize_loudness` is on, the default
  (`distill/train.py:38`, applied at `:154` and `:201`), and A1
  students are exported at that level today with a fixed `HEAD_SCALE`
  (`distill/student.py:36`). A2 follows the same convention, so A1 and A2 files from one
  run play at the same level. See Open question 5.

### Exact JSON emitted by the trainer for one submodel layer array

Captured from a trainer export (§7); key order as written by the trainer:

```text
input_size: 1, condition_size: 1,
head: {"out_channels": 1, "kernel_size": 16, "bias": true},
channels: C, kernel_sizes: [...23...], dilations: [...23...],
activation: [{"type": "LeakyReLU", "negative_slope": 0.01} × 23],
bottleneck: C,
head1x1: {"active": false, "out_channels": 1, "groups": 1},
layer1x1: {"active": true, "groups": 1},
groups_input: 1, groups_input_mixin: 1,
conv_pre_film / conv_post_film / input_mixin_pre_film / input_mixin_post_film /
activation_pre_film / activation_post_film / layer1x1_post_film / head1x1_post_film:
    {"active": false, "shift": true, "groups": 1},
gating_mode: ["none" × 23], secondary_activation: [null × 23], slimmable: null
```

and the WaveNet `config` is `{"layers": [that], "head": null, "head_scale": 0.01}` (before the
export hook described above).

### Weight count arithmetic

Per layer (`C` channels = bottleneck, kernel `k`): conv `k·C·C + C`, mixin `C`, layer1x1
`C·C + C`. Plus rechannel `C`, head `16·C + 1`, head_scale `1`. Σk over 23 layers = 21·6 +
2·15 = 156.

- Lite (C=3): 3 + (156·9 + 23·3) + 23·3 + 23·12 + (48 + 1) + 1 = **1,871**
- Full (C=8): 8 + (156·64 + 23·8) + 23·8 + 23·72 + (128 + 1) + 1 = **12,146**

Same formula as pinned-core `array_weight_count`, plus the `head_scale` weight read at
`wavenet.rs:209`,
(`qualification/pinned-core/src/wavenet.rs:600-685`).

## 3. Features the A2 presets use

Used: per-layer `kernel_sizes`; `LeakyReLU(0.01)`; `layer1x1` (active, groups 1);
layer-array conv head (`head.kernel_size` 16, bias); `bottleneck` field (= channels);
`head_scale` (0.01 in the training config, rescaled on official exports; §2).

Not used (and so not implemented by the Distill A2 student; the importer rejects them):
gating / blending / `secondary_activation`, FiLM, grouped convs, `head1x1`,
`bottleneck ≠ channels`*, `slimmable` channel slicing, post-stack `head`,
`condition_dsp`, multiple layer arrays.

\* **Decision:** the torch student supports `bottleneck ≤ channels` and `Tanh` so that the
repo's NAM Core-oracled fixture `a2_bottleneck.nam` can test the layer1x1 path; the
A2 presets themselves always have bottleneck = channels and LeakyReLU.

## 4. Weight order (per layer array)

Authority: pinned-core `build_array` (`qualification/pinned-core/src/wavenet.rs:795-876`),
which reads in NAM Core `set_weights_` order; the core's A2 fast path reads the identical
order (`C:NAM/wavenet/a2_fast.cpp#L195-L277`). All matrices are PyTorch `Conv1d` layout
`[out][in][k]` row-major, bias after weight
(`qualification/pinned-core/src/wavenet/conv.rs:3-5`), and tap `k` multiplies the input
`(kernel−1−k)·dilation` samples back (`conv.rs:176-184`) — i.e. exactly
`torch.nn.Conv1d(...).weight.flatten()`, valid (unpadded) causal convolution.

For an A2 layer array (no FiLM, no head1x1, no gating, groups 1):

1. rechannel `[C][input_size]`, no bias — `wavenet.rs:795`
2. for each of the 23 layers, in order:
   1. dilated conv weight `[bottleneck][C][k_i]` — `wavenet.rs:803`
   2. dilated conv bias `[bottleneck]` — `wavenet.rs:804`
   3. input mixin `[bottleneck][condition_size]`, no bias — `wavenet.rs:805`
   4. layer1x1 weight `[C][bottleneck]` — `wavenet.rs:807`
   5. layer1x1 bias `[C]` — `wavenet.rs:808`
   6. (head1x1 weight+bias only if active — `wavenet.rs:813-816`; not in A2)
   7. (FiLM sites only if active — `wavenet.rs:820-828`; not in A2)
3. head conv weight `[head_size=1][bottleneck][16]` — `wavenet.rs:871`
4. head conv bias `[1]` — `wavenet.rs:872-873`
5. (post-stack head, if any — `wavenet.rs:201-207`; not in A2)
6. `head_scale` (one float, the last weight) — `wavenet.rs:209`

pinned-core asserts the whole stream is consumed (`wavenet.rs:216-220`).

This is the same order as Distill's A1 export (`distill/student.py:163-193`, `Student.export`),
except that A1 has a 1×1 head and the A2 head has 16 taps.

### Forward pass (what the torch student must compute)

From `qualification/pinned-core/src/wavenet/layer.rs:8-16` and `array.rs:1-13`, matching
the trainer's torch layer (`T:nam/models/wavenet/_layer_array.py#L704-L774`) and array
(`#L1048-L1085`):

```text
x   = rechannel(input)                       # 1x1, no bias
acc = 0
for each layer (k_i, d_i):
    z   = conv_{k_i,d_i}(x) + mixin(cond)    # cond = the raw input
    a   = LeakyReLU_0.01(z)                  # bottleneck rows
    acc = acc + a                            # head contribution = a (head1x1 off)
    x   = x + layer1x1(a)                    # residual
out = head_scale * head_conv_k16(acc)        # head has bias
```

## 5. Version string and metadata

- Trainer writes `"version": "0.7.0"` (`T:nam/models/_constants.py#L4`), on the container
  and on every submodel (`T:nam/models/wavenet/_packed_wavenet.py#L157`, and each
  submodel's `_get_export_dict` `T:nam/models/exportable.py#L200-L207`).
- Core: `LATEST_FULLY_SUPPORTED_NAM_FILE_VERSION = "0.7.0"`,
  `EARLIEST_SUPPORTED_NAM_FILE_VERSION = "0.5.0"` (`C:NAM/get_dsp.h#L66-L67`); a file with a
  higher major or minor than 0.7 is rejected, and 0.7.x above 0.7.0 loads with a
  "partially-supported" warning (`C:NAM/get_dsp.cpp#L24-L40`, `#L116-L130`).
- Container top level: `version`, `metadata`, `architecture: "SlimmableContainer"`,
  `config: {"submodels": [{"max_value", "model"}…]}`, `weights: []`, `sample_rate`
  (`T:_packed_wavenet.py#L156-L172`).
- `metadata.date` on container and submodels (`T:exportable.py#L208-L223`), plus
  `loudness` and `gain` on every submodel (`T:nam/models/base.py#L374-L378`). The trainer
  also copies `loudness` and `gain` from the largest submodel to the container
  (`T:_packed_wavenet.py#L236-L247`) and stamps `metadata.weights_hash` on the container only (submodels carry none; §7)
  (`T:nam/models/content_hash.py#L1-L40`, recipe `nam-content-v1`, computed after post-hooks,
  `T:exportable.py#L185-L195`). Neither the core nor the plugin reads `weights_hash`
  (no occurrence in `C:NAM/` or `P:NeuralAmpModeler/`).
- Submodels carry `sample_rate` when the trainer knows it (the attribute is copied at
  `T:_packed_wavenet.py#L106` and written into the dict at `T:nam/models/base.py#L175-L185`). The core rejects a submodel whose rate differs from the
  container's, unless either rate is unknown (`C:NAM/container.cpp#L35-L46`, the exception at
  `#L39-L40`).
- User and training metadata, on the **container only**. The GUI
  (`T:nam/train/gui/__init__.py#L748-L755`) and Colab (`T:nam/train/colab.py#L127-L131`)
  pass `user_metadata` and `other_metadata={"training": …}`, and `export_container` merges
  both into the container's `metadata` (`T:_packed_wavenet.py#L171-L174`). User fields:
  `name`, `modeled_by`, `gear_type`, `gear_make`, `gear_model`, `tone_type`,
  `input_level_dbu`, `output_level_dbu` (`T:nam/models/metadata.py#L44-L67`).
- What players read from metadata: the core reads `loudness`, `input_level_dbu` and
  `output_level_dbu` when present (`C:NAM/get_dsp.cpp#L267-L277`, applied at
  `#L234-L239`). The plugin uses `input_level_dbu` for input calibration
  (`P:NeuralAmpModeler/NeuralAmpModeler.cpp#L692-L697`) and `output_level_dbu` for its
  Calibrated output mode (`#L716-L722`). It disables the Normalized output mode when
  `loudness` is missing and the Calibrated mode when `output_level_dbu` is missing
  (`#L952-L955`).

**Decision:** Distill A2 files use `"version": "0.7.0"` (the version the trainer writes, `T:nam/models/_constants.py#L4`), `sample_rate` 48000 on container and submodels, `metadata.date`, Distill's own
metadata, and `weights_hash` on the container only, computed with the trainer's documented recipe (verified
against a trainer export in tests). A1 files keep `"0.5.4"` unchanged.

**Decision (metadata):** A2 container metadata carries the same Distill fields as A1
files today (`name`, `modeled_by`, `gear_type`, `tone_type`, `training`;
`distill/train.py:638-641`), on the container only, as the trainer does. Submodels carry
only `date`. Distill **never** copies `loudness`, `gain`, `input_level_dbu` or
`output_level_dbu` from a teacher. A student is in general not any one teacher: it can
be a mix of several, each teacher is rendered with its own drive and calibration gain
(`distill/train.py:124`, `distill/teachers.py:114-122`), and with `normalize_loudness`
on (the default) the output is level-matched to `target_rms_db` (§2 Decision). So a
teacher's levels describe a different signal path. With those fields absent, the plugin
greys out input calibration (`P:NeuralAmpModeler/NeuralAmpModeler.cpp#L949-L951`) and
the Normalized/Calibrated output modes (`#L952-L955`) for the file, as it does for
Distill's A1 files today. See Open question 2 for the one case where a correct value is
known.

## 6. Packaging: container, not channel slicing

**Official A2 releases are a `SlimmableContainer` of two ordinary WaveNets: A2-Lite then
A2-Full. They do not use the `slimmable` channel-slicing field.**

- Export writes `architecture: "SlimmableContainer"` with each extracted submodel as a
  complete ordinary `WaveNet` (`T:_packed_wavenet.py#L134-L180`;
  `T:docs/source/tutorials/packed-training.rst#L160-L177` "Output files": "`model.nam` has
  architecture `SlimmableContainer`… embeds complete ordinary `WaveNet` models").
- Each submodel has `"slimmable": null`, and the core's A2 fast path refuses slimmable
  configs (`C:a2_fast.cpp#L976-L979`).
- `max_value`s: the A2 config sets `"container_max_values": "uniform"`
  (`config_model_packed.json`), which is `[(i+1)/n]` with the last forced to 1.0
  (`T:_packed_wavenet.py#L216-L233`). With two submodels: **A2-Lite `max_value` 0.5,
  A2-Full `max_value` 1.0**. `allowed_channels` lives inside the `slimmable` field
  (`C:NAM/wavenet/slimmable.h#L36`; `T:nam/models/wavenet/_wavenet.py#L23`), so with
  `slimmable: null` it is not used.
- Submodel order is ascending `max_value`: index 0 = Lite (3 ch), index 1 = Full (8 ch).
- Training: the two sizes are trained together in one run on the same data; each size
  predicts the same target, and the per-size losses are summed
  (`T:docs/source/tutorials/packed-training.rst#L147-L152`; summed in
  `PackedLightningModule.training_step`, `T:nam/train/lightning_module.py#L493-L500`). Their
  weights are independent (block-diagonal masks; `packed-training.rst#L13-L17`). Per-size
  best checkpoints may be used at export (`packed-training.rst#L160-L177`).

## 7. Verified against a trainer export

A random-weight container exported by the trainer itself (`PackedWaveNet.init_from_config`
on `config_model_packed.json`, then `export_container`) gives: version `0.7.0`,
submodels `max_value` `[0.5, 1.0]`, weight counts `[1871, 12146]`, the layer JSON in §2.
Through this repo's renderer, `nam-qualification check` passes on both widths
(load, block-size partitions, reset, container-vs-child), receptive field 6,347, and dial
values 0.0 → index 0, 0.5 → index 1. Running the trainer's own torch submodels on the
check's probe input matches the renderer's `width-0`/`width-1` output to 1.2e-7 / 1.9e-8,
so the §4 order agrees with the trainer end to end.

Recipe (trainer at the pinned commit, CPU torch):

```python
import torch
from nam.models.wavenet import PackedWaveNet
from nam.train.core import _get_packed_model_config
torch.manual_seed(0)
m = PackedWaveNet.init_from_config(_get_packed_model_config()["net"]["config"])
m.export_container(outdir, basename="a2_official_random")
```

The export has no `sample_rate`, because the trainer is only told the rate by its data
loader (`T:nam/train/core.py#L1436-L1437`). M1 commits this recipe as
`distill/tests/fixtures/make_upstream_a2_oracle.py`.

## 8. What NAM players expect

- **Width selection.** The core picks the first submodel whose `max_value` is greater than
  the dial value, else the last (`C:NAM/container.cpp#L84-L96`; header
  `C:NAM/container.h#L26-L29`). It requires strictly ascending `max_value` (equal values are rejected, `#L29`) and a last value ≥ 1.0
  (`C:container.cpp#L26-L33`). pinned-core matches this exactly
  (`qualification/pinned-core/src/model_runtime.rs:63-72`).
- **Plugin dial.** The NAM plugin has a `Slim` parameter, range 0–1, default 0.0
  (`P:NeuralAmpModeler/NeuralAmpModeler.cpp#L96`), passed straight to
  `SetSlimmableSize` (`#L732-L742`, and on load `#L766-L768`). Its icon is shown only for
  slimmable models (`#L958-L960`). With the official thresholds, dial 0.0–<0.5 plays
  A2-Lite and 0.5–1.0 plays A2-Full.
- **A2 fast path.** Plugins built from core v0.6.0 with `NAM_ENABLE_A2_FAST` run an exact
  A2-shaped WaveNet through `A2FastModel` (§2). That includes container submodels: each
  submodel is built through `get_dsp` (`C:NAM/container.cpp#L163`), so an A2-shaped
  submodel takes the fast path and any other WaveNet uses the generic path.
- **Version.** ≤ 0.7.x loads; 0.8+ does not (§5).
- **Older players.** `SlimmableContainer` arrived in core commit `32d43dd` (#242), first
  released in v0.5.0; the A2 fast path (`a7037e5`, #251) first shipped in v0.5.1. Core
  v0.4.0 has `LATEST_FULLY_SUPPORTED_NAM_FILE_VERSION = "0.6.0"` (`C:NAM/get_dsp.h#L45` at
  tag `v0.4.0`), and rejects a higher minor (`C:NAM/get_dsp.cpp#L68` at tag `v0.4.0`), so
  it rejects a 0.7.0 file. Players built on core < v0.5.0 therefore
  cannot load Distill's A2 files; that is why Distill keeps the A1 sizes (Standard …
  Nano) as a separate choice. *Unverified:* which hardware players (pedals) are A1-only;
  this spec has no source for any specific device.

## 9. Distill mapping (plan for M1–M4)

- `distill/student_a2.py`: torch A2 WaveNet implementing §2–§4, preset `a2-lite`
  (C=3) and `a2-full` (C=8); export to a single A2 WaveNet `.nam` (passes `is_a2_shape`).
- Importer: `.nam` → torch weights, the inverse of §4.
- Morph: the tone offset is added to `z` before LeakyReLU, which is the conv's own bias
  position, so it folds exactly into the dilated-conv bias (same argument as A1).
- M3 "A2 (plugins)" output: `SlimmableContainer` `[{0.5, A2-Lite}, {1.0, A2-Full}]`,
  both sizes trained in one run on the same teacher renders, losses summed.

## Open questions

1. **Dial direction.** The plugin's parameter is named "Slim", defaults to 0.0, and 0.0
   selects the *smallest* submodel (§8). Distill copies the official layout, so its files
   behave exactly like official ones either way; whether "0 = lightest" is the intended
   UX is upstream's call, not ours.
2. **Loudness / gain metadata.** Official exports compute `metadata.loudness` and `gain`
   per submodel and copy the largest's to the container (§5). Distill A1 files do not
   compute them today. The core reads `loudness` only if present
   (`C:NAM/get_dsp.cpp#L267-L276`, `#L234-L235`). Should Distill compute `loudness` for its
   own (normalised) output with the trainer's recipe, which would enable the plugin's
   Normalized mode? Left unset for now, to keep parity with A1 output; never copied from a
   teacher (§5). Similarly, when a recipe sets `calibrate_input_dbu`, the student's correct
   `input_level_dbu` is known (it equals `calibrate_input_dbu`) and could be written for A1
   and A2 alike.
3. **Training loss.** The trainer's A2 training loss is MSE (default `mse_weight` 1.0,
   `T:nam/train/lightning_module.py#L94`, used at `#L382-L391`) plus MRSTFT × 5e-4
   (`config_model_packed.json` `"loss"`); `"val_loss": "esr"` only picks the
   validation/checkpoint metric. Per-size losses are summed in
   `PackedLightningModule.training_step` (`T:lightning_module.py#L493-L500`). Learning rate
   0.004, `weight_decay` 3.17e-07 and `ExponentialLR` γ 0.994 are in
   `config_model_packed.json`; the config sets no scheduler `interval`
   (`T:lightning_module.py#L286-L293` passes it only if given), so Lightning's default,
   once per epoch, applies. Distill keeps its own loss (ESR + pre-emphasised ESR) and schedule for every
   student; this affects quality, not file compatibility.
4. **Standalone A2 sizes.** The task's `a2-full` / `a2-lite` choices export single A2
   WaveNets. These load in any A2-capable player and take the A2 fast path, but the
   trainer itself only ever writes them inside a container (the GUI and Colab call `PackedWaveNet.export`, which calls `export_container`,
   `T:_packed_wavenet.py#L118-L132`, `T:nam/train/gui/__init__.py#L748`,
   `T:nam/train/colab.py#L127`; `full.py` calls `export_container` directly with the
   per-size checkpoints, `T:nam/train/full.py#L308-L313`). M3's container is the
   "official A2" product.
5. **Output level (`head_scale`) — decided.** Official A2 files undo the trainer's −18 dBFS
   normalisation through `head_scale` (§2). The project owner left the choice to the
   implementer: Distill keeps its normalised level for every student (Decision in §2), so
   A1 and A2 files from one run, and the run's A/B previews, all play at the same level.
