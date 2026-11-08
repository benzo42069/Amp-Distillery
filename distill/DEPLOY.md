# Running Distill on a cloud GPU

The worker image is PyTorch with CUDA 12.8, plus the prebuilt Rust renderer and the
`distill/` package. It contains no teacher models: `.dockerignore` lets in only `distill/`
and the renderer source, and the build workflow fails if any `.nam` file is in the image.

- **Build:** `docker build -t distill-worker .` from the repo root.
- **Published image:** every push that touches Distill or the renderer runs
  `.github/workflows/worker-image.yml`, which pushes `ghcr.io/benzo42069/distill-worker:<branch>`.
  This needs GitHub Actions to be enabled.
- **Serverless:** RunPod can build the endpoint image itself from this repo's Dockerfile
  (its GitHub integration), with no Actions and no registry. The amp packs stay out of the image
  either way, but RunPod's builder downloads the whole repo to build it. See *Serverless worker*
  below.
- **Default command:** the image runs the Serverless worker (`python -m distill worker`). For a
  benchmark, override the command with `python -m distill bench`.

## Benchmark on a RunPod Pod

The setup script needs no container registry and no GitHub Actions.

1. **Make a read-only GitHub token.** On GitHub go to *Settings → Developer settings →
   Fine-grained tokens*. Give it access to this repo only, with **Contents: read**.
2. **Start a Pod.** In RunPod use *Pods → Deploy*. Pick an **RTX A4000** or **RTX 4000 Ada**,
   on-demand, with the **RunPod PyTorch** template.
3. **Run the script.** Choose *Connect → Web terminal* and paste:

   ```
   export GITHUB_TOKEN=github_pat_...
   curl -fsSL -H "Authorization: Bearer $GITHUB_TOKEN" \
     https://raw.githubusercontent.com/benzo42069/amp-distillery/main/distill/pod-setup.sh \
     | bash -s -- --parallel 1 2 4
   ```

   `--parallel 1 2 4` adds a capacity test after the normal runs. It starts 1, then 2, then 4
   short trainings (2,000 steps) at the same moment on the one GPU, which shows how many users
   one GPU can serve. Leave it off for a quicker run.

   The script:
   - downloads only `distill/` and the renderer source, and prints `.nam files: 0` to confirm
     no amp packs came with it;
   - builds the renderer, which takes about a minute;
   - runs a Quick (2,000-step) and a Normal (12,000-step) Standard run on two synthetic teachers;
   - finishes with a table:

   ```
   run           steps/s   render    train    total     cost  best val ESR
   bench-2000      ...
   bench-12000     ...
   ```

   With `--parallel`, a second table follows:

   ```
   at once      wall  each steps/s  runs/hour  vs first  cost/run
   1             ...
   2             ...
   4             ...
   ```

   If "vs first" for 4 is close to 4×, one GPU can train 4 users' runs at once for almost the
   same cost as one. Where it stops climbing is the limit for that GPU.

4. **Stop the Pod** when the table is in. It bills until you stop it.

The published image can also be used directly (*Edit template → Container image*
`ghcr.io/benzo42069/distill-worker:<branch>`, with a `read:packages` token as the registry
credential). That needs the GitHub Actions workflow to have run.

## Compare with the Mac (CUDA parity)

Run the same benchmark on the Mac:

```
cd <repo> && git pull && .venv/bin/python -m distill bench
```

The synthetic teachers come from a fixed seed, so both machines train on the same targets.

- **steps/s:** the speed comparison.
- **best val ESR:** should agree closely between MPS and CUDA. It won't match exactly, because
  GPUs round differently. If it differs by more than about 2×, or CUDA fails to converge, that's
  a parity problem to look into.
- **Exported `.nam`:** every export is already checked against the Rust renderer, and fails if
  the two disagree.

For a listening check with real amps, pass your own teachers to the benchmark:
`--teacher a.nam --teacher b.nam`.

## What the numbers set

- **GPU cost per run:** `total` time × the hourly price. The `cost` column assumes RunPod
  Serverless 16 GB Flex at $0.58/hr; change it with `--price`.
- **Render time:** a share of every run until rendered teachers are cached between users.

## Serverless worker

`python -m distill worker` is the RunPod Serverless handler (`distill/worker.py`). It runs one
job at a time and holds no storage keys. A RunPod job's input is only:

```json
{"run_id": "r_123", "job_token": "<one-time token>"}
```

The worker then talks to the API at `DISTILL_API_URL`. Every call sends
`Authorization: Bearer <job token>`:

| Call | Sends | Gets back |
|---|---|---|
| `POST /worker/start` | `run_id` | `request` (the blend request, with upload ids in place of paths) and `downloads` (`{id: {url, kind}}`, signed links) |
| `POST /worker/progress`, every 1 s | `progress.json`, new monitor snapshots (at most 80), the snapshot target once | `stop_requested` |
| `POST /worker/uploads` | the output files' names and sizes | a signed PUT link for each |
| `POST /worker/done` | `ok`, `error`, `stopped`, `timed_out`, `best_val_esr`, `steps_done`, `files`, timings, the last 40 log lines | — |

The upload links are requested at the end rather than at start, so they cannot expire during
a long run. A `/worker/start` must fail for a token that was already used.

What the worker checks before it trains:

- **Request:** the same rules as the dashboard's Train button (`distill/validate.py`).
- **References:** they must be upload ids listed in `downloads`, never paths.
- **`.nam` files:** at most 5 MB, the right JSON shape, an architecture the renderer runs, 48 kHz.
- **DIs:** 48 kHz mono WAV, at most 4 minutes and 50 MB.
- **Isolation:** with `DISTILL_WORKER=1`, the library and repo fallbacks for finding files are off.

Limits while it runs:

- **Each render:** a time limit (`DISTILL_RENDER_TIMEOUT`, by default half the job's limit) and an
  8 GB memory cap (`DISTILL_RENDER_MEMORY_MB`, Linux only).
- **The whole run:** a hard limit of 1.5 × (steps ÷ 28 + 25 s × teachers + 60 s). At the limit the
  worker stops the run with its best model. 90 s later it kills the run.

**A user's stop** becomes the run's `STOP` file, so the run ends with its best model. Never
cancel the RunPod job to stop a run.

**Outputs uploaded:** every `.nam`, `report.json`, `student.pt` and the `preview-*.wav` files.

**Errors:**
- *Problems with the job itself* (a bad file, a bad request): `error` holds a message that is
  safe to show the user.
- *Anything else:* `error` is a generic message, and `internal_error` plus `log_tail` are for us.

**Endpoint settings:** 16 GB GPU (RTX A4000 / 4000 Ada), execution timeout at least 65 minutes (the
longest run the page offers, A2 at 30,000 steps with 8 teachers, needs about 56; `RUNPOD_TIMEOUT_S`
on the API is 12000, the same as the endpoint's since 2026-11-08), one job per
worker, and `DISTILL_API_URL` set in the endpoint's environment.

**Test locally, no RunPod and no API needed:** a fake API stands in for both the API and storage.

```
python -m distill.tests.test_worker              # your teachers from ~/Documents/NAM EXAMPLES
python -m distill.tests.test_worker --quick      # validation and rejections only
python -m distill.tests.test_worker --teachers a.nam b.nam --steps 500 --stop-at 200
```

To run one job by hand against a real API, use `python -m distill worker --once job.json`.
