# Running Distill on a cloud GPU

The worker image is PyTorch with CUDA 12.8, plus the prebuilt Rust renderer and the
`distill/` package. It contains no teacher models: `.dockerignore` lets in only `distill/`
and the renderer source, and the build workflow fails if any `.nam` file is in the image.

- **Build:** `docker build -t distill-worker .` from the repo root.
- **Published image:** every push that touches Distill or the renderer runs
  `.github/workflows/worker-image.yml`, which pushes `ghcr.io/benzo42069/distill-worker:<branch>`.
  This needs GitHub Actions to be enabled.
- **Serverless, later:** RunPod can build the endpoint image itself from this repo's
  Dockerfile (its GitHub integration), with no Actions and no registry. The amp packs stay out of
  the image either way, but RunPod's builder would download the whole repo to build it.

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
