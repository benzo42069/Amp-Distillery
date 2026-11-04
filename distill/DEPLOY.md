# Running Distill on a cloud GPU

The worker image is PyTorch with CUDA 12.8, plus the prebuilt Rust renderer and the
`distill/` package. It contains no teacher models: `.dockerignore` lets in only `distill/`
and the renderer source, and the build workflow fails if any `.nam` file is in the image.

- **Build:** `docker build -t distill-worker .` from the repo root.
- **Published image:** every push that touches Distill or the renderer runs
  `.github/workflows/worker-image.yml`, which pushes `ghcr.io/benzo42069/distill-worker:<branch>`.

## Benchmark on a RunPod Pod

1. **Make a GitHub token RunPod can pull with.** On GitHub go to *Settings → Developer settings →
   Personal access tokens → Tokens (classic)*. Generate one with only `read:packages`.
2. **Give it to RunPod.** In the RunPod console go to *Settings → Container Registry Auth* and add:
   - registry `ghcr.io`
   - username `benzo42069`
   - the token as the password
3. **Start a Pod.** Use *Pods → Deploy*. Pick an **RTX A4000** or **RTX 4000 Ada**, on-demand, not spot.
   Choose *Edit template* and set:
   - **Container image:** `ghcr.io/benzo42069/distill-worker:<branch>`, where `<branch>` is the
     branch name with `/` replaced by `-`
   - **Registry credentials:** the one from step 2
   - **Container disk:** 20 GB
4. **Read the results.** Open the Pod's **Logs**. The benchmark starts by itself and runs a Quick
   (2,000-step) and a Normal (12,000-step) Standard run on two synthetic teachers. It finishes with
   a table:

   ```
   run           steps/s   render    train    total     cost  best val ESR
   bench-2000      ...
   bench-12000     ...
   ```

5. **Stop the Pod** when the table is in. It keeps billing while it idles.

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
