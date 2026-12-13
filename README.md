# The Amp Distillery

Blend several [Neural Amp Modeler](https://www.neuralampmodeler.com) (`.nam`) captures into
**one new model**. Pick your amps, give each a share (or a share of the lows, mids and highs), and
a small student network learns to play the blend. The output is an ordinary `.nam` file that
loads in the standard NAM plugin, as a single A1 model or NAM's A2 plugin layout.

This is the source of the hosted service at [ampdistillery.com](https://ampdistillery.com), and
it also runs entirely on your own machine.

## What's here

| Path | What it is |
|---|---|
| [`distill/`](distill/README.md) | The blending engine: teacher rendering, student training, export to `.nam`, the local dashboard and 3D training monitor, and the GPU worker for the hosted service. |
| [`server/`](server/README.md) | The hosted web service: a FastAPI app with Supabase sign-in, Postgres and storage, a credit ledger, Lemon Squeezy payments, and a dispatcher that sends runs to RunPod Serverless GPUs. |
| [`supabase/migrations/`](supabase/migrations) | The database schema, applied in name order. |
| [`qualification/runner/`](qualification/runner) | Rust CLI that renders NAM models (the teachers), matching the reference NAM implementation within 1e-5 (`qualification/pinned-core/tests/parity.rs`). |
| [`qualification/pinned-core/`](qualification/pinned-core) | `nam-rs`, the Rust NAM inference library the runner uses (MIT, see its `LICENSE` and `NOTICE`; local changes in `PATCH.md`). |
| [`docs/codebase-map.md`](docs/codebase-map.md) | A hop-by-hop map of the code, for contributors. |
| `Dockerfile` | The GPU worker image (CUDA PyTorch + the Rust renderer + `distill/`). |

## Quick start (local, no accounts)

You need Python 3.12 and Rust (`curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`).

1. Put your `.nam` captures in `~/NAM`, one folder per pack, or point `DISTILL_TEACHERS` at another folder.
2. Add a training signal: see [`distill/signals/README.md`](distill/signals/README.md).
3. Start the dashboard:

   ```sh
   python3 -m venv .venv && .venv/bin/pip install -r distill/requirements.txt
   .venv/bin/python -m distill dashboard      # http://127.0.0.1:8770
   ```

   On macOS you can instead double-click `Distill Dashboard.command`.

The command line (`python -m distill train`, `export`, `bench`, ...) and every recipe setting are
documented in [`distill/README.md`](distill/README.md).

## Running the hosted stack locally

`server/dev.py` runs the whole site on your machine with no cloud accounts: an embedded
Postgres (`pgserver`) with the schema, local file storage, and the GPU worker run in-process
instead of on RunPod. With no `SUPABASE_URL` set it signs you in as `dev@localhost`; set
`SUPABASE_URL` and `SUPABASE_ANON_KEY` to try real sign-in against a Supabase project.

```sh
uv venv -p 3.12 .venv
uv pip install --python .venv/bin/python -r server/requirements-dev.txt -r distill/requirements.txt
.venv/bin/python -m server.dev --port 8781
```

Training runs need Rust and the sweep in `distill/signals`, or an uploaded DI chosen as the
training signal.

Setting up a real deployment (Supabase, Lemon Squeezy, RunPod, Cloudflare) is covered in
[`server/README.md`](server/README.md), [`server/LAUNCH.md`](server/LAUNCH.md) and
[`distill/DEPLOY.md`](distill/DEPLOY.md). All secrets come from environment variables
(`server/config.py` lists every setting); none belong in the repo.

## Tests

```sh
.venv/bin/python -m pytest -q server/tests distill/tests/test_listening.py distill/tests/test_dashboard_files.py
```

The server tests start a throwaway local Postgres. When you change worker or training code, also
run the end-to-end worker test, which trains locally against a fake API:
`.venv/bin/python -m distill.tests.test_worker --teachers a.nam b.nam` (`--quick` for the
validation checks only). Like the hosted worker, it needs the training sweep in `distill/signals`.

## Not included

- **Amp captures.** No `.nam` captures are in the repo except small synthetic or MIT-licensed
  test fixtures. Only blend captures you own or have the rights to use.
- **Audio.** The training sweep, the listening clips and the stock cab IRs used by the hosted
  service are not redistributed here. See [`distill/signals/README.md`](distill/signals/README.md)
  and [`distill/cabs/README.md`](distill/cabs/README.md).

## Roadmap

Where the project is heading. Issues and pull requests on any of these are welcome.

- **Neural modeling beyond amps.** Bring the same distillation to nonlinear effects: overdrive,
  fuzz, distortion, compressors and preamps, so you can blend and distill pedal captures the way
  you blend amps today.
- **Pedals and full rigs.** Blend whole signal chains (pedal into amp into cab) and distill the
  whole chain into a single model you can load anywhere NAM runs.
- **CI and automated review.** Add continuous integration for the Python and Rust test suites,
  and use Codex for pull-request review and maintainer automation, so outside contributions get
  fast, consistent feedback.

## Contributing and security

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Please report security problems privately as described
in [`SECURITY.md`](SECURITY.md), not in public issues.

## License

Apache License 2.0, see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Bundled third-party code
keeps its own license (listed in `NOTICE`). The license does not grant rights to the
"The Amp Distillery" and "Abyssal Audio" names or logos; if you run your own copy of the
service, please use your own name, branding and legal pages (`server/web/terms.html`,
`privacy.html`, `refunds.html`).
