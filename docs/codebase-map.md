# Codebase map: The Amp Distillery

Read on 2026-11-07 from branch `polish-2026-11-07` (base `e5db8e8`, plus the commits that keep
previews playing and end leftover renderers).
Line numbers are for the working copy as read, so grep before editing. Items marked (unverified)
were read from source or docs but not run.

## 1. Overview and the hosted run, hop by hop

The Amp Distillery trains a small neural amp model (the "student") that reproduces a blend of several
NAM captures (the "teachers"). The local Mac dashboard and the hosted site share the browser code in
`distill/static/` (`app.js`, `monitor.js`). The hosted stack is a FastAPI app (`server/`), Supabase for
sign-in, Postgres and private storage, and RunPod Serverless GPU workers running `distill/worker.py`
from the `Dockerfile` image. Credits are held when a run is queued and charged for the steps trained.

1. **Page.** `/app` and `/app.html` (`server/routes_runs.py:404-405`) serve `distill/static/index.html`
   with `server/web/hosted-boot.js` injected before `app.js` (`routes_runs.py:53`, `:60-63`, `:397-402`).
   `hosted-boot.js:19` wraps `window.fetch` so every `/api/*` call carries the Supabase bearer token.
2. **Upload.** `POST /api/uploads` (`routes_runs.py:157`) calls `_store_upload` (`:187`). It checks the
   file (`distill/validate.py` `check_nam` :138, `check_di` :166, `check_cab` :228), dedupes by sha256,
   checks quota, inserts a row with `validated=false`, puts the bytes in storage, then sets `validated=true`.
3. **Queue.** app.js:323 posts `/api/train` to `routes_runs.py:284` `train()`. That applies the `train`
   rate limit (`ratelimit.py:21`), calls `credits.ensure_profile` (`credits.py:109`), then `runs.submit`
   (`runs.py:92`). `submit` runs `validate.build_recipe` (`validate.py:44`), checks the step choice and
   GPU time limit, locks the profile, checks the balance (`credits.run_cost` `credits.py:69`: steps plus
   1000 per model), allows two queued runs per user, inserts a `queued` run and a ledger `hold`
   (`credits.add_entry` `:99`). Then `s.kick()` (`app.py:54`) wakes the dispatcher.
4. **Dispatcher.** `routes_runs.py:437` `Loops` is a thread inside the API process. It calls
   `runs.dispatch_once` (`runs.py:233`) every 5 s or when kicked, `runs.watchdog_once` (`:269`) every
   30 s, and the sweeps hourly. `dispatch_once` starts the oldest queued run whose owner has nothing
   active (`FOR UPDATE SKIP LOCKED`), respects `MAX_IN_FLIGHT` and the daily step brake, sets `starting`,
   and stores only the SHA-256 of a new one-time job token (`runs.py:64`). Then `RunPod.submit`
   (`gpu.py:20`) posts `{run_id, job_token}` to the endpoint's `/run`. A submit error refunds via
   `_finish_failed` (`runs.py:171`).
5. **Watchdog.** `watchdog_once` requeues `starting` runs with no RunPod job after 120 s. It fails runs
   whose RunPod job died, runs with no GPU after 15 min (one requeue first), runs quiet for 10 min, and
   runs past time limit plus 5 min, and cancels their jobs. If RunPod says COMPLETED but `/worker/done`
   never arrives, `_recover_finished` (`:401`) finishes the run from files in storage.
6. **Worker start.** RunPod calls `handler` (`distill/worker.py:426`), which calls `run_job` (`:291`).
   `POST /worker/start` (`routes_runs.py:341` to `runs.worker_start` `:438`) moves `starting` to
   `training` and returns the recipe with upload ids and 1-hour signed download links. `fetch_inputs`
   (`worker.py:132`) downloads and rechecks the files, then rebuilds the recipe with local paths.
7. **Train.** `run_job` starts `python -m distill train recipe.json --out runs` in its own process group
   (so leftover renderers are killed with it). That reaches `__main__.py:39` `cmd_train`, then `train.py:343` `train()`:
   - `prepare` (`train.py:110`) renders each teacher with the Rust renderer via `teachers.render`
     (`teachers.py:125`), cached by content hash;
   - `Student` (`student.py:78`) trains with the ESR loop (`train.py:396`);
   - `progress.json` (`write_progress` `:582`), `snapshots.jsonl` and `live.json` (`Snapshots` `:494`)
     are written as it goes, and a `STOP` file ends the run early;
   - the best state is exported by `export` (`:600`), checked against the Rust renderer by `_verify` (`:625`);
   - `report.json` (`:455`) and listening previews (`write_listening` `:321`) come last.
8. **Progress.** `worker.Relay` (`worker.py:200`) posts to `POST /worker/progress` every 1 s
   (`PROGRESS_EVERY`, `worker.py:50`). The route (`routes_runs.py:346`) calls `runs.worker_progress`
   (`runs.py:511`), which stores progress, snapshots and live frames. A `stop_requested` in the reply
   becomes the `STOP` file, so a user's stop keeps the best model.
9. **Uploads.** The worker posts names and sizes to `/worker/uploads` (`routes_runs.py:351` to
   `runs.worker_uploads` `:549`). Names must match `OUTPUT_RE` (`runs.py:52`), and are recorded in
   `issued_outputs` before any link is issued. The worker then PUTs each file (`worker.py:116` `upload`).
10. **Done.** `POST /worker/done` (`routes_runs.py:356` to `runs.worker_done` `:569`). A failure goes to
    `_finish_failed`, which releases the hold. A success checks that a `.nam` exists, reads `report.json`
    (`_read_report` `:615`), and calls `finish_done` (`:185`). That sets `done`, releases the hold, charges
    for the steps done, and thins snapshots to about 20. Then the route kicks the dispatcher.
11. **Results.** app.js polls `GET /api/runs` (`routes_runs.py:292` to `runs.list_runs` `:682`) every
    2.5 s, and `GET /api/runs/{name}` (`runs.detail` `:692`) for the selected run, which returns 1-hour
    signed download links. The monitor (`/monitor`, `routes_runs.py:409`, `monitor.js`) reads
    `/api/runs/{name}/snapshots` (`runs.snapshots` `:765`). Outputs are deleted 30 days after the run
    finishes (`ops.sweep_outputs` `ops.py:127`).

The local dashboard (`distill/dashboard.py`, port 8770) runs the same `train.py` with no accounts or storage layer.

## 2. Directory map (top two levels)

Skipped: `.venv/`, `runs/` (gitignored outputs, including `runs/_server-dev`), `node_modules/`, `target/`,
`__pycache__/`.

```
.                               repo root
├── .claude/                    local Claude Code config (launch.json); not product code
├── .github/workflows/          worker-image.yml: builds and pushes the GPU worker image (the only workflow)
├── .dockerignore               allowlist for the worker image: distill/ and the renderer source only
├── Dockerfile                  worker image: CUDA PyTorch base, builds the Rust renderer, CMD = worker
├── Distill Dashboard.command   macOS double-click launcher for the local dashboard
├── HANDOFF.md                  an old session handoff; stale (section 9)
├── README.md                   front page; points at distill/README.md
├── distill/                    training pipeline, local dashboard, hosted worker, shared web UI
│   ├── __main__.py             `python -m distill`: dashboard, list, train, export, bench, worker
│   ├── train.py                teachers to student training loop, export, report, listening clips
│   ├── student.py              the student network (presets) and export to .nam
│   ├── teachers.py             teacher catalog; Rust-rendered teacher outputs, cached
│   ├── shaping.py              band split (crossovers) and alignment for band-weighted blends
│   ├── shares.py               per-teacher share and neuron stats for the monitor
│   ├── validate.py             request validation (build_recipe), .nam/.wav/cab checks, size limits
│   ├── audio.py                WAV read, write, resample
│   ├── worker.py               hosted worker: run_job, the /worker/* protocol, Relay
│   ├── dashboard.py            local stdlib HTTP server on 127.0.0.1:8770
│   ├── bench.py                `python -m distill bench`
│   ├── pod-setup.sh            RunPod Pod benchmark bootstrap
│   ├── requirements.txt        local deps (numpy, torch)
│   ├── worker-requirements.txt locked worker deps (runpod, numpy, ...); torch comes from the base image
│   ├── DEPLOY.md               running the worker on RunPod; the protocol table
│   ├── HOSTING_PLAN.md         the hosted-product plan
│   ├── README.md               using the local dashboard
│   ├── cabs/                   two stock speaker-cab IRs (WAV)
│   ├── signals/                the bundled DI sweep and listening clips
│   ├── examples/               example recipe JSON
│   ├── static/                 shared web UI: app.js, monitor.js, index.html, monitor.html, styles.css, vendor/
│   ├── tests/                  test_worker.py (end to end), fake_api.py (stand-in API)
│   └── ui-kit/                 Graphite Ice design kit (SVG source, export script)
├── server/                     hosted FastAPI API and website (section 3)
│   ├── *.py                    app, config, auth, db, credits, runs, routes_*, payments, storage, gpu, ops, ratelimit, assets, dev, apple_secret
│   ├── web/                    website pages, auth.js, hosted-boot.js
│   ├── tests/                  pytest suite against a real local Postgres (section 7)
│   ├── README.md               API setup: Supabase, Lemon Squeezy, environment table
│   ├── LAUNCH.md               launch checklist
│   ├── requirements.in / .txt  pinned API dependencies (.txt compiled from .in)
│   └── requirements-dev.txt    adds pgserver and pytest
├── supabase/migrations/        9 SQL files, applied in name order (section 5)
├── qualification/              Rust NAM renderer (runner/, pinned-core/) and its qualification records
├── gain/                       research experiments and evidence (INDEX.md, per-experiment folders)
├── triage/                     NAM corpus triage: inventories, source excerpts, handoffs, tests
└── docs/                       this file
```

## 3. Key modules

Line numbers are for the working copy. Callers are direct callers.

### server/ (hosted API, run with `uvicorn server.app:app`)

- **`app.py`**: `create_app` (`:60`) builds `Services` (`:37`: settings, db, verifier, storage, gpu, auth
  admin, limiter), registers the route modules (`:114-116`), starts the loops when `BACKGROUND_LOOPS=1`
  (`:118-127`), and mounts `/static` and the website (`:129-130`). `build_from_env` (`:134`) and
  `__getattr__` (`:141`) serve uvicorn. Global handlers map `ValueError` to 400 and `PermissionError` to
  401 (`:70-76`). Also has `/api/config` (`:78`), `/api/me` (`:105`) and dev-only `/dev/sign-in` (`:92`).
- **`config.py`**: `Settings` (`:16`) reads all settings from the environment (section 6). `check` (`:76`)
  refuses unsafe combinations, such as `DEV_LOGIN` with a real Supabase project.
- **`auth.py`**: `Verifier` (`:26`, `verify` `:33`) checks Supabase session JWTs. Asymmetric keys come from
  the project's JWKS. HS256 uses the legacy secret only when one is set. `bearer` (`:62`) reads the header.
- **`db.py`**: `Db` (`:15`), a psycopg pool with prepared statements off (`:18`) for Supabase's transaction
  pooler. `tx` (`:21`) gives one transaction.
- **`credits.py`**: `FREE_GRANT` 34,000 (`:16`), 1,000 per model (`:17`), steps 100 to 60,000 (`:18`), grant
  brakes (`:22-25`). `run_cost` (`:69`), `lock_profile` (`:87`, `SELECT ... FOR UPDATE`), `balance` (`:94`),
  `add_entry` (`:99`, idempotent by key), `ensure_profile` (`:109`, creates the profile and pays the free
  grant once the email is verified). Called by app, routes_runs, routes_pay, runs, payments and ops.
- **`runs.py`**: the queue and state machine (the transition table is in the docstring, `:1-17`). Constants
  `:34-53` (`ACTIVE` `:34`, `MAX_QUEUED_PER_USER` `:35`, `STUCK_NO_JOB_S` `:36`, `STUCK_STARTING_S` `:37`,
  `NO_PROGRESS_S` `:38`, `OUTPUT_RE` `:52`). Functions: `live_token` (`:68`), `submit` (`:92`), `stop` (`:148`),
  `_finish_failed` (`:171`), `finish_done` (`:185`), `dispatch_once` (`:233`), `watchdog_once` (`:269`),
  `worker_run` (`:426`, token and status check), `worker_start` (`:438`), `worker_progress` (`:511`),
  `worker_uploads` (`:549`), `worker_done` (`:569`), `list_runs` (`:682`), `detail` (`:692`), `snapshots` (`:765`).
- **`routes_runs.py`**: uploads, runs, the worker protocol, local storage links and the hosted pages.
  `QUOTA_BYTES` 200 MB (`:47`), `MAX_UPLOADS` 300 (`:48`), `MAX_WORKER_BODY` 4 MB (`:50`), `UPLOAD_SLOTS` (`:69`,
  two concurrent checks). The upload size middleware is `:76-87`. `Loops` (`:437`): `kick` (`:447`), `_run`
  (`:469`, up to 20 dispatches per pass, `:486-489`), watchdog, and `_sweep` hourly (`:458`).
- **`routes_pay.py`**: packs, checkout, ledger, and the webhook (`register` `:23`). The webhook checks the
  signature with `LemonSqueezy.verify` (`payments.py:96`) and runs `payments.apply` in a thread (`:93`).
- **`payments.py`**: `Pack` (`:32`), `parse_packs` (`:43`), `Event` (`:55`), `LemonSqueezy` (`:74`: `checkout`
  `:82`, `verify` `:96`), `parse_event` (`:106`), `apply` (`:154`: each event stored once under an advisory
  lock), `_apply` (`:183`), `_take_back` (`:218`: refunds the share still owed). Test-mode keys get a `test:` prefix (`:119`).
- **`routes_ops.py`**: account routes, `/healthz`, body-size checks and security headers. `BODY_LIMITS`
  (`:22`), `PUBLIC_API` (`:24`), `SECURITY_HEADERS` (`:26`), `body_refusal` (`:34`), `content_security_policy`
  (`:60`), middlewares `limits_and_headers` (`:97-113`) and `refuse_unread_bodies` (`:115-118`). Every `/api/`
  and `/worker/` path except the public ones needs a bearer header before the body is read.
- **`ops.py`**: `account` (`:35`), `delete_account` (`:55`, refused while a run is on a GPU), `sweep_outputs`
  (`:127`), `sweep_orphans` (`:202`), storage delete retries (`_queue_deletes` `:150`, `delete_or_queue` `:159`,
  `sweep_pending_deletes` `:175`), `health` (`:223`), auth admin (`:94`, `:108`, `:119`).
- **`gpu.py`**: `RunPod` (`:13`: `submit` `:20`, `cancel` `:25`, `status` `:29`), `InProcess` (`:38`, runs
  `distill.worker.run_job` in a thread when `GPU=fake`), `Recorder` (`:67`, for tests), `from_settings` (`:89`).
- **`storage.py`**: `SupabaseStorage` (`:41`: `download_url` `:73`, `upload_url` `:82`, `size` `:89`) and
  `LocalStorage` (`:110`: HMAC links `sign` `:152`, `verify` `:156`, served at `/_storage/...`). `BUCKETS` (`:18`).
- **`ratelimit.py`**: `RULES` (`:21-28`, per user for upload, train, checkout, account; per IP for api and
  worker). `Limiter` (`:39`, in memory). `client_ip` (`:62`) trusts `CF-Connecting-IP` only from loopback.
- **`assets.py`**: `version` (`:26`) hashes the site's JS and CSS; `stamp` (`:38`) adds `?v=`. **`dev.py`**: runs the
  whole site locally (`main` `:55`). **`apple_secret.py`**: Sign in with Apple secret maker (`make_secret` `:27`).
- **`web/`**: `auth.js` (`config` `:16`, `devClient` `:22`, `session` `:51`, `api` `:148`) and the page scripts.

### distill/ (training, local dashboard, worker)

- **`train.py`**: `train` (`:343`) is the entry point. `prepare` (`:110`), `listening_targets` (`:285`),
  `write_listening` (`:321`), `Snapshots` (`:494`), `write_progress` (`:582`), `load_student` (`:593`),
  `export` (`:600`), `_verify` (`:625`). Run by `__main__.cmd_train` and by `worker.run_job`.
- **`student.py`**: `PRESETS` (`:26`: standard, lite, feather, nano), `Student` (`:78`), `export` (`:163`), `save_nam` (`:196`).
- **`teachers.py`**: `RUNNER_BIN` (`:21`), `ensure_runner` (`:42`, builds the Rust binary once with cargo),
  `describe` (`:52`), `catalog` (`:77`), `render` (`:125`, cache key from file hash and settings), `render_many` (`:167`).
  Teachers are found under `DISTILL_TEACHERS` (default `~/NAM`, `:24`); the repo's own folders are skipped (`:30`).
- **`validate.py`**: limits (`:23-41`: NAM 5 MB, DI 50 MB, cab 4 MB, `MAX_LISTEN_DIS` 4, `STOCK_CABS`),
  `build_recipe` (`:44`), `check_nam` (`:138`), `check_di` (`:166`), `check_cab` (`:228`).
- **`worker.py`**: the hosted job. Constants `:50-59`. `time_limit` (`:66`) is 1.5 x (steps / 28 + 25 per
  model + 60) seconds. `Api.post` (`:75`, with retries), `download` (`:104`), `upload` (`:116`), `fetch_inputs`
  (`:132`), `Relay` (`:200`: `tick` `:216`, `request_stop` `:211`), `run_job` (`:291`), `handler` (`:426`), `main`
  (`:430`, `--once JOB.json` or the RunPod serverless start).
- **`dashboard.py`**: the local server. `State` (`:34`), `start_training` (`:154`), `stop_training` (`:186`),
  `export_blend` (`:199`), `reveal` (`:218`), `Handler` (`:231`: `do_GET` `:258`, `do_POST` `:301`), `serve` (`:342`).
- **`__main__.py`**: subcommands `dashboard`, `list`, `train` (`:39`), `export` (`:44`), `bench`, `worker`.
- **`shares.py`** (`blend_shares` `:32`, `neuron_stats` `:56`) and **`shaping.py`** (`band_irs` `:51`, `align`
  `:101`, `band_mix` `:118`; Low/Mid/High at 300 Hz and 2 kHz) feed the monitor and band-weighted blends.
- **`audio.py`**: `read_wav` (`:21`), `load_di` (`:68`, to 48 kHz mono), `resample` (`:79`), `write_wav` (`:110`).
- **`bench.py`**: `main` (`:151`), price default `PRICE_PER_HOUR` 0.58 (`:41`).

### Browser code

- **`distill/static/app.js`** (955 lines in the working copy) serves both front ends. `HOSTED` (`:24`) is
  `window.DISTILL_HOSTED`, set by `hosted-boot.js`. `api()` (`:29`). Train submit sends `mode: "mix"`
  (`:317`) to `/api/train` (`:323`). HOSTED-only branches are at `:98`, `:135`, `:146`, `:208`, `:237-241`,
  `:251`, `:326-327`, `:426`, `:428`, `:432`, `:459`, `:466`, `:686`, `:881`, `:934-937`, `:947-948`. The morph
  blender (`:530`, `:834`) posts `/api/export` (`:866`). The poll loop is at `:941-953`.
- **`distill/static/monitor.js`** (1114 lines): the 3D monitor. It reads `/api/runs/...` and posts `/api/stop`
  (`:1073`). It uses `window.DISTILL_HOSTED` for reconnect and redirect (`:1064`, `:1084`).
- **`server/web/hosted-boot.js`**: a classic script that loads before app.js. Its fetch wrapper is `:19-35`.
  It adds the credits pill and the upload area (`refreshMe` `:57`, `topBar` `:68`, upload calls `:113`, `:139`, `:163`).

## 4. HTTP endpoints

Auth: **user** = `Depends(current_user)` (a Supabase bearer token); **worker** = a bearer job token that must
match a live run (`runs.live_token` `:68`, `worker_run` `:426`); **webhook** = HMAC `X-Signature`;
**public** = no auth; **local** = the local dashboard only.

| Method | Path | File:line | Auth | Notes |
|---|---|---|---|---|
| GET | `/api/config` | app.py:78 | public | Supabase URL and anon key, packs, step limits, providers |
| POST | `/dev/sign-in` | app.py:92 | public (dev) | Only with `DEV_LOGIN=1` |
| GET | `/api/me` | app.py:105 | user | Profile and balance; pays the free grant when due |
| GET | `/api/packs` | routes_pay.py:46 | public (optional user) | In test mode, packs show only to test buyers |
| POST | `/api/checkout` | routes_pay.py:52 | user | Lemon Squeezy checkout URL |
| GET | `/api/ledger` | routes_pay.py:69 | user | Last 100 ledger rows |
| POST | `/webhooks/lemonsqueezy` | routes_pay.py:77 | webhook | `order_created`, `order_refunded` |
| GET | `/api/account` | routes_ops.py:124 | user | Balance, counts, storage used |
| DELETE | `/api/account` | routes_ops.py:128 | user | Body `{confirm: "DELETE"}`; 409 while a run is on a GPU |
| GET | `/healthz` | routes_ops.py:145 | public | Detail only with `X-Health-Key`; 503 when unhealthy |
| GET | `/api/library` | routes_runs.py:110 | user | Teacher uploads as library rows |
| GET | `/api/library-folder` | routes_runs.py:114 | user | Always `{folder: ""}` on hosted |
| GET | `/api/signals` | routes_runs.py:118 | user | Bundled DI plus the user's DIs |
| GET | `/api/uploads` | routes_runs.py:122 | user | Teachers, DIs, cabs, bytes used and quota |
| POST | `/api/uploads` | routes_runs.py:157 | user | Multipart `file` plus `kind` = teacher, di or cab |
| DELETE | `/api/uploads/{upload_id}` | routes_runs.py:270 | user | 409 if a queued or active run uses the file |
| GET | `/api/cabs` | routes_runs.py:128 | user | Stock cabs and the user's cabs |
| GET | `/api/cabs/stock/{name}` | routes_runs.py:135 | user | Stock cab WAV, private cache |
| GET | `/api/cabs/{upload_id}` | routes_runs.py:143 | user | The user's cab WAV |
| POST | `/api/train` | routes_runs.py:284 | user | Queues a run and holds credits; rate limit `train` |
| GET | `/api/runs` | routes_runs.py:292 | user | `{runs, running}` with queue position and wait estimate |
| GET | `/api/runs/{name}` | routes_runs.py:300 | user | Summary, recipe, report, progress, files, signed URLs when done, log |
| GET | `/api/runs/{name}/snapshots` | routes_runs.py:296 | user | Query `after`, `live_after` |
| POST | `/api/stop` | routes_runs.py:304 | user | Queued: cancel and release. Active: ask the worker to stop |
| POST | `/api/export` | routes_runs.py:310 | user | Always 400 on hosted (morph not available) |
| POST | `/worker/start` | routes_runs.py:341 | worker | starting to training; returns recipe and download links |
| POST | `/worker/progress` | routes_runs.py:346 | worker | Progress, snapshots, live frames; returns `stop_requested` |
| POST | `/worker/uploads` | routes_runs.py:351 | worker | Names and sizes; returns signed PUT links |
| POST | `/worker/done` | routes_runs.py:356 | worker | Final result; releases or charges the hold |
| GET / PUT | `/_storage/{bucket}/{path}` | routes_runs.py:366, :379 | signed link | Local storage only; PUT capped at 60 MB |
| GET | `/app`, `/app.html`, `/monitor` | routes_runs.py:404, :405, :409 | public page | Dashboard and monitor pages with hosted-boot injected |
| GET | `/static/*`, `/*` | app.py:129-130 | public | Static files and the website (`server/web`) |

Local dashboard routes (`distill/dashboard.py:258-321`, **local**): GET `/api/library`, `/api/library-folder`,
`/api/signals`, `/api/cabs`, `/api/cabs/stock/{name}`, `/api/runs`, `/api/runs/{name}`,
`/api/runs/{name}/snapshots`, `/files/{run}/{name}`, `/monitor`. POST `/api/train`, `/api/stop`, `/api/export`,
`/api/reveal`. Every request needs a loopback Host header, and POSTs also need `X-Distill: 1`.

## 5. Data model

Migrations are in `supabase/migrations/` and are applied in name order (`server/README.md:45-49`).

| File | What it adds |
|---|---|
| `20261106000000_init.sql` | Tables `profiles`, `free_grants`, `uploads`, `runs`, `run_snapshots`, `credit_ledger`, `payments`. RLS on everywhere. Ledger append-only trigger (`:113-124`). Browser grants limited to some columns of `runs` (`:139-141`). Own-row select policies (`:150-159`). |
| `20261106000100_storage.sql` | Private buckets `uploads` and `outputs`, 50 MB limit, no storage policies. |
| `20261107000000_runs.sql` | `runs.report jsonb`; unique index on `(user_id, name)`. |
| `20261108000000_payments.sql` | `payments.outcome` (`done` or `retry`) and `payments.result`. |
| `20261109000000_launch.sql` | `runs.outputs_expired_at`, `runs.issued_outputs`; retention and unfinished-upload indexes. |
| `20261110000000_live.sql` | `runs.live jsonb`: the newest live monitor frames. |
| `20261111000000_pending_deletes.sql` | `pending_deletes (bucket, path)`: storage deletes to retry. |
| `20261111000100_job_token_index.sql` | Partial index on `runs.job_token_hash`. |
| `20261112000000_cab_uploads.sql` | Widens `uploads.kind` to allow `'cab'`. |

Key tables:

- **`profiles`**: `user_id` (PK, FK to `auth.users`), `email`, `free_grant_given`, `storage_bytes` (>= 0).
  Locked `FOR UPDATE` before any balance change.
- **`free_grants`**: `email_hash` (PK). Kept after account deletion, so the free grant is one per email.
- **`uploads`**: `kind` in (`teacher`, `di`, `cab`) (`init` plus `cab_uploads`), `name` (1 to 200 chars),
  `sha256`, `size` (> 0), `storage_path` (unique), `validated` (false until stored), `duration_s`,
  `info jsonb` (the teacher's `describe` output).
- **`runs`**: `name` (unique per user), `status` in (`queued`, `starting`, `training`, `exporting`, `done`,
  `failed`, `cancelled`), `recipe jsonb` (upload ids in `teachers[].file`, `input`, `validation_input`,
  `listen`), `steps` (100 to 60,000), `teacher_count` (1 to 8), `credits_held` (> 0), `steps_done`,
  `runpod_job_id`, `job_token_hash` (cleared at finish), `stop_requested`, `progress jsonb`, timestamps,
  `error` (user-facing), `internal_error` (ours only), `best_esr`, `outputs jsonb` (downloadable names),
  `issued_outputs jsonb`, `report jsonb`, `live jsonb`, `outputs_expired_at`. Browsers may read only some
  columns; `job_token_hash`, `runpod_job_id`, `internal_error` and `live` are not granted to them.
- **`run_snapshots`**: `(run_id, seq)` PK. `seq = -1` is the monitor target, `seq >= 0` are rolling snapshots.
- **`credit_ledger`**: append-only. `amount` (positive adds credits), `kind` in (`free_grant`, `purchase`,
  `hold`, `release`, `charge`, `refund`, `admin`), `run_id`, `payment_id`, `idempotency_key` (unique), `note`.
  `user_id` becomes null on account deletion.
- **`payments`**: one row per Lemon Squeezy event. `event_key` (unique) is `{event}:{order}`, plus status and
  refunded amount for refunds, with a `test:` prefix in test mode.

**Credits ledger.** The balance is `sum(amount)` per user (`credits.balance`, `:94`):

| Kind | Written at | Idempotency key | Effect |
|---|---|---|---|
| `free_grant` | credits.py:143 | `grant:{user_id}` | +34,000 once per verified, non-disposable email |
| `purchase` | payments.py:200 | `{prefix}purchase:{order_id}` | + pack credits x quantity |
| `hold` | runs.py:144 | `run:{id}:hold` | - (steps + 1000 x models) when queued |
| `release` | runs.py:168 | `run:{id}:release` | + the held amount when the run ends or is cancelled |
| `charge` | runs.py:199 | `run:{id}:charge` | - cost of steps done (nothing if zero) |
| `refund` | payments.py:238 | `{prefix}refund:{order}:{status}:{amount}` | - the refunded share, less what was taken before |

So a run's net cost is the charge for steps trained, never more than the hold (`runs.py:197-198`). A refund
can drive the balance negative, which blocks new runs until it is topped up (`server/README.md:116-118`).

## 6. Configuration

### API settings (`server/config.py`, from the environment)

| Env var | config.py | Default | Notes |
|---|---|---|---|
| `DATABASE_URL` | :17 | required | Supabase transaction pooler (port 6543) |
| `PUBLIC_URL` | :18 | `http://127.0.0.1:8780` | Public origin; workers call `/worker/*` here |
| `SUPABASE_URL` | :21 | none | Also the token issuer |
| `SUPABASE_ANON_KEY` | :22 | none | Public; sent to the browser |
| `SUPABASE_SERVICE_KEY` | :23 | none | Secret: storage and user deletion |
| `SUPABASE_JWT_SECRET` | :25 | none | Only for legacy HS256 projects |
| `STORAGE` | :28 | `supabase` | `local` for development |
| `LOCAL_STORAGE_DIR` | :29 | `./local-storage` | Local storage root |
| `LINK_SECRET` | :30 | none | Signs local storage links; required when `STORAGE=local` |
| `GPU` | :33 | `runpod` | `fake` runs the worker in-process |
| `RUNPOD_API_KEY` | :34 | none | Secret |
| `RUNPOD_ENDPOINT_ID` | :35 | none | Serverless endpoint |
| `MAX_IN_FLIGHT` | :36 | `10` | Runs on GPUs at once, across all users |
| `BACKGROUND_LOOPS` | :37 | `1` | Dispatcher, watchdog and sweeps in the API process |
| `LEMONSQUEEZY_API_KEY` | :40 | none | Secret; checkout only |
| `LEMONSQUEEZY_STORE_ID` | :41 | none | Checkout only |
| `LEMONSQUEEZY_SIGNING_SECRET` | :42 | none | Secret; webhook signature |
| `CREDIT_PACKS` | :44 | `starter::50000:$5` | `key:variant_id:credits:label`, comma separated |
| `LEMONSQUEEZY_TEST_MODE` | :47 | off | `1` only while testing |
| `TEST_BUYERS` | :50 | empty | User ids that may buy in test mode |
| `AUTH_PROVIDERS` | :53 | empty | `google`, `apple`; only those switched on in Supabase |
| `GOOGLE_CLIENT_ID` | :57 | empty | Public OAuth client id |
| `STEP_CHOICES` | :61 | `12000,30000` | Accepted run lengths; empty allows any from 100 to 60,000 |
| `RUNPOD_TIMEOUT_S` | :65 | `0` | Endpoint execution timeout; 0 means no check |
| `HEALTH_KEY` | :67 | empty | Unlocks `/healthz` detail via `X-Health-Key` |
| `MAX_DAILY_STEPS` | :70 | `1000000` | GPU brake: steps dispatched in 24 h; 0 turns it off |
| `RATE_LIMITS` | :73 | `1` | In-memory limits |
| `DEV_LOGIN` | :74 | off | Development only; `check` refuses it with a real project |

### Worker and renderer environment (names only)

| Env var | Read at | Purpose |
|---|---|---|
| `DISTILL_API_URL` | worker.py:295 | API base URL (or `api_url` in the job input) |
| `DISTILL_SCRATCH` | worker.py:304 | Job scratch folder (the image sets `/tmp/distill`) |
| `DISTILL_CACHE` | worker.py:307 | Render cache; pruned to 10 GB (`worker.py:55`) |
| `DISTILL_RUNNER` | teachers.py:21 | Path to the Rust renderer (the image sets it) |
| `DISTILL_WORKER` | teachers.py:27 | Set to `1` by the worker: turns off library and repo fallbacks |
| `DISTILL_RENDER_TIMEOUT` | teachers.py:28 | Per-render limit in seconds; the worker defaults to half the job limit |
| `DISTILL_RENDER_MEMORY_MB` | teachers.py:29 | Address-space cap for renders (Linux); the worker sets 8192 |
| `DISTILL_KEEP_WORK` | worker.py `finally` | `1` keeps the job folder for debugging |
| `DISTILL_TEACHERS` | teachers.py:24 | Local dashboard teacher folder (default `~/NAM`); not used by the worker |

Test-only: `DISTILL_E2E`, `DISTILL_E2E_TEACHERS`, `DISTILL_E2E_STEPS` (`server/tests/test_m3_e2e.py`),
`TEST_PGDATA` (`server/tests/harness.py:21`), `DISTILL_SCRATCH` (`distill/tests/test_worker.py:205`).

## 7. Tests

- **Server suite**: `server/tests/`, 144 test functions in 11 files, plus parametrized cases. It needs a real
  Postgres: `harness.py` starts one through `pgserver` (`:43-44`) with data in `TEST_PGDATA` or the temp folder.
  Each test gets its own database (`t_<pid>_<rand>`), dropped afterwards. `supabase_shim.sql` supplies the
  Supabase auth schema, and the real migrations are applied. Tokens are signed with a test key.
  - Command, from the repo root: `.venv/bin/python -m pytest -q server`
  - Setup first: `uv pip install --python .venv/bin/python -r server/requirements-dev.txt`
  - Key files: `test_m2_accounts.py` (sign-in, free grant, RLS), `test_m3_runs.py` (uploads, queue, worker
    protocol, watchdog; 44 tests), `test_m4_payments.py` (webhook, refunds), `test_m5_launch.py` (deletion,
    sweeps, health, rate limits, headers), `test_audit_fixes.py`, `test_live.py`, `test_storage_links.py`.
- **End to end with the real worker**: `DISTILL_E2E=1 .venv/bin/python -m pytest server/tests/test_m3_e2e.py -s`
  (about a minute; the test skips without the flag, `test_m3_e2e.py:27`).
- **Worker end to end, no RunPod and no API**: `python -m distill.tests.test_worker` from the repo root
  (docstring and `main` at `distill/tests/test_worker.py:193`). Options: `--teachers a.nam b.nam` (default
  folder `~/Documents/NAM EXAMPLES`, `:28`), `--steps 500`, `--stop-at 200`, `--quick` (checks only), `--keep`.
  It uses `fake_api.py` (`FakeApi`, `:15`) as both API and storage. It needs the Rust renderer, which
  `teachers.ensure_runner` (`teachers.py:42`) builds on first use.
- **Other checks**: `triage/tests/test_qualify.py` exists, and `gain/INDEX.md` names a checker entry point. Neither
  was run for this map (unverified).
- **CI**: only `.github/workflows/worker-image.yml`, which builds the image. No CI job runs the tests.

## 8. Deploy

**API host**: an AWS EC2 instance behind a Cloudflare Tunnel. The IDs, deploy steps and host layout are in `docs/operations.md`.
- One process: `uvicorn server.app:app --port 8780` (`app.py:3`). With `BACKGROUND_LOOPS=1` the dispatcher and
  watchdog run in that process, so run only one such process (`server/README.md:93`).
- Secrets live only in the host's secret store, never in the repo, the browser or the worker image
  (`server/LAUNCH.md:37-39`).
- Supabase: create the project, apply the migrations in order, set the Auth redirect URLs, enable email OTP
  with six digits, configure Google and Apple, and set SMTP (`server/README.md:43-79`). The Apple client
  secret expires every six months (`apple_secret.py`, `server/LAUNCH.md:15-17`).
- Lemon Squeezy: one product per pack, webhook at `/webhooks/lemonsqueezy` (`order_created`, `order_refunded`),
  then `CREDIT_PACKS`. Test mode first (`server/README.md:99-113`).
- Cloudflare in front. The origin must accept Cloudflare traffic only (tunnel, mTLS, or firewall), because
  `client_ip` trusts `CF-Connecting-IP` (`server/LAUNCH.md:30-36`).
- Dependencies: `server/requirements.txt` is compiled from `requirements.in`, with the command in its header.
- Launch checklist: `server/LAUNCH.md`, sections 1 to 4. It was written before launch (it still says the host is
  to be chosen); for the live setup, `docs/operations.md` wins.

**RunPod worker** (`distill/DEPLOY.md`, `Dockerfile`, `.github/workflows/worker-image.yml`).
- `Dockerfile`: pinned PyTorch 2.7.1 CUDA 12.8 base (digest pinned, line 11). It builds the renderer with
  `cargo build --release --locked` (lines 14-24), installs `distill/worker-requirements.txt` and runs `pip check`
  (lines 29-30), copies `distill/` only (line 36), and sets `CMD ["python", "-m", "distill", "worker"]` (line 38).
- **Live setup:** RunPod builds the image from this repo's Dockerfile through its GitHub integration, from `main`
  (`docs/operations.md` §1). The GHCR workflow `.github/workflows/worker-image.yml` is disabled in GitHub
  (state `disabled_manually`); it is kept only as a fallback.
- Endpoint as first planned (`distill/DEPLOY.md:143-144`; the live GPU list is in `docs/operations.md`): 16 GB GPU, execution timeout at least 65 minutes (live: 12,000 s), one job
  per worker, `DISTILL_API_URL` set. On the API side, `MAX_IN_FLIGHT` must not be above the endpoint's max workers (both 10 now),
  and `RUNPOD_TIMEOUT_S` must be at or below the endpoint timeout (`server/LAUNCH.md:22-26`, `config.py:65`).
- Sizing check: the largest default run (30,000 steps, 8 models) has a time limit of about 2,000 s by
  `worker.time_limit` at Standard size. An A2 (plugins) run counts its steps 1.6x (`STEP_COST`, from the GPU
  benchmark), so the same run needs about 56 minutes with the start-up and transfer slack; the API
  refuses runs that don't fit under `RUNPOD_TIMEOUT_S`.

## 9. Gotchas

Verified from source unless marked otherwise.

1. **Train runs in its own process group.** `distill/worker.py` starts it with `start_new_session=True` and
   `_kill_group` SIGKILLs the group afterwards, so teacher renderers never outlive a crashed or timed-out run.
2. **Progress cadence.** The worker posts progress every 1 s (`PROGRESS_EVERY`, `worker.py:50`); `distill/DEPLOY.md` says the same.
3. **`HANDOFF.md` is stale.** It gives `main` at `71ac8b7` (HEAD here is `e5db8e8`) and says `.venv` runs Python
   3.9.6 (line 48); `.venv/bin/python` is 3.12.15 now.
4. **Morph export is effectively unreachable on hosted.** `app.js:317` always sends `mode: "mix"`, so the morph
   blender (`app.js:530`) does not show for new hosted runs. A morph run queued through the raw API would show an
   Export button that posts to `/api/export` (`app.js:866`), which always returns 400 (`routes_runs.py:310-312`).
   Read from code; not checked in a browser (unverified).
5. **CSP forbids inline scripts.** `content_security_policy` (`routes_ops.py:60`) sets `script-src 'self'`. Pages
   avoid inline script by using `hosted-boot.js` and by the injected `<link>` and `<script src>` (`routes_runs.py:52-53`).
   An inline `<script>` added to `index.html`, `monitor.html` or `server/web/*.html` would break silently. None exist today (grep).
6. **Page injection depends on exact markers.** `_page` (`routes_runs.py:60-63`) finds `<script src="/static/app.js">`
   and `<script type="module" src="/static/monitor.js">` by exact text (`:399-400`). If those tags change, `/app` or
   `/monitor` fails with a ValueError. They match today (`index.html:113`, `monitor.html:218`).
7. **Rate limits and the free-grant network brake are per process.** Both are in memory (`ratelimit.py:39`,
   `credits.py:23`) and reset on restart. Several API processes each count separately (`server/LAUNCH.md:95-96`).
8. **The dispatcher lives in the web process.** `Loops` (`routes_runs.py:437`) runs dispatch, the watchdog and the
   sweeps. If the process stalls, nothing dispatches. `/healthz` shows the heartbeat (`ops.py:223-243`).
9. **Duplicate redaction.** `runs.redact` (`runs.py:332`) and `worker.redact` (`worker.py:274`) use slightly different
   regexes (`runs.py:46` also excludes backslashes). Keep them in step.
10. **A late `/worker/done` is refused.** Once the watchdog has failed or finished a run, its worker posts get 403
    from `worker_run` (`runs.py:426-435`, `routes_runs.py:335-339`). That is the intended guard against double
    settlement, but worker logs will show it.
11. **Only two run lengths are accepted by default.** `STEP_CHOICES` defaults to `12000,30000` (`config.py:61`) and
    `submit` rejects other lengths (`runs.py:109-111`). Tests set it empty.
12. **Tests are manual.** The server tests need a local Postgres started by `pgserver` (`harness.py:43-44`), and
    no CI job runs them. The only workflow builds the image.
13. **Cab uploads share the teacher and DI machinery.** They are `uploads` rows with `kind='cab'`, counted in the same
    quota. Limits are 4 MB and 3 seconds (`validate.py:36-37`, `check_cab` `:228`).

Not checked: the RunPod SDK's own environment variables (unverified); a live Supabase call through
`SupabaseStorage.upload_url` and `download_url` (both exist, `storage.py:73`, `:82`; unverified); and the code
in `triage/`, `gain/` and `qualification/`, which I surveyed by file name only.
