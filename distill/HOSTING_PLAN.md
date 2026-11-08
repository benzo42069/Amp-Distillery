# The Amp Distillery: hosting plan

How the local Distill dashboard becomes a public, paid web service. This is the plan to build
against. The GPU numbers come from the benchmarks of 2026-11-06 (section 17).

**Decisions so far:** public launch; users upload their own teachers (no bundled packs); credits
paid through Lemon Squeezy under Abyssal Audio LLC; RunPod Serverless for GPUs; Supabase for
logins, database and file storage; sign-in with Google, Apple or an emailed login link; dark-only
UI in the Graphite Ice style with the chrome Cinzel wordmark.

**Launch scope is kept small on purpose** (one developer): one API instance, one job per GPU
worker, first-come-first-served queue, no shared render cache. Section 15 lists what comes later.

## 1. The pieces

| Piece | What it does | Service |
|---|---|---|
| Website and app | Landing page, sign-up, the dashboard, the 3D monitor | Static files served by the API host (or a CDN) |
| API server | Logins (checks Supabase tokens), uploads, credits, the run queue, Lemon Squeezy checkout and webhooks, progress relay, hands out signed file links to workers | Python (FastAPI), **one** small always-on container, e.g. Fly.io Machines or Render |
| Database | Users, credit ledger, runs, uploads, payments | Supabase Postgres |
| Logins | Google, Apple, email login link or 6-digit code | Supabase Auth |
| File storage | Uploaded teachers and DIs, finished `.nam` files, reports, previews | Supabase Storage (private buckets, signed links) |
| GPU workers | One container image: PyTorch CUDA + Rust renderer + `distill` + RunPod handler, one job at a time | RunPod Serverless |
| Payments | Credit-pack checkout (cards, PayPal, Apple Pay, Google Pay) | Lemon Squeezy |
| Email | Login links and codes, "your model is ready" | A transactional sender (Resend or Postmark) plugged into Supabase Auth as custom SMTP; Supabase's built-in mail is rate-limited and for testing only |
| Domain and DNS | New domain, HTTPS | Registrar of choice, DNS on Cloudflare |

The API server is the only thing that holds the Supabase service key, the RunPod key and the
Lemon Squeezy secrets. The browser talks only to the API server and Supabase Auth. **GPU workers
hold no database or storage keys** (section 6).

## 2. Logins

- **Methods:** Continue with Google, Continue with Apple, Email me a login link. No passwords.
- **Email login sends a link and a 6-digit code.** Work mail scanners (e.g. Outlook Safe Links)
  often open links before the person does and use them up; the code still works.
- **Supabase Auth** handles all three and issues a session token (JWT). The API server verifies
  it on every request (with Supabase's published signing keys if the project uses them, see
  section 14); it never stores passwords or provider secrets in our tables.
- **Email must be verified** before the free credit grant is paid. Google and Apple count as
  verified; email users are verified by using the link or code.
- **Sign in with Apple, setup:**
  1. Apple Developer Program membership (paid yearly). **Abyssal Audio LLC already has one and a
     D-U-N-S number**; the account details are needed before M2.
  2. In the developer console: a **Services ID** (this is the Supabase "Client ID"), with the
     website domain and the return URL `https://<project>.supabase.co/auth/v1/callback`
     (or our own auth domain if we put one in front).
  3. A **Sign in with Apple key** (`.p8` file, Key ID, Team ID). From it we generate the client
     secret Supabase asks for.
  4. **The client secret expires every 6 months.** If it lapses, Apple sign-in fails for
     everyone. Rotate it on a schedule (script plus calendar reminder, set the day we launch).
  5. **Hide My Email:** Apple users may give us a private relay address
     (`…@privaterelay.appleid.com`). To deliver login mail and receipts to those, register our
     sending domain and From address in Apple's "Sign in with Apple for Email Communication"
     settings, with SPF/DKIM set up for the sender.
  6. Use Apple's official button artwork and wording; their guidelines require it.
- **Accounts with the same email** from different methods are linked by Supabase when the email
  is verified on both, so a person doesn't end up with two balances (confirm the project setting,
  section 14). Relay addresses won't match a Google email; that's expected and fine.
- **Account deletion:** a "Delete my account" button removes uploads, outputs and the profile;
  ledger and payment rows are kept with the user id anonymised (needed for accounting).

## 3. Database tables

All money-like numbers are integers (credits). Every table has `created_at`.

| Table | Key columns | Notes |
|---|---|---|
| `profiles` | `user_id` (= Supabase auth user), `display_name`, `free_grant_given`, `storage_bytes` | One row per user, created on first login. **Locked for every balance change** (section 4) |
| `credit_ledger` | `id`, `user_id`, `amount` (+/−), `kind` (`free_grant`, `purchase`, `hold`, `release`, `charge`, `refund`, `admin`), `run_id`, `payment_id`, `idempotency_key` (unique, required), `note` | Append-only. **Balance = sum of `amount`.** Never update or delete rows |
| `runs` | `id`, `user_id`, `name`, `status`, `recipe` (JSON, validated), `steps`, `teacher_count`, `credits_held`, `steps_done`, `runpod_job_id`, `job_token_hash`, `stop_requested`, `queued_at`, `started_at`, `last_progress_at`, `finished_at`, `error`, `best_esr`, `output_path` | Also the queue (section 5) |
| `run_snapshots` | `run_id`, `seq`, `data` (JSON) | Monitor data: the target plus a rolling last 80 snapshots per run. Deleted when the run ends |
| `uploads` | `id`, `user_id`, `kind` (`teacher`, `di`), `name`, `sha256`, `size`, `storage_path`, `validated`, `duration_s` (DIs) | The user's library; kept until they delete it (section 7) |
| `payments` | `id`, `provider` (`lemonsqueezy`), `event_key` (unique), `order_id`, `user_id`, `product`, `credits`, `status`, `raw` (JSON) | Every webhook event stored once |

**Access rules (row-level security):** Supabase publishes every table in the `public` schema
through its automatic REST API, reachable with the public anon key. So **RLS is turned on for
every table**. A signed-in user gets read-only policies on their own `profiles`,
`credit_ledger`, `runs`, `run_snapshots` and `uploads` rows. `payments` has RLS on and **no
policies** (nothing can read it from the browser). All writes go through the API server with the
service key. Tested with the anon key, a signed-in user and a second account before launch.

## 4. Credits

- **Price list:** 1 credit per training step; 1,000 credits per teacher; Standard, Lite and
  Feather cost the same. New verified accounts get **34,000** once. First pack: **$5 = 50,000**.
  Kept as is after the benchmark, so GPU stays about 5% of the price (section 11).
- **A2 (plugins) runs** (`student: "a2"`, the default size, A2-Lite and A2-Full trained together, 2026-11-08) cost the
  same credits as any other run. GPU benchmark (2026-11-08, RTX A6000, 3,000 steps, the 4000 Ada
  and A4000 were sold out): Standard 20.9 steps/s, `a2` 16.6 (1.26x the time), `a2-full` 20.5
  (1.02x), `a2-lite` 20.7 (1.01x); an 8-teacher `a2` run ran at 16.2 with no memory trouble. (On a
  CPU `a2` is 1.6x.) The A6000 (48 GB) isn't in the live pool and the pool's A4000/A4500 aren't
  measured; a slower, compute-bound card could approach the CPU ratio. So the worker and the
  watchdog allow `a2` 1.6x and the single sizes 1.2x
  (`STEP_COST` in `distill/worker.py`; the time limit below multiplies the `steps ÷ 28` part by
  it). GPU stays at roughly 6% of an A2 run's price. Note the A6000 ran Standard at 20.9 steps/s,
  slower than the 4000 Ada's 28; the limit's 1.5x factor covers that (28 ÷ 20.9 = 1.34). Benchmark
  an A4000 or A4500 when one is free.
- **The locking rule:** every change to a user's balance starts with
  `SELECT … FROM profiles WHERE user_id = $1 FOR UPDATE` in the same transaction. That serialises
  one user's balance changes, so two tabs can't both pass the balance check.
- **Every ledger row has a fixed idempotency key**, so retries and races can't double-count:
  `grant:{user}`, `purchase:{event_key}`, `run:{id}:hold`, `run:{id}:release`, `run:{id}:charge`,
  `refund:{event_key}`. A duplicate insert fails on the unique key and is treated as "already done".
- **Status changes are conditional:** `UPDATE runs SET status = 'done' … WHERE id = $1 AND status
  IN ('training', 'exporting') RETURNING id`. Ledger rows are written only if that update
  returned a row, in the same transaction. So a late "done" from a worker after the watchdog
  already failed the run changes nothing, and vice versa.
- **Submitting a run:** lock the profile, check balance ≥ `steps + 1000 × teachers`, write the
  `hold` (negative), create the `runs` row as `queued`. One transaction.
- **Finishing:** write `release` (+hold) and `charge` (−actual), actual = steps really trained +
  1,000 × teachers. Stopping early refunds unused steps.

### Run states and what they cost

| From → to | Caused by | Credits |
|---|---|---|
| `queued` → `cancelled` | User cancels | Full release |
| `queued` → `starting` | Dispatcher picks it | Nothing yet |
| `starting` → `queued` | Stuck in `starting` with no RunPod job id for 2 minutes (API crashed mid-dispatch) | Nothing; resubmitted |
| `starting` → `failed` | RunPod rejects it, or stuck in `starting` for 15 minutes | Full release |
| `starting`/`training` → `training` | Worker reports progress | Nothing |
| `training` → `done` | Finished, or stopped by the user and best model exported | Release + charge for steps done |
| `training` → `failed` | Crash, bad upload found late, worker lost or preempted, watchdog timeout | **Full release** (we validated it, so it's on us) |
| `exporting` → `failed` | Export check in `_verify` fails after training | **Full release**, logged for us to fix |

Any run that ends `failed` emails the user with a plain reason. Automatic retry on a lost worker
is a later addition; at launch the user just resubmits for free.

- **Purchases:** a verified webhook writes one `purchase` row (key `purchase:{event_key}`).
- **Admin adjustments** (goodwill, fixing mistakes) are `admin` rows with a note; nothing is
  ever edited in place.

## 5. The run queue

- **The `runs` table is the queue.** `status = queued` rows are waiting, first come first served
  by `queued_at`.
- **Per-user limits:** 1 running and 2 queued. A third submit is refused with a clear message.
- **Global limit:** at most *max workers* runs in flight (one job per worker at launch).
- **Dispatcher:** a loop in the single API instance, every few seconds. It picks the next run with
  `SELECT … WHERE status = 'queued' … ORDER BY queued_at FOR UPDATE SKIP LOCKED LIMIT 1`, marks it
  `starting`, makes a one-time job token (stores only its hash), and submits to RunPod with the
  run id and token, and nothing else. RunPod's own queue is a safety net, not the source of truth.
- **Queue position and wait estimate** for the waiting screen: position among queued runs, and
  `position × average run time ÷ runs in flight`.
- **Cancel:**
  - queued: cancelled in the database and released at once;
  - running: the API sets `stop_requested`; the worker sees it in the reply to its next progress
    post and creates the `STOP` file `train.py` already watches (checked every 25 steps). The run
    ends normally and keeps its best model, same as "Stop and keep best" today. **Never cancel the
    RunPod job to stop a run**: that kills it and loses the best model. RunPod cancel is only for
    the watchdog.
- **Watchdog:** a run with no progress post for 10 minutes, or past its hard time limit, is
  cancelled on RunPod, marked `failed` (conditional update) and released.
- **Time limits line up:** steps are capped at 100–60,000. At the measured ~28 steps/s, 60,000
  steps train in about 36 minutes, plus about 22 s of render per teacher (~3 minutes for 8). The
  hard time limit per run is `1.5 × (steps ÷ 28 + 25 s × teachers + 60 s)`, so the longest run
  (60,000 steps, 8 teachers) gets about 60 minutes. `RUNPOD_TIMEOUT_S` on the API and the live
  endpoint's own execution timeout are both 12,000 s (seen 2026-11-08), well above any offered run,
  so the worker's time limit, not RunPod, ends an over-long run. If a much slower GPU type is ticked,
  lower the 28 to its speed first. An A2 (plugins) run's limit counts its steps 1.6x (above), and
  the API refuses a run whose limit plus 6.5 minutes of slack (start-up grace and file transfer)
  passes `RUNPOD_TIMEOUT_S`. Every run the dashboard offers fits: the longest, `a2` at 30,000
  steps with 8 teachers, needs about 56 minutes. (Before the GPU benchmark, the 2x guess needed
  67 minutes and a 75-minute timeout; that change was not needed in the end.) Only runs over the
  dashboard's 30,000 steps (API only) can still be refused: A2 runs, and Standard runs of 60,000
  steps with 8 teachers (about 67 minutes with slack).
- **Deploy order for the A2 sizes:** a worker image from before them doesn't refuse `a2`. Its
  `validate.py` swaps an unknown size for Standard, so it would train an A2 run as Standard and
  time it as one. RunPod moves workers to a new build gradually, and the API deploy is a separate
  step, so follow the order in `docs/operations.md` §2: the worker build active and old workers
  gone first, then the API. As a backstop, the API refuses to deliver
  a model whose `report.json` names a different size than the run ordered (`_wrong_size` in
  `server/runs.py`); that run fails and its credits are returned.

## 6. GPU worker

- **Image:** the existing `Dockerfile` (PyTorch CUDA 12.8 + prebuilt renderer, no teacher
  models), plus `pip install runpod` and a handler entry point as the default command (the
  benchmark becomes a separate command). RunPod builds it from this repo's Dockerfile via its
  GitHub integration, so GitHub Actions isn't needed (check the build size limit, section 14).
- **Credentials:** the worker gets only `run_id` and the one-time job token. On start it calls
  `POST /worker/start` with them and gets back the validated recipe and **fresh** signed download
  links (teachers, DI). Links are made at that moment, so they can't expire while the job waits in
  RunPod's queue. Upload links for the outputs come from `POST /worker/uploads` once training
  ends, so they can't expire during a long run either. The token works only for that run and only
  until it ends. The worker never holds the Supabase key. The exact calls are in `DEPLOY.md`
  (*Serverless worker*).
- **One job:** call start → download into a scratch folder → build the recipe from **local paths
  only** → render teachers (cached on the worker's local disk by file hash, so a warm worker skips
  repeats) → train → export and verify the `.nam` against the renderer (as today) → upload `.nam`,
  `report.json`, preview WAVs and `student.pt` → `POST /worker/done`.
- **Progress relay:** a thread in the handler watches the run folder. `train.py` writes
  `progress.json` every 25 steps; the thread posts it (at most every few seconds) plus any new
  monitor snapshots. The API stores `snapshot-target.json` once and keeps a rolling 80 snapshots
  per run (the monitor's `MAX_SNAPSHOTS`), about 2 MB, so the browser polls the API exactly as the
  dashboard polls today. The reply carries `stop_requested`.
- **One job per worker at launch.** Several per GPU needs a subprocess per job (thread settings
  and torch seeds are per process, as `bench --parallel` does) and an async handler. The benchmark
  shows a real but partial gain: 2 at once gives 1.5× the runs per hour, 4 at once 1.9×, which
  roughly halves GPU cost per run. GPU cost is already small next to the price (section 11), so
  this is about serving more users per worker, not margin. It stays after launch.
- **Validation:** one shared validator used by the API on submit and by the worker on start:
  labels, weights, bands, steps range, student choice (moved out of
  `dashboard.start_training`); every path must be an upload id belonging to that user, never a
  file path, and `LIBRARY`/`REPO` fallbacks are disabled in worker mode. Uploaded `.nam` files are
  parsed and checked in the API (size cap 5 MB, JSON shape, supported architecture, sample rate).
  **Custom DIs are capped** at 48 kHz mono, 4 minutes and 50 MB, since DI length drives render and
  evaluation cost. The renderer runs with a time and memory limit.
- **GPU types:** tick several 16–24 GB types (A4000, RTX 4000 Ada, L4) so RunPod can find
  capacity. Changing GPU type is an endpoint setting, not a code change.

## 7. Files and retention

| Bucket | Contents | Kept |
|---|---|---|
| `uploads` (private) | The user's teacher `.nam` files and custom DIs | **Until the user deletes them** or deletes their account. Cap per user: 200 MB (about 40 teachers plus a few DIs) |
| `outputs` (private) | Finished `.nam`, `report.json`, preview WAVs, `student.pt` | 30 days, then deleted (users are told to download) |

The library persists because people reuse the same captures across many blends; making them
re-upload every time would be annoying. The welcome screen and Terms say so ("kept until you
delete them"), replacing the earlier "deleted after your run" wording.

**Sizes, measured from the code:**

- A teacher `.nam` is up to ~5 MB; most are well under 1 MB.
- A rendered teacher (190 s × 48 kHz × 4 bytes) is about 36 MB, so 8 teachers is ~290 MB. These
  stay on the worker's disk only, never in Supabase.
- A mix run's outputs: three ~2.9 MB WAVs plus the `.nam` and report, about 9–10 MB, plus
  `student.pt`.
- A morph run writes 2 WAVs per teacher, up to ~50 MB.
- So 1,000 runs a month is roughly **10–50 GB** in `outputs` at the 30-day mark, plus downloads.
  Supabase Pro includes 100 GB storage and 250 GB egress; past that it's pay-as-you-go. Fine for
  launch; trim previews (shorter or compressed) if it grows.

Downloads use short-lived signed links.

## 8. Payments

- **Lemon Squeezy products:** one per credit pack.
- **Checkout is created by the API**, not by a URL built in the browser: `POST /checkout` calls
  Lemon Squeezy's create-checkout API with the signed-in user's id in custom data and their email
  pre-filled, and returns the checkout URL. So nobody can edit the user id.
- **Webhook** (`order_created`, `order_refunded`): verify the `X-Signature` HMAC with the signing
  secret; store the event in `payments` under a unique `event_key`; then
  - `order_created`: only if the order status is `paid`, write the `purchase` row;
  - `order_refunded`: work out the refunded share of the order, and write a negative `refund` row
    for that share of its credits (handles partial refunds). The balance can go negative; a
    negative balance blocks new runs.
- **`event_key`:** Lemon Squeezy's event id if the payload has one, otherwise
  `{event_name}:{order_id}` (plus the refund amount for refunds). Check which, section 14.
- **Apple Pay and Google Pay** come with Lemon Squeezy's checkout (Apple Pay in Safari, Google Pay
  in Chrome; cards and PayPal everywhere). Nothing extra to build; confirm in a test checkout.
- **Provider adapter:** all Lemon Squeezy code sits behind one small module, because Lemon
  Squeezy is moving sellers to Stripe Managed Payments. Switching later means one new adapter.
- **Not now:** subscriptions (later: monthly credit refills and queue priority, same ledger), and
  any iOS app (Apple would require in-app purchase for credits there).

## 9. Frontend changes

- **New:** landing page, sign-up, first-login welcome (mockups done), queue and waiting screens
  (mockups done), credits pill and buy-credits page, account page with delete.
- **Changed:** the dashboard library becomes "your uploads" (drag and drop, delete, storage used
  of 200 MB), the train button shows the credit cost before submitting, run lists come from the
  API, every API call sends the session token.
- **Exporting more blends from a finished morph run:** the dashboard's export needs `student.pt`
  and the renderer. In the hosted app it runs as a short job on the same RunPod endpoint (it's
  quick), using the `student.pt` kept in `outputs`, and costs a small flat amount of credits
  (not measured yet: time one export on the worker during M1 and set the amount from that).
- **Unchanged:** the blend builder, run detail, A/B players and the 3D monitor (its polling is
  already throttled and works the same against the API).
- The local single-user dashboard keeps working for development (`python -m distill dashboard`).

## 10. Abuse, safety and legal

- One free grant per verified account; normalise Gmail-style addresses (dots, `+tags`) when
  checking for repeats. Add a bot check (Cloudflare Turnstile) on sign-up if farming starts.
- Rate limits on sign-up, login emails, uploads and submits per account and per IP.
- Terms of Service: users must own or have rights to what they upload; we may remove content and
  close accounts. Privacy policy covering emails, uploads and retention. Refund policy for credits.
- Secrets (Supabase service key, RunPod key, Lemon Squeezy API key and signing secret, Apple key)
  live only in the API host's secret store, never in the repo, the browser or the GPU workers.

## 11. Running costs and controls

| Item | Cost |
|---|---|
| GPU time | Pay per second while training only; about **$0.07** per Normal run (12,000 steps, 2 teachers, ~8 minutes at $0.58/hr). That run costs the user 14,000 credits, or $1.40 at the first pack's price, so GPU is about 5% of it before payment fees. Cold starts weren't measured |
| Supabase | Free tier to build (pauses when idle); Pro plan at launch (daily backups, 100 GB storage) |
| API host | A small container, a few dollars to ~$20 a month |
| Email sender | Free tier at first |
| Apple Developer Program | Yearly fee |
| Domain | Yearly fee (.ai costs more and often needs two years) |

Controls: RunPod max-workers cap and spend alert; the watchdog; no run starts without its credits
held; error tracking (e.g. Sentry) on the API and worker; an alert if the dispatcher stops.

## 12. Build order

| Milestone | Delivers | Done when |
|---|---|---|
| **M0 Benchmark** | GPU speed, render time, runs per GPU, CUDA vs MPS check | Table in hand; pricing, step cap and time limits set. **Done 2026-11-06** (section 17). The CUDA vs MPS check was dropped: every export is already verified against the renderer on the worker itself |
| **M0b Paperwork (start day 0, runs alongside)** | Domain bought (ampdistillery.com); point DNS at Cloudflare; collect the existing Apple Developer account details; start Lemon Squeezy store approval (it wants a live site with pricing and terms, so put up a simple landing page early); set up the email sender's domain | All approvals in, or a known date |
| **M1 Worker** | RunPod handler: start call, downloads, train, verify, uploads, progress thread, STOP flag | A test job submitted by script returns a valid `.nam`, and a stop request ends it with the best model. **Worker built and passing locally 2026-11-06** against a fake API (`python -m distill.tests.test_worker`, 4 real captures). Still to do: the same test on a RunPod endpoint once the API from M2/M3 is reachable, and time one export there |
| **M2 Accounts** | Supabase project, tables with RLS, API skeleton, Google + Apple + email (link and code) login, free grant | A new user signs in and sees 34,000 credits; anon key can read nothing. **Built and passing locally 2026-11-06** (`server/`, `supabase/migrations/`), against Postgres 16 with a stand-in for Supabase's auth schema. Still to do: create the Supabase project and providers (`server/README.md`) and repeat the check there |
| **M3 Runs** | Uploads with validation, submit with hold, dispatcher, state table, watchdog, progress relay, waiting screens, downloads | Two test users queue runs; positions, cancel, stop, failure and release all behave per the state table. **Built and passing locally 2026-11-06** (`server/tests/test_m3_runs.py`: every transition, late and replayed worker calls, parallel submits; `test_m3_e2e.py`: the real worker trains 2 real captures through the API). The hosted dashboard is the local one plus `hosted-boot.js`. Morph export is not offered yet |
| **M4 Payments** | Products, API-created checkout, webhook, ledger rows, buy-credits page | A test purchase adds credits exactly once (replayed webhook does nothing); full and partial refunds remove the right amount. **Built and passing locally 2026-11-06** (`server/tests/test_m4_payments.py`, Lemon Squeezy's API faked). Section 14 checked against Lemon Squeezy's docs: webhooks carry no event id (so `{event_name}:{order_id}`), and `order_refunded` fires for partial refunds with a cumulative `refunded_amount` in cents. Still to do: the store, products and webhook, and one real test-mode purchase and refund (`server/README.md`) |
| **M5 Launch prep** | Landing page, Terms/Privacy, rate limits, monitoring, account deletion, Apple secret rotation reminder | Launch checklist below all ticked. **Built and passing locally 2026-11-06** (`server/tests/test_m5_launch.py`): account page and deletion, 30-day output sweep, rate limits, security headers, `/healthz` with a dispatcher heartbeat, Terms/Privacy/Refunds drafts, `python -m server.apple_secret`. The checklist itself is in `server/LAUNCH.md`; every box needs the cloud accounts |

## 13. Launch checklist

- [ ] RunPod endpoint: max workers set (e.g. 10, with balance to match); several GPU types ticked;
      execution timeout above the longest run's hard limit
- [ ] Spend alert on RunPod; error alerts on API and worker
- [ ] Supabase on Pro with backups; **a backup restored once** to a scratch project to prove it works
- [ ] RLS tested with the anon key, a signed-in user and a second account
- [ ] Apple: Services ID, key, secret expiry date in the calendar, relay email domain registered
- [ ] Email sender domain verified (SPF/DKIM); login link and code reach Gmail, iCloud and Outlook
- [ ] Lemon Squeezy: live mode, webhook secret set, test purchase, replay and refund done
- [ ] Terms, Privacy and refund policy published and linked from sign-up
- [ ] Account deletion works end to end
- [ ] A full run from sign-up to download on a phone and a desktop

## 14. Check before building

Claims the plan depends on that should be confirmed against current docs:

- **Lemon Squeezy:** whether webhooks carry a unique event id (else use `{event_name}:{order_id}`);
  the Stripe Managed Payments migration timeline; Apple Pay and Google Pay in checkout; partial
  refund fields in the `order_refunded` payload.
- **RunPod:** default execution timeout and job TTL; how max workers relates to account balance;
  whether idle endpoints still get their worker limit lowered; GitHub build limits for an image of
  about 8 GB.
- **Supabase:** whether new projects sign JWTs with asymmetric keys (verify with the published
  key set); the dispatcher uses row locks (`FOR UPDATE SKIP LOCKED`), which work through the
  transaction pooler on port 6543, whereas advisory locks would not; the direct connection is
  IPv6-only, so the API host must use the pooler unless it has IPv6; automatic identity linking
  for verified emails; the free tier's idle pause and 50 MB file limit (DIs fit under it).

## 15. Later, not at launch

- Several jobs per GPU (subprocess per job, async handler): about 1.9× runs per hour at 4 per GPU.
- Queue priority for paid users or subscribers; a cap on the share of workers free credits can use.
- More than one API instance. `SKIP LOCKED` stops two instances taking the same run, but the in-flight cap and the one-run-per-user rule are checked without a shared lock, so either run the dispatcher in one instance only or lock a single row (for example a `dispatcher` row) around each dispatch first.
- A shared render cache across workers, only if local-disk hits prove too rare.
- Automatic retry of runs lost to a preempted worker.
- Subscriptions; monthly credit refills.

## 16. Open questions

Settled: library cap is 200 MB per user; Abyssal Audio LLC has a D-U-N-S number and an Apple
Developer account (details to come before deploy); the domain is ampdistillery.com; pricing
stays at $5 / 50,000 credits with a 34,000 free grant.

- What's the bigger pack?
- Has Lemon Squeezy sent a Stripe Managed Payments migration notice?

## 17. Benchmark results (2026-11-06)

`python -m distill bench --parallel 1 2 4` on a RunPod Pod: 1× RTX 4000 Ada (20 GB), PyTorch
2.8.0 + CUDA 12.8, code from `main` at 9bd73e5. It used the Standard student on two synthetic
teachers and the built-in 190 s DI. Costs in the tables assume Serverless 16 GB Flex at $0.58/hr;
the Pod itself cost $0.29/hr.

| run | steps/s | render | train | total | cost | best val ESR |
|---|---|---|---|---|---|---|
| Quick (2,000 steps) | 27.8 | 44 s | 72 s | 116 s | $0.019 | 0.00004 |
| Normal (12,000 steps) | 28.8 | 43 s | 417 s | 461 s | $0.074 | 0.00000 |

| runs at once (2,000 steps each) | wall time | steps/s each | runs/hour | vs one | cost/run |
|---|---|---|---|---|---|
| 1 | 119 s | 27.8 | 30.3 | 1.0× | $0.019 |
| 2 | 154 s | 19.0 | 46.9 | 1.5× | $0.012 |
| 4 | 244 s | 10.3 | 58.9 | 1.9× | $0.010 |

Synthetic teachers converge easily, so the ESR above says little about quality. For that, the
same benchmark ran on the Mac (Apple GPU) with **4 real captures** blended equally: Peavey 5150 +
TS9, Ampeg SVT, ENGL Fireball 100 and REVV Generator 120. Alignment flipped the SVT and REVV
polarity automatically.

| run | steps/s | render (4 teachers) | train | total | best val ESR |
|---|---|---|---|---|---|
| Quick (2,000 steps) | 7.1 | 13 s | 281 s | 295 s | 0.074 |
| Normal (12,000 steps) | 7.0 | 10 s | 1,704 s | 1,714 s | 0.032 |

The Normal blend passed the renderer check and sounded right on listening. ESR was still falling
slowly at 12,000 steps; Quick is clearly rougher. The Mac trains about 4× slower than the RTX
4000 Ada but renders much faster (10 s for 4 teachers against 43 s for 2), so rendering is
CPU-bound and the RunPod worker's CPU is the slow part. The 22 s per teacher used for time
limits is therefore a safe upper estimate.

Not covered yet: Lite and Feather students; more than 4 teachers; the A4000 and L4; Serverless
cold-start time.
