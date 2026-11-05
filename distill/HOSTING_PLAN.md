# The Amp Distillery: hosting plan

How the local Distill dashboard becomes a public, paid web service. This is the plan to build
against; the numbers marked *(benchmark)* get filled in from the RunPod GPU test.

**Decisions so far:** public launch; users upload their own teachers (no bundled packs); credits
paid through Lemon Squeezy under Abyssal Audio LLC; RunPod Serverless for GPUs; Supabase for
logins, database and file storage; sign-in with Google, Apple or an emailed login link; dark-only
UI in the Graphite Ice style with the chrome Cinzel wordmark.

## 1. The pieces

| Piece | What it does | Service |
|---|---|---|
| Website and app | Landing page, sign-up, the dashboard, the 3D monitor | Static files served by the API host (or a CDN) |
| API server | Logins (checks Supabase tokens), uploads, credits, the run queue, Lemon Squeezy webhooks, progress relay | Python (FastAPI) in one small always-on container, e.g. Fly.io Machines or Render |
| Database | Users, credit ledger, runs, uploads, payments | Supabase Postgres |
| Logins | Google, Apple, email magic links, email verification | Supabase Auth |
| File storage | Uploaded teachers and DIs, finished `.nam` files, reports, rendered-teacher cache | Supabase Storage (private buckets, signed links) |
| GPU workers | One container image: PyTorch CUDA + Rust renderer + `distill`, run per job | RunPod Serverless |
| Payments | Credit-pack checkout (cards, PayPal, Apple Pay, Google Pay) | Lemon Squeezy |
| Email | Login links, "your model is ready" | A transactional sender (Resend or Postmark) plugged into Supabase Auth as custom SMTP; Supabase's built-in mail is rate-limited and for testing only |
| Domain and DNS | New domain, HTTPS | Registrar of choice, DNS on Cloudflare |

The API server is the only thing that talks to RunPod, Lemon Squeezy and the database with
admin rights. The browser only ever talks to the API server and to Supabase Auth.

## 2. Logins

- **Methods:** Continue with Google, Continue with Apple, Email me a login link. No passwords.
- **Supabase Auth** handles all three and issues a session token (JWT). The API server verifies
  that token on every request; it never stores passwords or provider secrets in our tables.
- **Email must be verified** before the free credit grant is paid. Google and Apple count as
  verified; magic-link users are verified by clicking the link.
- **Sign in with Apple, setup:**
  1. Apple Developer Program membership (paid yearly; use Abyssal Audio LLC's if it has one).
  2. In the developer console: a **Services ID** (this is the Supabase "Client ID"), with the
     website domain and the return URL `https://<project>.supabase.co/auth/v1/callback`
     (or our own auth domain if we put one in front).
  3. A **Sign in with Apple key** (`.p8` file, Key ID, Team ID). From it we generate the client
     secret Supabase asks for.
  4. **The client secret expires every 6 months.** If it lapses, Apple sign-in fails for
     everyone. Rotate it on a schedule (script plus calendar reminder, set the day we launch).
  5. **Hide My Email:** Apple users may give us a private relay address
     (`…@privaterelay.appleid.com`). To deliver login links and receipts to those, register our
     sending domain and From address in Apple's "Sign in with Apple for Email Communication"
     settings, with SPF/DKIM set up for the sender.
  6. Use Apple's official button artwork and wording; their guidelines require it.
- **Accounts with the same email** from different methods are linked by Supabase when the email
  is verified on both, so a person doesn't end up with two balances. Relay addresses won't match
  a Google email; that's expected and fine.

## 3. Database tables

All money-like numbers are integers (credits). Every table has `created_at`.

| Table | Key columns | Notes |
|---|---|---|
| `profiles` | `user_id` (= Supabase auth user), `display_name`, `tier` (`free` / `paid`), `free_grant_given` | One row per user, created on first login |
| `credit_ledger` | `id`, `user_id`, `amount` (+/−), `kind` (`free_grant`, `purchase`, `hold`, `release`, `charge`, `refund`, `admin`), `run_id`, `payment_id`, `idempotency_key` (unique) | Append-only. **Balance = sum of `amount`.** Never update or delete rows |
| `runs` | `id`, `user_id`, `name`, `status` (`queued`, `starting`, `training`, `exporting`, `done`, `failed`, `cancelled`), `priority`, `recipe` (JSON), `steps`, `teacher_count`, `credits_held`, `runpod_job_id`, `queued_at`, `started_at`, `finished_at`, `error`, `best_esr`, `output_path` | Also the queue (section 5) |
| `uploads` | `id`, `user_id`, `kind` (`teacher`, `di`), `sha256`, `size`, `storage_path`, `validated`, `delete_after` | Teachers are deleted after their run; DIs too |
| `payments` | `id`, `provider` (`lemonsqueezy`), `provider_event_id` (unique), `order_id`, `user_id`, `product`, `credits`, `status`, `raw` (JSON) | Every webhook event stored once |
| `render_cache` | `key` (hash of model + input + width + gain), `storage_path`, `bytes`, `last_used_at`, `hits` | Shared across users; holds rendered audio only, never the uploaded `.nam` |

**Access rules (Postgres row-level security):** a signed-in user can read their own `profiles`,
`credit_ledger`, `runs` and `uploads` rows and nothing else. All writes go through the API
server using the service key. `payments` and `render_cache` are never readable from the browser.

## 4. Credits

- **Price list (draft):** 1 credit per training step; 1,000 credits per teacher; Standard, Lite
  and Feather cost the same. New verified accounts get **34,000** once. First pack: **$5 = 50,000**.
- **Submitting a run** (one database transaction, with the user's rows locked so two tabs can't
  overspend): check the balance covers `steps + 1000 × teachers`, write a `hold` for that amount
  (negative), create the `runs` row.
- **When it finishes:** write `release` (+hold) and `charge` (−actual). Actual = steps really
  trained + teachers. So stopping early refunds unused steps.
- **When it fails or is cancelled before training starts:** `release` the full hold, no charge.
  A failure caused by a bad upload still refunds (we validated it, so it's on us).
- **Purchases:** a verified Lemon Squeezy webhook writes one `purchase` row, keyed by the event
  id, so a replayed webhook can't add credits twice.
- **Admin adjustments** (goodwill, fixing mistakes) are `admin` rows with a note; nothing is ever
  edited in place.

## 5. The run queue

- **The `runs` table is the queue.** `status = queued` rows are waiting. Order: `priority`
  (paid users first), then `queued_at`.
- **Per-user limits:** 1 running and 2 queued. A third submit is refused with a clear message.
- **Global limit:** at most *workers × jobs per GPU* runs in flight, where jobs per GPU comes from
  the `--parallel` benchmark *(benchmark)*. Free-credit runs may use at most a set share of that
  (start: 4 of 10 workers).
- **Dispatcher:** a loop in the API server (every few seconds, guarded by a database lock so two
  API instances can't double-dispatch) takes the next eligible queued run, marks it `starting`,
  and submits it to the RunPod endpoint with a one-time job token. RunPod's own queue is a safety
  net, not the source of truth.
- **Queue position and wait estimate** for the waiting screen: position among eligible queued
  runs, and `position × average run time ÷ runs in flight`.
- **Cancel:** a queued run is cancelled in the database and refunded at once; a running one is
  told to stop and keeps its best model (same as today's "Stop and keep best").
- **Watchdog:** a run with no progress for N minutes, or past a hard time limit, is cancelled on
  RunPod, marked `failed` and refunded. Prevents a stuck GPU from billing forever.

## 6. GPU worker

- **Image:** the existing `Dockerfile` (PyTorch CUDA 12.8 + prebuilt renderer, no teacher models),
  plus a RunPod handler entry point. RunPod builds it straight from this repo's Dockerfile (its
  GitHub integration), so GitHub Actions isn't needed.
- **One job:** download the teachers (and DI, if any) by signed URLs → look up each teacher in
  `render_cache`, render only misses and upload them → train → export and verify the `.nam`
  against the renderer (as today) → upload `.nam`, `report.json`, preview WAVs → report done.
- **Progress:** the worker posts throttled progress and monitor snapshots to the API with its job
  token (about every 50 steps, as today); the API stores the latest and the browser polls the API
  exactly as the dashboard polls today. Snapshot history is kept compressed in storage for 30 days.
- **Several jobs per GPU:** RunPod's handler can run more than one job per worker (its
  concurrency setting). Set it from the benchmark *(benchmark)*, with CPU threads split per job as
  `bench --parallel` does (`OMP_NUM_THREADS`, `DISTILL_RENDER_WORKERS`).
- **Untrusted input:** every uploaded `.nam` is parsed and checked in the API before a run is
  accepted (size cap, JSON shape, supported architecture, sample rate), and the renderer runs
  with a time and memory limit in the worker.
- **GPU types:** tick several 16–24 GB types (A4000, RTX 4000 Ada, L4) so RunPod can find
  capacity. Changing GPU type is an endpoint setting, not a code change.

## 7. Files and retention

| Bucket | Contents | Kept |
|---|---|---|
| `uploads` (private) | Teacher `.nam` files, custom DIs | Deleted when the run ends |
| `outputs` (private) | Finished `.nam`, report, preview WAVs, snapshot history | 30 days, then deleted |
| `render-cache` (private) | Rendered teacher audio, by hash | Least-recently-used first when over a size budget |

Downloads use short-lived signed links. Expected volume: a few MB per run, so 1,000 runs a month
is single-digit GB.

## 8. Payments

- **Lemon Squeezy products:** one per credit pack. Checkout opens with the user's id in
  `checkout_data[custom]`, which comes back in the webhook.
- **Webhook** (`order_created`, `order_refunded`): verify the `X-Signature` HMAC with the
  signing secret, store the event in `payments` (unique event id), then write the ledger row.
  A refund writes a negative `admin` row (the balance can go negative; a negative balance blocks
  new runs).
- **Apple Pay and Google Pay** come with Lemon Squeezy's checkout (Apple Pay in Safari, Google Pay
  in Chrome; cards and PayPal everywhere). Nothing extra to build.
- **Provider adapter:** all Lemon Squeezy code sits behind one small module, because Lemon Squeezy
  is moving sellers to Stripe Managed Payments. Switching later means one new adapter.
- **Not now:** subscriptions (later: monthly credit refills and queue priority, same ledger), and
  any iOS app (Apple would require in-app purchase for credits there).

## 9. Frontend changes

- **New:** landing page, sign-up, first-login welcome (mockups done), queue and waiting screens
  (mockups done), credits pill and buy-credits page.
- **Changed:** the dashboard library becomes "your uploads" (drag and drop), the train button
  shows the credit cost before submitting, run lists come from the API, every API call sends the
  session token.
- **Unchanged:** the blend builder, run detail, A/B players and the 3D monitor (its polling is
  already throttled and works the same against the API).
- The local single-user dashboard keeps working for development (`python -m distill dashboard`).

## 10. Abuse, safety and legal

- One free grant per verified account; normalise Gmail-style addresses (dots, `+tags`) when
  checking for repeats. Add a bot check (Cloudflare Turnstile) on sign-up if farming starts.
- Rate limits on sign-up, uploads and submits per account and per IP.
- Terms of Service: users must own or have rights to what they upload; we may remove content and
  close accounts. Privacy policy covering emails, uploads and retention. Refund policy for credits.
- Secrets (Supabase service key, RunPod key, Lemon Squeezy signing secret, Apple key) live only in
  the API host's secret store, never in the repo or the browser.

## 11. Running costs and controls

| Item | Cost |
|---|---|
| GPU time | Pay per second while training only; about *(benchmark)* per Normal run |
| Supabase | Free tier to build; Pro plan at launch (daily backups) |
| API host | A small container, a few dollars to ~$20 a month |
| Email sender | Free tier at first |
| Apple Developer Program | Yearly fee |
| Domain | Yearly fee (.ai costs more and often needs two years) |

Controls: RunPod max-workers cap and spend alert; the watchdog; no run starts without its credits
held; error tracking (e.g. Sentry) on the API and worker; an alert if the dispatcher stops.

## 12. Build order

| Milestone | Delivers | Done when |
|---|---|---|
| **M0 Benchmark** | GPU speed, render time, runs per GPU, CUDA vs MPS check | Table in hand; pricing and jobs-per-GPU set |
| **M1 Worker** | RunPod Serverless endpoint running a job from a JSON request, uploading results | A test job submitted by script returns a valid `.nam` |
| **M2 Accounts** | Supabase project, tables and access rules, API skeleton, Google + Apple + email login, free grant | A new user signs in all three ways and sees 34,000 credits |
| **M3 Runs** | Uploads with validation, submit with hold, queue and dispatcher, progress relay, waiting screens, downloads, refunds | Two test users queue runs; positions, cancel and refund all work |
| **M4 Payments** | Lemon Squeezy products, checkout, webhook, ledger entries, buy-credits page | A test purchase adds credits exactly once, a refund removes them |
| **M5 Launch prep** | Landing page, Terms/Privacy, rate limits, monitoring, Apple secret rotation reminder, domain and email setup | Launch checklist below all ticked |

## 13. Launch checklist

- [ ] RunPod endpoint: max workers set (e.g. 10, with balance to match); several GPU types ticked;
      endpoint used in the last 3 days (RunPod lowers idle endpoints' worker limit)
- [ ] Spend alert on RunPod; error alerts on API and worker
- [ ] Supabase on Pro with backups; access rules tested with a second account
- [ ] Apple: Services ID, key, secret expiry date in the calendar, relay email domain registered
- [ ] Email sender domain verified (SPF/DKIM); login link reaches Gmail, iCloud and Outlook inboxes
- [ ] Lemon Squeezy: live mode, webhook secret set, test purchase and refund done
- [ ] Terms, Privacy and refund policy published and linked from sign-up
- [ ] A full run from sign-up to download on a phone and a desktop

## 14. Open questions

- Pricing after the benchmark: is $5 / 50,000 right, and what's the bigger pack?
- Does Abyssal Audio LLC already have an Apple Developer account?
- Which domain?
- Has Lemon Squeezy sent a Stripe Managed Payments migration notice?
