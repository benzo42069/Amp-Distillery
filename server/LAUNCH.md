# Launch checklist

What has to be true before ampdistillery.com takes real money. The code for all of it is built and
tested locally (`server/tests`). Every box below needs a cloud account, a real device or a person's
judgement, so none of them can be ticked from this repo. Work top to bottom; each section links to
the setup steps.

## 1. Accounts and keys (you)

- [ ] **Supabase project** on the Pro plan with daily backups. Run the migrations in
      `supabase/migrations/` in order. Setup: `server/README.md`, "Set up Supabase".
- [ ] **Restore a backup once** into a scratch project and sign in there, to prove backups work.
- [ ] **Sign-in providers:** Google, Apple, and email (link and 6-digit code). Add the redirect URLs for
      `https://ampdistillery.com`, `https://www.ampdistillery.com` and local dev.
- [ ] **Apple client secret:** generate it with `.venv/bin/python -m server.apple_secret …`, paste it
      into Supabase, and **put a calendar reminder one week before the expiry date it prints**. It lasts
      at most 6 months, and Apple sign-in stops working the day it expires. Also register the relay
      email domain with Apple so mail reaches users who hide their address.
- [ ] **Email sender:** the domain is verified (SPF, DKIM, DMARC). A login link and a code both reach
      Gmail, iCloud and Outlook inboxes, not spam.
- [ ] **support@ampdistillery.com** receives mail. The Terms, Privacy and Refunds pages all point to it.
- [ ] **RunPod Serverless endpoint** running the worker image (`Dockerfile`):
      - max workers set (e.g. 10) and `MAX_IN_FLIGHT` set to match;
      - several GPU types ticked, so a sold-out type doesn't stop the queue;
      - execution timeout at least 65 minutes (above the longest run's hard limit, `time_limit`
        in `distill/worker.py`, so A2 runs of 30,000 steps with 8 teachers fit), and
        `RUNPOD_TIMEOUT_S` on the API at or below the endpoint's timeout (both 12000 now);
      - account balance to match, and a **spend alert**.
- [ ] **Lemon Squeezy:** store approved, one product per pack, the webhook pointed at
      `/webhooks/lemonsqueezy` with `order_created` and `order_refunded`, `CREDIT_PACKS` filled in.
      Setup: `server/README.md`, "Set up Lemon Squeezy".
- [ ] **DNS through Cloudflare**, proxied, with HTTPS forced. Rate limits key on `CF-Connecting-IP`,
      which anyone can send, so **the API host must accept traffic from Cloudflare only**. Do one of
      these:
      - a Cloudflare Tunnel (`cloudflared`), with no public port on the host (simplest);
      - Authenticated Origin Pulls (mTLS), with the host requiring Cloudflare's client certificate;
      - a firewall allowing only Cloudflare's published IP ranges (cloudflare.com/ips).
      Check by calling the host's own address directly: it must refuse.
- [ ] **Secrets only in the API host's secret store.** That covers the service key, RunPod key,
      Lemon Squeezy key and signing secret, and the link secret. None of them go in the repo, the
      browser or the worker image.

## 2. Check it works on the real services

- [ ] **RLS:** with the anon key you read nothing; a signed-in user reads only their own rows; a
      second account can't see the first account's uploads, runs or credits.
- [ ] **One full run from sign-up to download,** on a phone and on a desktop: sign up, get 34,000
      credits, upload two models and a DI, train a Quick blend, watch it, download the `.nam`.
- [ ] **Stop and failure:** stop a run early and check that the unused steps come back. Kill a run's
      worker in the RunPod console and check that the watchdog fails it within 10 minutes and returns the
      credits.
- [ ] **Lemon Squeezy test mode** (`LEMONSQUEEZY_TEST_MODE=1`):
      - buy a pack and check the credits arrive once;
      - resend the webhook from the dashboard and check that nothing changes;
      - do a partial refund, then a full refund, and check that the right amounts come off.
      Then switch to **live mode** and remove `LEMONSQUEEZY_TEST_MODE`.
- [ ] **Account deletion end to end:** delete a test account from `/account.html`, then check:
      - the user is gone from Supabase Auth;
      - its files are gone from both storage buckets;
      - its ledger rows remain, with no user attached.
- [ ] **`/healthz` returns 200** in production. It returns 503 when the database is unreachable or the
      dispatcher hasn't looped for 2 minutes.

## 3. Monitoring (you, once the host is chosen)

- [ ] **Uptime check on `/healthz`** every minute (Better Stack, UptimeRobot or the host's own), alerting
      by email or phone.
- [ ] **Log alerts on `ALERT`:** every line the API prints that needs a person starts with `ALERT`. That
      covers a payment that couldn't be applied, a failed storage delete (queued for the hourly retry), and a
      failed retention sweep. Point a log alert at that word.
- [ ] RunPod spend alert (above) and a weekly look at the RunPod bill against credits sold.

## 4. Words (you, ideally with a lawyer)

- [ ] **Read the Terms, Privacy and Refunds pages** (`server/web/*.html`). They are drafts written from
      how the service actually works. Check them against:
      - where you and your customers are;
      - Lemon Squeezy's own terms as merchant of record;
      - the 14-day refund window you're willing to honour;
      - the minimum age;
      - whether you want a governing-law clause.
- [ ] Update "Last updated" on any page you change.
- [ ] The sign-up form links to both pages (it does: "By signing in you agree to…").

## Built in M5 (for reference)

| What | Where |
|---|---|
| Account page with delete (refused while a run is training) | `web/account.html`, `ops.py`, `routes_ops.py` |
| Run outputs deleted 30 days after the run ends; unfinished uploads cleaned after a day | `ops.py` sweeps, run hourly by the dispatcher loop |
| Rate limits per IP (all of `/api`, `/worker`, `/webhooks`) and per user (uploads, training, checkout, account deletion) | `ratelimit.py` |
| Security headers on every response; `no-store` on the API | `routes_ops.py` |
| `/healthz` with database, dispatcher heartbeat, queue and quiet-run counts | `ops.py` |
| Apple client secret generator | `apple_secret.py` |
| Terms, Privacy and Refunds drafts | `web/terms.html`, `web/privacy.html`, `web/refunds.html` |

Rate limits are kept in memory, so with several API processes each one counts separately. Cloudflare's
own rate limiting is the backstop.
