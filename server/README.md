> **Legacy server.** The online service has been retired and its sign-in page removed.
> For a clone or fork, use the [local dashboard](../README.md#quick-start-local-no-accounts).
> The deployment notes below describe the former service.

# The Amp Distillery: API server

This is the hosted service from `distill/HOSTING_PLAN.md`. It is one FastAPI app that serves the
website and the API, and it is the only piece that holds the service keys.

| Path | What it is |
|---|---|
| `app.py` | The app, the sign-in check, `/api/me`, and the website |
| `auth.py` | Checks Supabase session tokens, using the published key set or the legacy secret |
| `credits.py` | Profiles, the free grant and the append-only credit ledger |
| `runs.py` | The run queue: submit with a credit hold, dispatcher, watchdog, the worker protocol, charges |
| `routes_runs.py` | Uploads, the dashboard API, `/worker/*`, local file links, `/app` and `/monitor` |
| `storage.py` | Supabase Storage (private buckets, signed links), or files on disk for development |
| `payments.py`, `routes_pay.py` | Credit packs, Lemon Squeezy checkout, the payment webhook, purchases and refunds in the ledger |
| `ops.py`, `routes_ops.py` | Account page API and deletion, retention sweeps, `/healthz`, security headers |
| `ratelimit.py` | In-memory rate limits per IP and per user |
| `apple_secret.py` | Makes the Sign in with Apple client secret (renew every 6 months) |
| `LAUNCH.md` | The launch checklist |
| `gpu.py` | RunPod job submit/cancel, or the real worker in a thread for development |
| `db.py` | Postgres pool, set up to work through Supabase's transaction pooler |
| `web/` | Landing page and sign-in. `/app` is the dashboard from `distill/static` plus `web/hosted-boot.js` |
| `dev.py` | The whole site on this computer, with no cloud accounts |
| `../supabase/migrations/` | The database schema, with RLS turned on for every table |
| `tests/` | Tests against a real local Postgres, using a small stand-in for Supabase's auth schema |

## Run it locally

```
uv pip install --python .venv/bin/python -r server/requirements-dev.txt
.venv/bin/python -m pytest server/tests          # all tests
.venv/bin/python -m server.dev                   # http://127.0.0.1:8780
DISTILL_E2E=1 .venv/bin/python -m pytest server/tests/test_m3_e2e.py -s   # real worker, ~1 minute
```

With no `SUPABASE_URL`, `server.dev` signs you in as `dev@localhost` (no email needed), stores
files in `runs/_server-dev/storage` and trains on this computer with the real worker. The server
refuses to start with that dev sign-in if it has a real Supabase project, cloud storage or RunPod.

`server.dev` starts an embedded Postgres in `runs/_server-dev/`. Sign-in needs a Supabase
project: set `SUPABASE_URL` and `SUPABASE_ANON_KEY` before starting it. With no `SUPABASE_URL`
it accepts tokens signed with a dev-only secret, for testing the API by hand.

## Set up Supabase (M2)

1. **Create a project.** Pick the region closest to the API host. Note the project URL, the anon
   (publishable) key and the service (secret) key.
2. **Apply the schema.** Either run `supabase db push` with the Supabase CLI, or paste each file
   in `supabase/migrations/` into the SQL editor, in name order. The second file creates the
   private `uploads` and `outputs` buckets.
3. **Auth → URL configuration.** Set the Site URL to `https://ampdistillery.com`. Add these
   redirect URLs, each on both `https://ampdistillery.com` and `https://www.ampdistillery.com`:
   `/app.html`, `/reset.html` and `/?from=confirm` (six in all; `web/auth.js` builds them from the
   page's origin). Local work uses the dev login, which needs none. If you later give Supabase Auth a custom domain,
   the token issuer changes: set `SUPABASE_URL` to that domain too, or every sign-in is refused.
4. **Auth → Providers.**
   - *Email:* turn it on. Turn on "Confirm email". Set **Email OTP length to 6**: the sign-in page
     takes exactly 6 digits. Leave password sign-in unused: the site only sends links and codes.
   - *Google:* create an OAuth client in Google Cloud (type "Web application"). Its redirect URI
     is `https://<project>.supabase.co/auth/v1/callback`. Paste the client id and secret into
     Supabase.
   - *Apple:* in the Apple Developer console, on the Services ID, add the domain
     `<project>.supabase.co` and the return URL `https://<project>.supabase.co/auth/v1/callback`.
     In Supabase enter the Services ID as the client id, then the secret generated from the `.p8`
     key, Key ID and Team ID (hosting plan, section 2). **The secret expires every 6 months.**
5. **Auth → Email templates → Magic Link.** Add the 6-digit code so it still works after a mail
   scanner uses up the link:

   ```html
   <h2>Sign in to The Amp Distillery</h2>
   <p><a href="{{ .ConfirmationURL }}">Sign in</a></p>
   <p>Or type this code: <b>{{ .Token }}</b></p>
   ```

   Do the same for the "Confirm signup" template, which is sent the first time.
6. **Auth → SMTP.** Plug in the transactional sender (Resend or Postmark). Supabase's built-in
   mail is rate-limited and meant only for testing.
7. **Identity linking.** Supabase links sign-ins that share a verified email automatically (there
   is no switch for it), so Google, Apple and email for the same address are one account with one
   balance. "Hide my email" Apple addresses are different addresses, so they are separate accounts.

## Environment

| Variable | What |
|---|---|
| `DATABASE_URL` | The **transaction pooler** connection string (port 6543); the direct connection is IPv6-only |
| `SUPABASE_URL`, `SUPABASE_ANON_KEY` | Public; sent to the browser |
| `SUPABASE_SERVICE_KEY` | Secret. Used for storage and deleting users |
| `SUPABASE_JWT_SECRET` | Only for projects still on the legacy HS256 tokens. Leave it unset otherwise |
| `PUBLIC_URL` | `https://ampdistillery.com`. Workers call `/worker/*` here |
| `RUNPOD_API_KEY`, `RUNPOD_ENDPOINT_ID` | Secret. The Serverless endpoint running the worker image (`Dockerfile`) |
| `MAX_IN_FLIGHT` | Runs on GPUs at once, across all users (default 10; match the endpoint's max workers) |
| `RATE_LIMITS` | `1` (default) turns on the in-memory rate limits (`ratelimit.py`) |
| `BACKGROUND_LOOPS` | `1` (default) runs the dispatcher and watchdog in the API process. Run one API process, or set `0` on all but one |

The free grant checks `auth.users.email_confirmed_at` directly in the database, so it is paid
only to verified emails. It also records a hash of the normalised email in `free_grants`, so
Gmail dot and `+tag` variants, and accounts deleted and created again, can't claim it twice.

## Set up Lemon Squeezy (M4)

1. **Products.** One product per credit pack, each with one variant (for the first pack: "50,000
   credits", $5). Note each variant's id.
2. **API key** (Settings → API): set `LEMONSQUEEZY_API_KEY`, and `LEMONSQUEEZY_STORE_ID` from
   Settings → Stores.
3. **Webhook** (Settings → Webhooks): URL `https://ampdistillery.com/webhooks/lemonsqueezy`,
   events `order_created` and `order_refunded`, and a long random signing secret. Set the same
   secret as `LEMONSQUEEZY_SIGNING_SECRET`.
4. **Packs:** `CREDIT_PACKS=starter:<variant id>:50000:$5` (more packs comma separated). A pack
   with no variant id shows as "not on sale".
5. **Test first:** turn on test mode in Lemon Squeezy, set `LEMONSQUEEZY_TEST_MODE=1`, buy a pack
   with a test card, check the credits arrive once, then refund it (fully and partly) and check
   they go back. Then remove `LEMONSQUEEZY_TEST_MODE`: in production, test-mode orders are
   recorded but add nothing.

Lemon Squeezy webhooks have no unique event id, so events are stored once under
`{event}:{order}` (refunds add the status and the cumulative refunded amount). A refund takes back
the refunded share of what the order bought, minus what earlier refunds already took. The balance
can go negative after a refund, which blocks new runs until it is topped up.

- Test-mode events are keyed `test:…`, so they never collide with live orders.
- A refund that arrives before its purchase is stored and applied when the purchase lands
  (for example when a failed `order_created` is resent from the Lemon Squeezy dashboard).
- Events that can't be processed yet (unknown user or variant, an unpaid order, a partial refund
  without an amount) are logged with `ALERT` and can be resent from the dashboard once the cause
  is fixed; everything else is a duplicate when resent.
- Credits are the pack times the order quantity. A 100% discount code still gives the credits, so
  only make such codes on purpose.
- The webhook needs only `LEMONSQUEEZY_SIGNING_SECRET`; selling needs the API key and store id too.

| Variable | What |
|---|---|
| `LEMONSQUEEZY_API_KEY`, `LEMONSQUEEZY_SIGNING_SECRET` | Secret |
| `LEMONSQUEEZY_STORE_ID` | The store's id |
| `CREDIT_PACKS` | `key:variant_id:credits:price label`, comma separated |
| `LEMONSQUEEZY_TEST_MODE` | `1` only while testing |
