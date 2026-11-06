-- The Amp Distillery: database schema (hosting plan, section 3).
--
-- Every table is in `public`, which Supabase publishes through its REST API with the public
-- anon key. So RLS is on for every table, the browser roles can only SELECT their own rows,
-- and every write goes through the API server (which connects as the database owner).
-- Credits are integers. The ledger is append-only: balance = sum(amount).


-- One row per user, created by the API on first sign-in. Locked (FOR UPDATE) at the start of
-- every transaction that changes the user's balance.
create table public.profiles (
    user_id          uuid primary key references auth.users (id) on delete cascade,
    email            text,
    display_name     text,
    free_grant_given boolean not null default false,
    storage_bytes    bigint  not null default 0 check (storage_bytes >= 0),
    created_at       timestamptz not null default now()
);

-- Normalised-email hashes that have had the free grant. Kept after account deletion so a
-- deleted and re-created account can't claim it again. Holds no address, only a hash.
create table public.free_grants (
    email_hash text primary key,
    created_at timestamptz not null default now()
);

create table public.uploads (
    id           uuid primary key default gen_random_uuid(),
    user_id      uuid not null references auth.users (id) on delete cascade,
    kind         text not null check (kind in ('teacher', 'di')),
    name         text not null check (length(name) between 1 and 200),
    sha256       text not null,
    size         bigint not null check (size > 0),
    storage_path text not null unique,
    validated    boolean not null default false,
    duration_s   real,
    info         jsonb not null default '{}'::jsonb,
    created_at   timestamptz not null default now()
);
create index uploads_user on public.uploads (user_id, created_at desc);

create table public.runs (
    id               uuid primary key default gen_random_uuid(),
    user_id          uuid not null references auth.users (id) on delete cascade,
    name             text not null,
    status           text not null default 'queued'
                     check (status in ('queued', 'starting', 'training', 'exporting', 'done', 'failed', 'cancelled')),
    recipe           jsonb not null,
    steps            integer not null check (steps between 100 and 60000),
    teacher_count    integer not null check (teacher_count between 1 and 8),
    credits_held     integer not null check (credits_held > 0),
    steps_done       integer not null default 0,
    runpod_job_id    text,
    job_token_hash   text,
    stop_requested   boolean not null default false,
    progress         jsonb,
    queued_at        timestamptz not null default now(),
    started_at       timestamptz,
    last_progress_at timestamptz,
    finished_at      timestamptz,
    error            text,
    internal_error   text,
    best_esr         double precision,
    output_path      text,
    outputs          jsonb not null default '[]'::jsonb,
    created_at       timestamptz not null default now()
);
create index runs_user on public.runs (user_id, queued_at desc);
create index runs_queue on public.runs (queued_at) where status = 'queued';
create index runs_active on public.runs (status) where status in ('starting', 'training', 'exporting');

-- Monitor data for live runs: seq 0 is the target, then a rolling window of snapshots.
create table public.run_snapshots (
    run_id     uuid not null references public.runs (id) on delete cascade,
    seq        integer not null,
    data       jsonb not null,
    created_at timestamptz not null default now(),
    primary key (run_id, seq)
);

-- Append-only. user_id becomes null when an account is deleted (kept for accounting).
create table public.credit_ledger (
    id              bigint generated always as identity primary key,
    user_id         uuid references auth.users (id) on delete set null,
    amount          integer not null,
    kind            text not null check (kind in ('free_grant', 'purchase', 'hold', 'release', 'charge', 'refund', 'admin')),
    run_id          uuid,
    payment_id      bigint,
    idempotency_key text not null unique,
    note            text,
    created_at      timestamptz not null default now()
);
create index credit_ledger_user on public.credit_ledger (user_id);

-- Every payment-provider webhook event, stored once.
create table public.payments (
    id         bigint generated always as identity primary key,
    provider   text not null default 'lemonsqueezy',
    event_key  text not null unique,
    event_name text not null,
    order_id   text,
    user_id    uuid references auth.users (id) on delete set null,
    product    text,
    credits    integer,
    status     text,
    raw        jsonb not null,
    created_at timestamptz not null default now()
);
create index payments_order on public.payments (order_id);

-- The ledger never changes: no UPDATE or DELETE, except the foreign key nulling user_id
-- when an account is deleted.
create function public.ledger_append_only() returns trigger language plpgsql as $$
begin
    if tg_op = 'UPDATE' and new.user_id is null and old.user_id is not null
       and (new.id, new.amount, new.kind, new.run_id, new.payment_id, new.idempotency_key, new.note, new.created_at)
           is not distinct from
           (old.id, old.amount, old.kind, old.run_id, old.payment_id, old.idempotency_key, old.note, old.created_at) then
        return new;
    end if;
    raise exception 'credit_ledger is append-only';
end $$;
create trigger credit_ledger_append_only before update or delete on public.credit_ledger
    for each row execute function public.ledger_append_only();

-- Access rules. RLS on everywhere; signed-in users may read their own rows; nothing else.
alter table public.profiles      enable row level security;
alter table public.free_grants   enable row level security;
alter table public.uploads       enable row level security;
alter table public.runs          enable row level security;
alter table public.run_snapshots enable row level security;
alter table public.credit_ledger enable row level security;
alter table public.payments      enable row level security;

revoke all on public.profiles, public.free_grants, public.uploads, public.runs, public.run_snapshots,
              public.credit_ledger, public.payments from anon, authenticated;
grant select on public.profiles, public.uploads, public.run_snapshots, public.credit_ledger to authenticated;
-- Runs: not the job token hash, the RunPod job id or our internal error detail.
grant select (id, user_id, name, status, recipe, steps, teacher_count, credits_held, steps_done, stop_requested,
              progress, queued_at, started_at, last_progress_at, finished_at, error, best_esr, outputs, created_at)
    on public.runs to authenticated;
revoke execute on function public.ledger_append_only() from public, anon, authenticated;
revoke all on all sequences in schema public from anon, authenticated;
-- Supabase grants browser roles everything on new objects by default. Turn that off, so a table
-- added later is closed until a migration opens it on purpose.
alter default privileges in schema public revoke all on tables from anon, authenticated;
alter default privileges in schema public revoke all on sequences from anon, authenticated;
alter default privileges in schema public revoke all on functions from anon, authenticated;

create policy "own profile" on public.profiles for select to authenticated
    using (user_id = (select auth.uid()));
create policy "own uploads" on public.uploads for select to authenticated
    using (user_id = (select auth.uid()));
create policy "own runs" on public.runs for select to authenticated
    using (user_id = (select auth.uid()));
create policy "own ledger" on public.credit_ledger for select to authenticated
    using (user_id = (select auth.uid()));
create policy "own snapshots" on public.run_snapshots for select to authenticated
    using (exists (select 1 from public.runs r where r.id = run_id and r.user_id = (select auth.uid())));
-- free_grants and payments: RLS on and no policies, so the browser can read nothing.
