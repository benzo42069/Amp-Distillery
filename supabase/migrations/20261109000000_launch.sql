-- M5: retention (server/ops.py). Every output name a worker was given an upload link for is
-- recorded, so deletion and the sweep find files of failed runs too. Done runs' outputs go 30
-- days after the run finishes; failed and cancelled runs' leftovers after a day.
alter table public.runs add column outputs_expired_at timestamptz;
alter table public.runs add column issued_outputs jsonb not null default '[]';
create index runs_output_expiry on public.runs (finished_at)
    where status in ('done', 'failed', 'cancelled') and outputs_expired_at is null;
create index uploads_unfinished on public.uploads (created_at) where not validated;
grant select (outputs_expired_at) on public.runs to authenticated;
