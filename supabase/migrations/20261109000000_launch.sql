-- M5: run outputs are deleted 30 days after the run finishes (server/ops.py sweep_outputs).
alter table public.runs add column outputs_expired_at timestamptz;
create index runs_output_expiry on public.runs (finished_at) where status = 'done' and outputs_expired_at is null;
create index uploads_unfinished on public.uploads (created_at) where not validated;
grant select (outputs_expired_at) on public.runs to authenticated;
