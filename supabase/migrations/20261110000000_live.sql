-- Live monitor frames: the newest few light readings of a training run's output, between history
-- snapshots. Overwritten by every worker progress post; cleared when the run ends.
alter table public.runs add column if not exists live jsonb;
