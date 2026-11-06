-- M3: run names are unique per user (the app addresses runs by name, like the local
-- dashboard), and a finished run keeps a summary of its report for the run page.
alter table public.runs add column report jsonb;
create unique index runs_user_name on public.runs (user_id, name);
grant select (report) on public.runs to authenticated;
