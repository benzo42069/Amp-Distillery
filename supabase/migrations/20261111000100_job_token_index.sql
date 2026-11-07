-- Worker posts look their run up by token before the body is read.
create index if not exists runs_job_token_hash on public.runs (job_token_hash) where job_token_hash is not null;
