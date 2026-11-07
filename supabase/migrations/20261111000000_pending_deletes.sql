-- Storage files whose delete failed (account deletion, deleted or abandoned uploads). The rows that named them are already
-- gone, so this is the only record; the hourly sweep retries them until storage confirms.
create table if not exists public.pending_deletes (
  id         bigserial primary key,
  bucket     text not null,
  path       text not null,
  tries      int not null default 0,
  last_error text,
  created_at timestamptz not null default now(),
  unique (bucket, path)
);
alter table public.pending_deletes enable row level security;
revoke all on public.pending_deletes from anon, authenticated;
