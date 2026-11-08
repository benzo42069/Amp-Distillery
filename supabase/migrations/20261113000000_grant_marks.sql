-- Where each free grant came from, so the per-network and per-browser brakes survive API
-- restarts (they were kept in memory before). Holds only SHA-256 hashes: of the network (an
-- IPv4 /24 or IPv6 /64) and of a random id the site keeps in the browser. Rows are deleted once
-- they stop counting: network marks after 30 days, browser marks after a year.
create table public.grant_marks (
    id         bigint generated always as identity primary key,
    kind       text not null check (kind in ('network', 'browser')),
    mark       text not null,
    created_at timestamptz not null default now()
);
create index grant_marks_lookup on public.grant_marks (kind, mark, created_at);

-- RLS on and no policies: the browser can read nothing.
alter table public.grant_marks enable row level security;
revoke all on public.grant_marks from anon, authenticated;
