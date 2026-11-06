-- M4: whether a stored payment event is finished with ('done') or may be processed again when
-- Lemon Squeezy (or someone in its dashboard) resends it ('retry'): unknown user or variant,
-- an unpaid order, a refund without the numbers needed to work it out.
alter table public.payments add column outcome text not null default 'done'
    check (outcome in ('done', 'retry'));
alter table public.payments add column result text;
