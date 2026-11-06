-- Private buckets (hosting plan, section 7). No storage.objects policies are added, so the
-- browser roles can't list, read or write objects; the API hands out short-lived signed links.
insert into storage.buckets (id, name, public, file_size_limit)
values ('uploads', 'uploads', false, 52428800),   -- 50 MB: the DI cap; teachers are capped at 5 MB by the API
       ('outputs', 'outputs', false, 52428800)
on conflict (id) do nothing;
