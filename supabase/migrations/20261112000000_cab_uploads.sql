-- Speaker cabinet impulse responses (WAV), uploaded to play run previews through a cab.
alter table public.uploads drop constraint if exists uploads_kind_check;
alter table public.uploads add constraint uploads_kind_check check (kind in ('teacher', 'di', 'cab'));
