# Notes for coding agents

- Start with `docs/codebase-map.md` (the code, hop by hop; line numbers drift, so grep before
  editing) and `distill/README.md`.
- Tests: `.venv/bin/python -m pytest -q server/tests distill/tests/test_listening.py distill/tests/test_dashboard_files.py`.
  Worker or training changes: also `.venv/bin/python -m distill.tests.test_worker`. Renderer:
  `cargo test` in `qualification/runner` and `qualification/pinned-core`.
- Never commit secrets, `.nam` captures or audio files. Settings come from the environment
  (`server/config.py`).
- Database changes are new files in `supabase/migrations/`; never edit an existing migration.
- Page scripts must stay external files: the CSP is `script-src 'self'` (codebase map, gotchas).
- Where the project is going (effects beyond amps, pedal-to-cab chains, CI with automated
  review): see *Roadmap* in `README.md`. Keep changes compatible with that direction.
