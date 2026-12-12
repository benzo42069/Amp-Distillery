# Contributing

Thanks for your interest. Issues and pull requests are welcome.

## Before you start

- For anything bigger than a small fix, open an issue first so we can agree on the approach.
- Read [`docs/codebase-map.md`](docs/codebase-map.md): it walks through a hosted run hop by hop
  and lists the gotchas (line numbers drift, so grep before editing).

## Setup

```sh
uv venv -p 3.12 .venv
uv pip install --python .venv/bin/python -r server/requirements-dev.txt -r distill/requirements.txt
```

Rust is needed to build the NAM renderer (`qualification/runner`); `distill` builds it on first use.

## Checks

There is no CI yet, so please run the tests before you open a pull request:

```sh
.venv/bin/python -m pytest -q server/tests distill/tests/test_listening.py distill/tests/test_dashboard_files.py
```

If you change worker or training code, also run `.venv/bin/python -m distill.tests.test_worker`
(see its docstring; it needs the training sweep, `distill/signals/README.md`). Renderer changes:
`cargo test` in `qualification/runner` and `qualification/pinned-core`.

## Guidelines

- One topic per pull request, with a description of what changed and why.
- Database changes go in a new file in `supabase/migrations/` (never edit an applied one).
- Never commit secrets, `.env` files, amp captures (`.nam`) or audio you don't have the rights to
  share. Every setting is read from the environment (`server/config.py`).
- A change the GPU worker must understand (a new model size, a new recipe field) must not be
  offered by the API until the workers run it; see `distill/HOSTING_PLAN.md`.

By contributing, you agree that your contributions are licensed under the Apache License 2.0.
