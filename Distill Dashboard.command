#!/bin/bash
# Double-click in Finder to open the Distill dashboard.
# First run sets up a Python environment (a few minutes); later runs start in seconds.
cd "$(dirname "$0")" || exit 1

if ! command -v cargo >/dev/null 2>&1 && [ ! -x "$HOME/.cargo/bin/cargo" ]; then
  echo "Rust is needed once, to build the NAM renderer. Install it with:"
  echo "  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
  echo "then double-click this file again."
  read -r -p "Press Return to close."
  exit 1
fi
export PATH="$HOME/.cargo/bin:$PATH"

if [ ! -x .venv/bin/python ]; then
  echo "Setting up Python (first run only)..."
  python3 -m venv .venv && .venv/bin/pip install --quiet -r distill/requirements.txt || {
    read -r -p "Setup failed. Press Return to close."; exit 1; }
fi

exec .venv/bin/python -m distill dashboard
