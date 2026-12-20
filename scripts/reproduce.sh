#!/usr/bin/env bash
# Full reproduction: env sync -> unit -> integration -> system -> smoke run.
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync
uv run pytest -m unit
uv run pytest -m integration
uv run pytest -m system
uv run python scripts/run_smoke.py
echo "[reproduce] all stages passed"