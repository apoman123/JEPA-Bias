#!/usr/bin/env bash
# Run the test suite (optionally filtered by marker: -m unit|integration|system).
set -euo pipefail
cd "$(dirname "$0")/.."
uv run pytest "$@"