#!/usr/bin/env bash
# Start (or ensure running) the low-priority Track C compute farm for santa-2026.
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS="${1:-6}"
exec uv run python src/santa/farm.py ensure-running --jobs "$JOBS"
