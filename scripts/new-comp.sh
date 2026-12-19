#!/usr/bin/env bash
# Usage: scripts/new-comp.sh <competition-slug> [--no-download]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SLUG="${1:?competition slug required}"
DEST="$ROOT/competitions/$SLUG"

[[ -e "$DEST" ]] && { echo "already exists: $DEST" >&2; exit 1; }
cp -R "$ROOT/templates/competition" "$DEST"
find "$DEST" -type f \( -name '*.md' -o -name '*.toml' -o -name '*.json' -o -name '*.py' \) -exec sed -i '' "s/__SLUG__/$SLUG/g" {} +
mkdir -p "$DEST/data" "$DEST/outputs" "$DEST/scripts" "$DEST/automation"

(cd "$DEST" && uv sync -q)

if [[ "${2:-}" != "--no-download" ]]; then
  kaggle competitions download -c "$SLUG" -p "$DEST/data" && \
    (cd "$DEST/data" && for z in *.zip; do [[ -e "$z" ]] && unzip -q -o "$z" && rm "$z"; done)
fi
echo "created $DEST"
echo "register Orca AGY automation:"
echo "  orca automations create --name \"$SLUG AGY 파이프라인\" --provider antigravity --extra-agent-args=\"--model gemini-helium-high\" --workspace \"id:6d755057-3402-425f-ab37-04285c486b8e::$ROOT\" --precheck \"bash scripts/orca-cleanup.sh\" --trigger \"0 9,21 * * *\" --timezone \"Asia/Seoul\" --fresh-session --prompt \"python3 $ROOT/scripts/agy_pipeline.py run --comp $SLUG --commit\""
