#!/usr/bin/env bash
# Deterministic daily ops: refresh public floor (Apache/CC0 only) -> merge with own outputs -> submit if better -> track LB.
set -uo pipefail
cd "$(dirname "$0")/.."
TS=$(date -u +%Y-%m-%dT%H:%MZ)
LOG=automation/daily_log.md
mkdir -p data/pub outputs/own automation
# 1) refresh public sources (license-safe)
for d in yusuketogashi/santa-2026-frontier-history-pool asteriospanoras/santa-2026-elf-programs-and-experiments \
         suyongan/santa-2026-elf-calculator-125303-programs goodpjw2008/santa-2026-dag-lns-programs; do
  n=$(basename $d); mkdir -p data/pub/$n
  kaggle datasets download -d $d -p data/pub/$n --unzip -q >/dev/null 2>&1 || echo "WARN download $d"
done
FLOOR=$(uv run python src/santa/merge.py data/pub/santa-2026-frontier-history-pool/*.csv data/pub/santa-2026-elf-programs-and-experiments/*.csv \
  data/pub/santa-2026-elf-calculator-125303-programs/*.csv data/pub/santa-2026-dag-lns-programs/*.csv \
  --license-ok 'Apache-2.0,apache-2.0,Apache 2.0 (Kaggle public notebook),CC0-1.0,CC0,cc0' --out outputs/floor_apache.csv | awk '/^TOTAL/{print $2}')
# 2) merge floor + own
BEST=$(uv run python src/santa/merge.py outputs/floor_apache.csv 'outputs/own/*.csv' --out outputs/best.csv | awk '/^TOTAL/{print $2}')
OWN=$(uv run python src/santa/owngain.py outputs/floor_apache.csv outputs/best.csv)
# 3) submit if better than last submission
LAST=$(cat automation/last_submitted 2>/dev/null || echo 999999999)
SUB="no"
if [[ -n "$BEST" && "$BEST" -lt "$LAST" ]]; then
  if uv run python src/santa/verify.py outputs/best.csv >/dev/null; then
    kaggle competitions submit santa-2026 -f outputs/best.csv -m "daily $TS total $BEST (floor $FLOOR, own $OWN)" >/dev/null 2>&1 && { echo "$BEST" > automation/last_submitted; SUB="yes $BEST"; }
  fi
fi
# 4) LB tracking
LB=$(uv run python src/santa/lbtrack.py 2>&1 | tail -6)
{ echo "## $TS"; echo "- floor(public, license-safe) $FLOOR | best $BEST | own gain vs floor: $OWN | submitted: $SUB"; echo '```'; echo "$LB"; echo '```'; } >> $LOG
echo "floor $FLOOR best $BEST own $OWN submitted $SUB"; echo "$LB"
