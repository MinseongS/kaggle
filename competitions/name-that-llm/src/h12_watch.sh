#!/bin/sh
# wait for mins00/ntl-glmlik-train, download its output, run the real-likelihood lab. ALLDONE only on success.
set -e
cd "$(dirname "$0")/.."
K=mins00/ntl-glmlik-train
while :; do
  S=$(kaggle kernels status $K 2>/dev/null | grep -o 'KernelWorkerStatus\.[A-Z_]*' || echo unknown)
  echo "$(date '+%m-%d %H:%M') $S"
  case "$S" in *COMPLETE*|*ERROR*|*CANCEL*) break;; esac
  sleep 900
done
mkdir -p outputs/glmlik
kaggle kernels output $K -p outputs/glmlik -o > /dev/null
ls -R outputs/glmlik | head -40
cat outputs/glmlik/glmlik/progress.json
uv run python src/h12_lab.py --feat outputs/glmlik/glmlik
echo ALLDONE
