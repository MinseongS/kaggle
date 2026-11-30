#!/usr/bin/env bash
# Orca 자동화가 매일 07:00 / 19:00 KST 실행: 공개 노트북 + outputs/candidates 수집·검증, 기준점·일일 최소 제출.
# 2026-11-07 사용자 지시 "무조건 안 내는 것보다 하루 제출 횟수를 쓰는 쪽이 낫다" (DIRECTIVES):
#   --baseline-submit: 검증된 best 조합 GM 이 LB best(대기 중 포함)보다 높으면 하루(UTC) 1회 제출
#   --daily-minimum : UTC 20시 이후 실행(07:00 KST 회차)에서 그날(UTC) 제출이 0개면 현재 best 를 1회 제출
#   (11-07 오전의 --no-submit 은 위 지시로 대체. 점검용 실행은 src/harvest.py --no-submit --skip-download)
set -u
export PATH="/Applications/Orca.app/Contents/Resources/bin:$HOME/.local/bin:/opt/homebrew/bin:/opt/homebrew/Caskroom/miniconda/base/bin:/usr/bin:/bin:/usr/sbin:/sbin"
C="$(cd "$(dirname "$0")/.." && pwd)"
cd "$C"
mkdir -p outputs/harvest
# DIRECTIVES 제약: 디스크 여유 10GB 미만이면 수집하지 않고 정리부터 (2026-11-14 추가)
FREE_GB=$(df -g "$C" | awk 'NR==2{print $4}')
if [ "${FREE_GB:-0}" -lt 10 ]; then
  echo "[$(date -u +%FT%T)] ABORT: disk free ${FREE_GB}GB < 10GB, cleanup first" | tee -a outputs/harvest/harvest.log >> outputs/harvest/launchd.log
  uv run python scripts/healthcheck.py > /dev/null 2>> outputs/harvest/launchd.log
  exit 2
fi
/usr/bin/caffeinate -i timeout 3h uv run python src/harvest.py --top 15 --baseline-submit --daily-minimum >> outputs/harvest/launchd.log 2>&1
uv run python scripts/healthcheck.py > /dev/null 2>> outputs/harvest/launchd.log
