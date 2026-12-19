#!/usr/bin/env bash
# 끝난 Orca 자동화 run 의 터미널을 닫는다 (Antigravity/에이전트 세션이 계속 쌓이는 것 방지).
# 자동화 precheck 로 쓴다. 어떤 경우에도 exit 0 (precheck 실패로 run 이 건너뛰어지지 않게).
orca automations runs --limit 200 --json 2>/dev/null | python3 -c '
import json, sys
try:
    rows = json.load(sys.stdin)["result"]
    rows = rows.get("runs", rows)
except Exception:
    sys.exit(0)
import time
# 시작한 지 6시간이 지난 끝난 run 만 (사용자가 끝난 세션에서 이어서 대화 중일 수 있으므로 여유를 둔다)
cutoff = (time.time() - 6 * 3600) * 1000
done = {r["terminalPtyId"] for r in rows
        if r.get("terminalPtyId") and r.get("status") in ("completed", "failed", "dispatch_failed")
        and (r.get("startedAt") or 0) < cutoff}
print("\n".join(done))
' > /tmp/orca-done-ptys.$$ 2>/dev/null
[ -s /tmp/orca-done-ptys.$$ ] && orca terminal list --json 2>/dev/null | python3 -c '
import json, sys
done = set(open(sys.argv[1]).read().split())
try:
    t = json.load(sys.stdin)["result"]
    t = t.get("terminals", t)
except Exception:
    sys.exit(0)
for x in t:
    if x.get("ptyId") in done:
        print(x["handle"])
' /tmp/orca-done-ptys.$$ | while read -r h; do orca terminal close --terminal "$h" >/dev/null 2>&1; done
rm -f /tmp/orca-done-ptys.$$
exit 0
