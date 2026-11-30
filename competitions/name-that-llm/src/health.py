"""Operating-loop health check for name-that-llm (mechanical facts only, no judgement).

uv run python src/health.py  ->  prints markdown, writes outputs/daily/health-latest.md, appends HEALTH.md row.
Judgement and fixes are done by the daily Claude run (DAILY.md step 6).
"""
import csv
import datetime as dt
import glob
import io
import json
import os
import re
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

COMP = "name-that-llm"
ROOT = Path(__file__).resolve().parents[1]
DAILY = ROOT / "outputs" / "daily"
now = dt.datetime.now(dt.timezone.utc)
today = now.date()


def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return "\n".join(l for l in r.stdout.splitlines() if not l.startswith("Warning:"))


out, flags = [], []

# ---- submissions
subs = list(csv.DictReader(io.StringIO(sh(f"kaggle competitions submissions {COMP} -v"))))
for s in subs:
    s["d"] = dt.datetime.fromisoformat(s["date"][:19]).date()
    try:
        s["sc"] = float(s.get("publicScore") or "nan")
    except ValueError:
        s["sc"] = float("nan")
per_day = Counter(s["d"] for s in subs)
last7 = [(today - dt.timedelta(days=i)) for i in range(7)][::-1]
used = [per_day.get(d, 0) for d in last7]
scored = sorted([s for s in subs if s["sc"] == s["sc"]], key=lambda s: s["date"])
best, best_date, run_best = None, None, -1
for s in scored:
    if s["sc"] >= run_best + 0.010 or best is None:  # count only +0.010 jumps as improvement
        best_date = s["d"]
    if s["sc"] > run_best:
        run_best, best = s["sc"], s
pending = [s for s in subs if "PENDING" in s["status"]]
errors = [s for s in subs if "ERROR" in s["status"]]
out.append("## 제출")
out.append(f"- 최근 7일 UTC 일별 제출 수: {', '.join(f'{d:%m-%d}:{u}' for d, u in zip(last7, used))} (한도 5)")
out.append(f"- 오늘(UTC {today}) 사용 {per_day.get(today, 0)}/5, 채점 중 {len(pending)}건, 에러 {len(errors)}건(전체)")
if best:
    stale = (today - best_date).days
    out.append(f"- best LB {best['sc']:.3f} ({best['description'][:60]}), 마지막 +0.010 개선 {best_date} → {stale}일 전")
    if stale >= 3:
        flags.append(f"정체: {stale}일째 +0.010 개선 없음 → 전략 전환 검토")
# DIRECTIVES 2026-11-07 (제출 운영): 한도는 남기기보다 쓴다. 끝난 UTC 하루를 0회로 마치면 🟥, 남긴 한도는 참고 정보
first = min(per_day) if per_day else today
done_days = [(d, u) for d, u in zip(last7[:-1], used[:-1]) if d >= first]
zero_days = [d for d, u in done_days if u == 0]
unused = sum(5 - u for d, u in done_days)
out.append(f"- (참고) 지난 끝난 UTC 하루들에서 남긴 한도 {unused}회")
if zero_days:
    flags.append(f"🟥 제출 0회로 끝난 UTC 하루: {', '.join(f'{d:%m-%d}' for d in zero_days)} → 21:10 실행의 '그날 0회면 1회' 규칙 위반 (DAILY 3단계)")

# ---- leaderboard position
lbdir = ROOT / "outputs" / "lb"
lbdir.mkdir(parents=True, exist_ok=True)
sh(f"kaggle competitions leaderboard {COMP} -d -p {lbdir} -q")
zs = sorted(glob.glob(str(lbdir / "*.zip")), key=os.path.getmtime)
if zs and best:
    with zipfile.ZipFile(zs[-1]) as z:
        rows = list(csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0]), "utf-8")))
    sc = sorted((float(r["Score"]) for r in rows if r.get("Score")), reverse=True)
    n = len(sc)
    gold_k, silver_k, bronze_k = 10 + int(0.002 * n), int(0.05 * n), int(0.10 * n)
    rank = 1 + sum(x > best["sc"] for x in sc)
    out.append("## 순위")
    out.append(f"- {rank}위 / {n}팀. 컷: 금 {sc[gold_k-1]:.3f} (#{gold_k}), 은 {sc[silver_k-1]:.3f} (#{silver_k}), 동 {sc[bronze_k-1]:.3f} (#{bronze_k}), 1위 {sc[0]:.3f}")
    for nm, k in (("동", bronze_k), ("은", silver_k), ("금", gold_k)):
        gap = sc[k - 1] - best["sc"]
        out.append(f"  - {nm}까지 {gap:+.3f}" if gap > 0 else f"  - {nm} 컷 안 (여유 {-gap:.3f})")
    # 메달권 이탈 위험: 최고 등급 메달 컷과의 여유가 0.003 이하이면 경고 (2026-11-08 추가: 같은 점수로 이틀에 157→342위)
    held = [(nm, best["sc"] - sc[k - 1]) for nm, k in (("금", gold_k), ("은", silver_k), ("동", bronze_k)) if best["sc"] >= sc[k - 1]]
    if held and held[0][1] <= 0.003:
        flags.append(f"🟥 {held[0][0]} 메달 컷 여유 {held[0][1]:.3f} → 이탈 위험. 가설 검증 결과를 LB 제출로 빨리 옮길 것")
    elif not held:
        flags.append("🟥 메달권 밖 → 가설 검증 결과를 LB 제출로 빨리 옮길 것")

# ---- public notebooks (참고만: 재현은 개선 작업이 아니다, DIRECTIVES 2026-11-07)
kl = list(csv.DictReader(io.StringIO(sh(f"kaggle kernels list --competition {COMP} --sort-by scoreDescending --page-size 20 -v"))))
hi = []
for k in kl:
    m = re.search(r"0\.(\d{3})", k.get("title", ""))
    if m and best and float("0." + m.group(1)) >= best["sc"] + 0.005:
        hi.append(k["ref"])
out.append("## 공개 노트북 (참고, 경고 아님)")
out.append("- 제목상 우리 best보다 높은 것: " + ("; ".join(hi) if hi else "없음") + " — 가설의 근거/반증일 때만 HYPOTHESES에 반영, 재현 항목을 QUEUE에 넣지 않는다")

# ---- automation runs (Orca)
ORCA_ID = "9a4cdb35-e955-4066-89d1-7d2e45c78f3b"
MIN_RUN_MIN = 25
out.append("## 자동 실행 (Orca)")
reports = sorted(DAILY.glob("report-*.md"))


def report_end(start):
    """시작 시각 이후 12시간 안에 마지막으로 수정된 report-*.md의 mtime (종료 시각 대용)."""
    c = [r.stat().st_mtime for r in reports if 0 <= r.stat().st_mtime - start.timestamp() <= 12 * 3600]
    return dt.datetime.fromtimestamp(max(c), dt.timezone.utc) if c else None


try:
    runs = json.loads(sh(f"orca automations runs --id {ORCA_ID} --limit 6 --json"))["result"]["runs"]
    if not runs:
        out.append("- 아직 실행 없음")
    for r in runs:
        stt = r.get("status")
        st0 = r.get("startedAt") or r.get("dispatchedAt") or r.get("createdAt")
        start = dt.datetime.fromtimestamp(st0 / 1000, dt.timezone.utc) if st0 else None
        snap = (r.get("outputSnapshot") or {}).get("capturedAt")
        end = dt.datetime.fromtimestamp(snap / 1000, dt.timezone.utc) if snap else None
        src = "출력 시각"
        if end is None and start is not None and stt not in ("running", "dispatched"):
            end, src = report_end(start), "리포트 mtime"
        dur = (end - start).total_seconds() / 60 if (start and end) else None
        kst = start.astimezone(dt.timezone(dt.timedelta(hours=9))) if start else None
        line = f"- run {r.get('runNumber')} ({kst:%m-%d %H:%M} KST): {stt}" if kst else f"- run {r.get('runNumber')}: {stt}"
        if dur is not None:
            line += f", {dur:.0f}분 ({src} 기준)"
        out.append(line)
        if stt in ("failed", "dispatch_failed", "error", "cancelled", "timed_out"):
            flags.append(f"🟥 Orca run {r.get('runNumber')} {stt}: {str(r.get('error'))[:80]}")
        elif stt == "completed" and dur is not None and dur < MIN_RUN_MIN:
            flags.append(f"🟨 Orca run {r.get('runNumber')} {dur:.0f}분 만에 종료 (<{MIN_RUN_MIN}분) → DAILY 4단계 긴 로컬 작업 시작/회수를 했는지 확인")
except Exception as e:  # noqa: BLE001
    flags.append(f"🟨 Orca 자동화 조회 실패: {e!r}"[:120])
expected = []
for i in range(3):
    d = dt.date.today() - dt.timedelta(days=i)
    for hm in ("0910", "2110"):
        when = dt.datetime.strptime(f"{d:%Y%m%d}{hm}", "%Y%m%d%H%M")
        if when < dt.datetime.now() - dt.timedelta(hours=1) and when > dt.datetime(2026, 11, 5, 9, 0):
            expected.append(f"{d:%Y%m%d}-{hm}")
# Orca 실행은 report-*.md만 남기고 분이 09:11처럼 밀릴 수 있다 → 날짜+시(HH)로 매칭
have = {p.stem.split("-", 1)[1][:11] for p in reports}
missed = [e for e in expected if e[:11] not in have]
if missed:
    flags.append(f"🟨 리포트 없는 실행 시각: {', '.join(missed)} (맥 꺼짐/잠자기 또는 리포트 누락)")

# ---- claude 로그인 만료 (claude -p 호출 없이 상태만)
try:
    au = json.loads(sh("claude auth status"))
    exp = au.get("loginExpiresAt")
    if not au.get("loggedIn"):
        flags.append("🟥 claude 로그인 안 됨 → 자동 실행 실패 위험, `claude /login` 필요")
    elif exp:
        left = (dt.datetime.fromisoformat(exp.replace("Z", "+00:00")) - now).total_seconds() / 86400
        out.append(f"- claude 로그인 만료 {exp[:10]} (남은 {left:.1f}일)")
        if left < 2:
            flags.append(f"🟥 claude 로그인 {left:.1f}일 뒤 만료 → 사용자 재로그인 필요")
        elif left < 7:
            flags.append(f"🟨 claude 로그인 {left:.1f}일 뒤 만료 → 사용자 재로그인 예정")
except Exception as e:  # noqa: BLE001
    flags.append(f"🟨 claude auth status 조회 실패: {e!r}"[:120])

# ---- queue / experiment throughput
q = (ROOT / "QUEUE.md").read_text()
sec = re.search(r"## 다음 제출.*?\n(.*?)\n## ", q, re.S)
nq = len(re.findall(r"^\d+\. (?!~~)", sec.group(1), re.M)) if sec else 0  # 취소(~~) 항목 제외
ex = (ROOT / "EXPERIMENTS.md").read_text()
ex_days = Counter(m.group(1) for m in re.finditer(r"^\| (\d{4}-\d\d-\d\d) \| e", ex, re.M))
# HYPOTHESES 5절 검증 로그(가설 probe / H-로그)도 로컬 실험으로 센다
hy = (ROOT / "HYPOTHESES.md").read_text()
hsec = re.search(r"## 5\. 검증 로그(.*)", hy, re.S)
if hsec:
    ex_days.update(m.group(1) for m in re.finditer(r"^\| (\d{4}-\d\d-\d\d) \|", hsec.group(1), re.M))
out.append("## 실험 흐름")
out.append(f"- 다음 제출 큐 {nq}개. 최근 로컬 실험 수(EXPERIMENTS e행 + HYPOTHESES 5절): " + ", ".join(f"{d}:{ex_days.get(str(d), 0)}" for d in last7[-3:]))
# 살아 있는 가설 수: HYPOTHESES 4절 우선순위 표에서 기각·보류·취소(~~) 아닌 행
psec = re.search(r"### 우선순위 표\n(.*?)\n\n", hy, re.S)
if psec:
    prow = [r for r in psec.group(1).splitlines() if re.match(r"^\| \d+ \|", r)]
    alive_h = [r.split("|")[2].strip()[:20] for r in prow if not re.search(r"기각|보류|~~", r.split("|")[2])]
    out.append(f"- 살아 있는 가설 {len(alive_h)}개: " + ", ".join(alive_h))
    if len(alive_h) <= 2:
        flags.append(f"🟨 살아 있는 가설 {len(alive_h)}개 → 이번 실행에서 근거 있는 새 가설을 HYPOTHESES 3절에 추가 (DIRECTIVES 11-07 가설 작성 기준)")
if nq < 2:
    flags.append(f"제출 큐 {nq}개: 내일 쓸 제출 후보 부족 → 로컬 실험에서 후보를 만들 것")
if sum(ex_days.get(str(d), 0) for d in last7[-2:]) == 0:
    flags.append("최근 2일 로컬 실험 없음")

# ---- nohup jobs (DAILY 4단계): RUNNING.md '실행 중' 행의 PID가 살아 있는지
rp = ROOT / "outputs" / "jobs" / "RUNNING.md"
if rp.exists():
    out.append("## 로컬 작업 (outputs/jobs/RUNNING.md)")
    for row in re.findall(r"^\|([^|\n]*)\|([^|\n]*)\|\s*(\d+)\s*\|([^|\n]*)\|([^|\n]*)\|\s*실행 중\s*\|", rp.read_text(), re.M):
        pid, log = int(row[2]), row[4].strip()
        try:
            os.kill(pid, 0)
            alive = True
        except OSError:
            alive = False
        tail = ""
        lp = ROOT / log
        if lp.exists():
            tail = lp.read_text(errors="ignore").replace("\r", "\n").strip().splitlines()[-1:][0][:100] if lp.stat().st_size else ""
        out.append(f"- PID {pid} {'실행 중' if alive else '종료'}: {row[1].strip()[:50]} | 로그 끝: {tail}")
        if not alive:
            flags.append(f"🟨 로컬 작업 PID {pid} 종료됨 → 결과 회수·판정 후 RUNNING.md 상태 갱신 (DAILY 4단계 b)")
        if "FAILED" in (lp.read_text(errors="ignore") if lp.exists() else ""):
            flags.append(f"🟨 로컬 작업 PID {pid} 로그에 FAILED → 원인 확인")

md = f"# 운영 점검 {dt.datetime.now():%Y-%m-%d %H:%M} KST\n\n## 경고\n" + (
    "\n".join(f"- {f}" for f in flags) if flags else "- 없음") + "\n\n" + "\n".join(out) + "\n"
print(md)
(DAILY / "health-latest.md").write_text(md)
hp = ROOT / "HEALTH.md"
if not hp.exists():
    hp.write_text("# 운영 점검 기록\n\n| 시각 | best LB | 오늘 제출 | 큐 | 경고 |\n|---|---|---|---|---|\n")
with hp.open("a") as f:
    f.write(f"| {dt.datetime.now():%m-%d %H:%M} | {best['sc'] if best else '-'} | {per_day.get(today, 0)}/5 | {nq} | {'; '.join(flags) or '-'} |\n")
