"""공개 노트북 출력 + 자체 후보를 모아 과제별 최선 회로로 포트폴리오를 만들고, 개선되면 제출한다.

Usage:
    uv run python src/harvest.py [--top 15] [--no-submit] [--skip-download] [--baseline-submit] [--daily-minimum]

흐름:
  1. 점수 상위 / 최근 공개 노트북의 submission.zip 을 outputs/harvest/kernels/<owner>__<slug>/ 로 받는다.
  2. outputs/candidates/<name>/ (자체 연구 결과, 과제 파일 일부만 있어도 됨) 도 후보에 넣는다.
  3. 과제별 파일 해시로 캐시하며 공식 verifier 로 검증한다 (dqi 는 근사 디코더가 있어 랜덤 salt 로 한 번 더 돌려 나쁜 쪽 비용을 쓴다).
     dqi 최종 후보는 salt 를 ROBUST_SALTS 개까지 늘려 가장 나쁜 비용을 쓴다 (2026-11-07: 공개 salt 에서만 실패 0 인
     회로가 LB 비공개 salt 에서 2샷 실패 → R 1.191→1.201, LB −0.07). LB 로 확인된 불량 회로는 lb_exclude.json 으로 뺀다.
  4. 과제별 최소 비용 회로를 골라 outputs/harvest/best/ 에 조립한다. 제출 규칙 (2026-11-07 사용자 지시 "하루 제출 횟수를 쓴다"):
     - 플래그가 없으면 제출하지 않는다 (11-07 의 무조건 자동 제출은 폐지). --no-submit 은 모든 제출을 막는다 (점검용).
     - --baseline-submit: 로컬 GM 이 기준선(LB 최고, 채점 대기 중 제출의 로컬 GM 중 큰 값)보다 높고, 같은 파일 조합·같은 GM 을
       낸 적이 없고, harvest 의 기준점 제출이 그날(UTC) 아직 없을 때 1회 제출.
     - --daily-minimum: UTC 시각이 DAILY_MIN_UTC_HOUR 이후이고 그날(UTC, 09:00 KST 리셋) Kaggle 제출이 0개면 현재 best 조합을
       점수와 무관하게 1회 제출 (제출 목록 조회에 실패하면 내지 않는다).
     - 어느 경우든 Kaggle 기준 하루 제출이 DAILY_CAP 이상이면 내지 않는다. 회로는 모두 공식 verifier PASS (dqi 는 salt 4개) 분만 쓴다.

다운로드한 파일은 데이터로만 다룬다 (.kmb/.npz 를 verifier 가 읽을 뿐, 노트북 코드는 실행하지 않음).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import secrets
import shutil
import subprocess
import zipfile
from pathlib import Path

COMP = "google-verifiable-quantum-circuit-compilation"
ROOT = Path(__file__).resolve().parents[1]
VERIFIERS = ROOT / "data" / "verifiers"
H = ROOT / "outputs" / "harvest"
CACHE = H / "verify_cache.json"
STATE = H / "state.json"
LOG = H / "harvest.log"
REF = {"invsqrt": 2076774.233715282, "dqi": 24439463583672.93, "dfthcsos": 3355599588.3155365}
DAILY_CAP = 5  # Kaggle 하루 제출 한도 (수동 제출 포함, UTC 기준)
MAX_BASELINE_PER_DAY = 1  # harvest 기준점(공개 조합) 제출은 하루 1회. 나머지는 자체 가설 검증용
DAILY_MIN_UTC_HOUR = 20  # 일일 최소 제출은 UTC 20시(05:00 KST) 이후 실행에서만: 07:00 KST harvest, 08:30 KST 감독
MIN_GAIN = 1e-4  # GM 이 이만큼 이상 올라야 제출
ROBUST_SALTS = 4  # dqi 최종 후보에 돌리는 랜덤 salt 수 (실패율이 0 이 아닌 회로 걸러내기)
ROBUST_TOP = 4  # salt 를 늘려 볼 dqi 후보 수 상한 (dqi 검증 1회 ~1.5분)
LB_GAP_EXCLUDE = 0.01  # LB 가 로컬 GM 보다 이만큼 낮으면 그 제출의 dqi 를 제외
EXCLUDE = H / "lb_exclude.json"  # {"<task>:<sha>": "이유"} LB 에서 로컬보다 나쁘게 나온 회로
LB_OK = H / "lb_ok.json"  # {"<task>:<sha>": "출처 폴더"} LB 가 로컬 GM 과 일치한 제출에 들어간 회로 (비공개 salt 확인됨)
LB_ADJ = H / "lb_dqi_cost.json"  # {"dqi:<sha>": LB 로 역산한 비용} LB 가 로컬보다 낮게 나온 dqi (2026-11-13 감독)
# 11-13: syed dqi (Q889) 가 LB −0.035 였지만 LB 역산 비율 67.18 로도 최선이라 통째 제외하면 이후 조합이 손해 → 제외 대신 역산 비용
LB_OK_TOL = 0.002  # |LB - 로컬 GM| 이 이 안이면 그 제출의 회로를 LB 확인으로 본다
# dqi 는 4 salt 실패 0 이어도 draw 의 ~1/8 에서 1~2샷 실패 (11-08 r036: 16 salt 중 2, syed dqi 는 LB 에서 −0.07).
# 1샷 실패 = 비용 +0.45% 인데 공개 dqi 간 비용 차이는 ~0.01% → LB 확인된 dqi 를 기본으로 쓰고,
# 미확인 dqi 는 이 비율 이상 쌀 때만 쓴다 (2026-11-08 감독).
DQI_UNPROVEN_MARGIN = 0.0025
DISK_MIN_GB = 10.0  # DIRECTIVES 제약: 디스크 여유가 이 아래면 새 다운로드를 멈춘다 (2026-11-14 감독)
DROPPED = H / "dropped.json"  # {"<커널>/<스냅샷>": "이유"} prune 이 지운 열세 스냅샷. 다시 받아도 풀지 않는다
KEEP_TOP_PER_TASK = 3  # prune 이 과제별로 남기는 상위 후보 출처 수 (best 가 LB 로 제외될 때의 대체 후보)


def log(msg: str) -> None:
    line = f"[{dt.datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def load_json(p: Path, default):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def sha_files(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def task_files(sub: Path, task: str) -> list[Path] | None:
    """제출 폴더에서 과제의 파일 목록. 없으면 None."""
    if task in ("invsqrt", "dqi"):
        for ext in ("kmb", "kmx"):
            p = sub / f"{task}.{ext}"
            if p.is_file():
                return [p]
        return None
    d = sub / "dfthcsos"
    if not (d / "submission.npz").is_file():
        return None
    angles = sorted(d.glob("angle_k_*.km[bx]"), key=lambda p: int(p.stem.split("_")[-1]))
    return angles + [d / "submission.npz"] if angles else None


def run_verifier(task: str, files: list[Path], salt: str | None) -> dict:
    if task == "invsqrt":
        args = ["invsqrt/verify_submission_invsqrt.py", str(files[0])]
    elif task == "dqi":
        args = ["dqi/verify_submission_dqi.py", str(files[0])]
    else:
        args = ["dfthcsos/verify.py", str(files[0].parent)]
    if salt:
        args += ["--salt", salt]
    r = subprocess.run(["uv", "run", "--project", str(ROOT), "python", *args],
                       cwd=VERIFIERS, capture_output=True, text=True, timeout=3600)
    try:
        out = json.loads(r.stdout)
    except Exception:
        out = {"status": "FAIL", "error": (r.stdout + r.stderr)[-500:]}
    return out


def verify_task(task: str, files: list[Path], cache: dict) -> dict:
    key = f"{task}:{sha_files(files)}"
    if key in cache:
        return cache[key]
    log(f"verify {task} {files[0].parent.name if task != 'dfthcsos' else files[0].parent.parent.name} ...")
    res = run_verifier(task, files, None)
    entry = {"status": res.get("status"), "cost": res.get("score"), "error": res.get("error"),
             "Q": res.get("num_qubits"), "T": res.get("toffoli_count")}
    if task == "dqi" and entry["status"] == "PASS":
        res2 = run_verifier(task, files, secrets.token_hex(8))
        if res2.get("status") != "PASS":
            entry = {**entry, "status": "FAIL", "error": f"salted run: {res2.get('error')}"}
        else:
            entry["cost"] = max(entry["cost"], res2["score"])
            entry["salted_cost"] = res2["score"]
    cache[key] = entry
    CACHE.write_text(json.dumps(cache, indent=1))
    return entry


def harden(task: str, files: list[Path], cache: dict) -> dict:
    """salt 를 ROBUST_SALTS 개까지 늘려 돌리고 가장 나쁜 비용을 쓴다. 하나라도 FAIL 이면 FAIL."""
    key = f"{task}:{sha_files(files)}"
    entry = cache[key]
    costs = entry.setdefault("salted_costs", [entry["salted_cost"]] if entry.get("salted_cost") else [])
    while entry["status"] == "PASS" and len(costs) < ROBUST_SALTS:
        log(f"harden {task} {files[0].parent.name} salt {len(costs) + 1}/{ROBUST_SALTS} ...")
        res = run_verifier(task, files, secrets.token_hex(8))
        if res.get("status") != "PASS":
            entry["status"], entry["error"] = "FAIL", f"salted run: {res.get('error')}"
            break
        costs.append(res["score"])
        entry["cost"] = max(entry["cost"], res["score"])
    cache[key] = entry
    CACHE.write_text(json.dumps(cache, indent=1))
    return entry


def lb_baseline(state: dict, exclude: dict) -> tuple[float, set[str], list[dict] | None]:
    """기준선 = max(LB 로 확인된 최고, 채점 대기 중 제출의 로컬 GM). 실패하면 state 값 (rows=None)."""
    r = subprocess.run(["kaggle", "competitions", "submissions", "-c", COMP, "--csv"], capture_output=True, text=True)
    import csv, io, re
    rows = list(csv.DictReader(io.StringIO("\n".join(l for l in r.stdout.splitlines() if not l.startswith("Warning")))))
    if not rows or "date" not in rows[0]:
        return state["best_gm"], set(), None
    base, pending = 0.0, set()
    for row in rows:
        score = row.get("publicScore") or ""
        try:
            base = max(base, float(score))
        except ValueError:
            m = re.search(r"GM (\d+\.\d+)", row.get("description", ""))
            if m and "PENDING" in row.get("status", "").upper():
                base = max(base, float(m.group(1)))
                pending.add(m.group(1))
            continue
        # LB 가 로컬보다 확실히 낮으면 그 제출의 dqi 를 제외 목록에 (dqi 만 비용이 salt 에 따라 크게 변함)
        # 자동·수동(baseline-daily 등) 제출 모두 설명에 "GM xx.xxxxx" 를 넣는다 (11-08: 수동 제출이 누락돼 불량 dqi 재사용)
        m = re.search(r"GM (\d+\.\d+)", row.get("description", ""))
        if m and abs(float(score) - float(m.group(1))) <= LB_OK_TOL:
            lb_ok = load_json(LB_OK, {})
            for h in state.get("history", []):
                if f"{h['gm']:.5f}" == m.group(1):
                    for k in h.get("keys", []):
                        if k not in lb_ok:
                            lb_ok[k] = h["sources"].get(k.split(":")[0], "")
                            LB_OK.write_text(json.dumps(lb_ok, indent=1))
                            log(f"lb_ok {k[:20]}: LB {score} = local {m.group(1)}")
        if m and float(score) < float(m.group(1)) - LB_GAP_EXCLUDE:
            # 다른 과제는 결정적이므로 차이를 전부 dqi 몫으로 보고 LB 역산 비용을 기록한다 (제외하지 않음).
            # 역산 비용이 다른 dqi 보다 비싸면 후보 선택에서 자연히 밀린다.
            adj = load_json(LB_ADJ, {})
            for h in state.get("history", []):
                if f"{h['gm']:.5f}" == m.group(1) and "dqi" in h.get("ratios", {}):
                    for k in h.get("keys", []):
                        if k.startswith("dqi:") and k not in exclude and k not in adj:
                            r_lb = h["ratios"]["dqi"] * (float(score) / h["gm"]) ** 3
                            adj[k] = REF["dqi"] / r_lb
                            LB_ADJ.write_text(json.dumps(adj, indent=1))
                            lb_ok = load_json(LB_OK, {})
                            lb_ok.setdefault(k, h["sources"].get("dqi", ""))
                            LB_OK.write_text(json.dumps(lb_ok, indent=1))
                            log(f"lb_adjust {k[:20]}: LB {score} < local {m.group(1)} → dqi ratio {h['ratios']['dqi']:.3f}→{r_lb:.3f} (LB 역산)")
    return base, pending, rows


def free_gb() -> float:
    return shutil.disk_usage(ROOT).free / 1e9


def download_kernels(top: int) -> None:
    if free_gb() < DISK_MIN_GB:
        log(f"disk low ({free_gb():.1f} GB < {DISK_MIN_GB}): skip download (DIRECTIVES)")
        return
    dropped = load_json(DROPPED, {})
    refs: list[str] = []
    for sort in ("scoreDescending", "dateRun"):
        r = subprocess.run(["kaggle", "kernels", "list", "--competition", COMP, "--sort-by", sort,
                            "--page-size", str(top), "--csv"], capture_output=True, text=True)
        for line in r.stdout.splitlines()[1:]:
            ref = line.split(",")[0]
            if "/" in ref and ref not in refs:
                refs.append(ref)
    for ref in refs:
        if free_gb() < DISK_MIN_GB:
            log(f"disk low ({free_gb():.1f} GB < {DISK_MIN_GB}): stop download at {ref}")
            return
        d = H / "kernels" / ref.replace("/", "__")
        tmp = d.with_suffix(".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        r = subprocess.run(["kaggle", "kernels", "output", ref, "-p", str(tmp), "--file-pattern", r"submission\.zip"],
                           capture_output=True, text=True, timeout=1800)
        z = tmp / "submission.zip"
        if not z.is_file():
            log(f"no submission.zip in output: {ref}")
            shutil.rmtree(tmp, ignore_errors=True)
            continue
        zh = hashlib.sha256(z.read_bytes()).hexdigest()[:16]
        dest = d / zh
        if dest.exists() or f"{d.name}/{zh}" in dropped:
            shutil.rmtree(tmp, ignore_errors=True)
            continue
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():  # 경로 탈출 방지
                if n.startswith("/") or ".." in Path(n).parts:
                    raise RuntimeError(f"bad zip member {n} in {ref}")
            dest.mkdir(parents=True)
            zf.extractall(dest)
        shutil.rmtree(tmp, ignore_errors=True)
        dedupe(dest)
        log(f"new output {ref} -> {dest.relative_to(ROOT)}")


BLOBS = H / "blobs"


def dedupe(root: Path, min_size: int = 1 << 20) -> None:
    """1MB 이상 파일을 내용 해시 저장소의 하드링크로 바꿔 같은 회로를 한 번만 저장한다."""
    BLOBS.mkdir(parents=True, exist_ok=True)
    for f in root.rglob("*"):
        if not f.is_file() or f.is_symlink() or f.stat().st_size < min_size or f.stat().st_nlink > 1:
            continue
        h = hashlib.sha256()
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        blob = BLOBS / h.hexdigest()
        if blob.exists():
            tmp = f.with_name(f.name + ".lnk")
            os.link(blob, tmp)
            os.replace(tmp, f)
        else:
            os.link(f, blob)


def prune(keep_sources: set[str], drop_latest: bool = False) -> None:
    """keep 에 없는 스냅샷을 지우고, 안 쓰는 blob 을 지운다.
    drop_latest=False 면 커널의 최신 스냅샷은 남긴다 (기존 동작). True 면 최신도 지우고 DROPPED 에 적어
    다음 다운로드에서 다시 풀지 않는다 (검증 결과는 verify_cache 에 남음). 2026-11-14 감독: 디스크 9GB 위기."""
    dropped = load_json(DROPPED, {})
    for kdir in (H / "kernels").glob("*"):
        if not kdir.is_dir():
            continue
        if kdir.suffix == ".tmp":
            shutil.rmtree(kdir, ignore_errors=True)
            continue
        snaps = sorted((p for p in kdir.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
        for s in (snaps if drop_latest else snaps[:-1]):
            if str(s.relative_to(ROOT)) not in keep_sources:
                shutil.rmtree(s, ignore_errors=True)
                if s == snaps[-1]:
                    dropped[f"{kdir.name}/{s.name}"] = dt.datetime.now().isoformat(timespec="seconds")
                log(f"pruned {s.relative_to(ROOT)}{' (latest, dropped)' if s == snaps[-1] else ''}")
    DROPPED.write_text(json.dumps(dropped, indent=1))
    for b in BLOBS.glob("*") if BLOBS.exists() else []:
        if b.stat().st_nlink == 1:
            b.unlink()


def candidate_dirs() -> list[Path]:
    dirs = [p for p in (H / "kernels").glob("*/*") if p.is_dir()]
    dirs += [p for p in (ROOT / "outputs" / "candidates").glob("*") if p.is_dir()]
    dirs.append(ROOT / "outputs" / "public_somejoint" / "sub")
    return [d for d in dirs if d.exists()]


def build_zip(choice: dict[str, list[Path]], out: Path) -> Path:
    shutil.rmtree(out, ignore_errors=True)
    (out / "dfthcsos").mkdir(parents=True)
    for task, files in choice.items():
        for f in files:
            dst = out / ("dfthcsos" if task == "dfthcsos" else "") / f.name
            shutil.copy2(f, dst)
    # 대회 규칙: 제출 파일명은 반드시 submission.zip (아니면 CreateSubmission 400)
    z = out.parent / f"{out.name}_zip" / "submission.zip"
    z.parent.mkdir(parents=True, exist_ok=True)
    z.unlink(missing_ok=True)
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(out).as_posix())
    return z


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--no-submit", action="store_true")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--baseline-submit", action="store_true", help="GM 이 LB best 보다 높으면 하루 1회 기준점 제출")
    ap.add_argument("--supervisor-baseline", action="store_true",
                    help="감독용 (08:30 KST = UTC 하루 끝): 기준점 하루 1회 한도만 무시하고 같은 조건으로 1회 제출 (07:00 harvest 가 한도에 막힌 개선)")
    ap.add_argument("--daily-minimum", action="store_true", help="그날(UTC) 제출이 0개면 현재 best 를 1회 제출")
    a = ap.parse_args()
    H.mkdir(parents=True, exist_ok=True)

    if not a.skip_download:
        download_kernels(a.top)
    for kdir in (H / "kernels").glob("*/*"):
        if kdir.is_dir():
            dedupe(kdir)

    cache = load_json(CACHE, {})
    exclude = load_json(EXCLUDE, {})
    state = load_json(STATE, {"best_gm": 24.56271, "submits": {}})
    baseline, _, sub_rows = lb_baseline(state, exclude)  # LB 피드백 → 제외 목록 갱신이 후보 선택보다 먼저
    lb_adj = load_json(LB_ADJ, {})
    cands: dict[str, list[tuple[float, list[Path], str]]] = {t: [] for t in REF}
    for d in candidate_dirs():
        for task in REF:
            files = task_files(d, task)
            if not files:
                continue
            if f"{task}:{sha_files(files)}" in exclude:
                continue
            e = verify_task(task, files, cache)
            if e["status"] != "PASS" or not e["cost"]:
                continue
            cost = max(e["cost"], lb_adj.get(f"{task}:{sha_files(files)}", 0.0))
            cands[task].append((cost, files, str(d.relative_to(ROOT))))
    # dqi: 비용 순으로 salt 를 늘려 검증, 검증된 최선이 다음 미검증 후보보다 싸면 멈춘다
    hardened: list[tuple[float, list[Path], str]] = []
    pool = sorted(cands["dqi"], key=lambda c: c[0])
    for c in pool[:ROBUST_TOP]:
        if hardened and min(hardened, key=lambda h: h[0])[0] <= c[0]:
            break
        e = harden("dqi", c[1], cache)
        if e["status"] == "PASS":
            hardened.append((max(e["cost"], lb_adj.get(f"dqi:{sha_files(c[1])}", 0.0)), c[1], c[2]))
    cands["dqi"] = hardened + pool[ROBUST_TOP:] if hardened else pool[ROBUST_TOP:]
    lb_ok = load_json(LB_OK, {})
    proven = [c for c in sorted(cands["dqi"], key=lambda c: c[0]) if f"dqi:{sha_files(c[1])}" in lb_ok]
    if not proven:  # LB 확인 dqi 가 harden 상위권 밖이면 따로 찾는다
        proven = sorted((c for c in pool if f"dqi:{sha_files(c[1])}" in lb_ok), key=lambda c: c[0])
    if proven:
        p = proven[0]
        cands["dqi"] = [p] + [c for c in cands["dqi"] if c[0] < p[0] * (1 - DQI_UNPROVEN_MARGIN)]
        log(f"dqi LB-proven {p[2]} cost {p[0]:.6g}; unproven cheaper by >{DQI_UNPROVEN_MARGIN:.2%}: {len(cands['dqi']) - 1}")
    best: dict[str, tuple[float, list[Path], str]] = {}
    for task in REF:
        if cands[task]:
            best[task] = min(cands[task], key=lambda c: c[0])
    if len(best) < 3:
        log(f"missing tasks: {set(REF) - set(best)}")
        return

    keep = {best[t][2] for t in REF}
    for h in state.get("history", [])[-3:]:  # 최근 제출 출처는 LB 확인/복구용으로 남긴다
        keep |= set(h.get("sources", {}).values())
    keep |= set(load_json(LB_OK, {}).values())  # LB 확인 회로의 출처는 지우지 않는다
    for t in REF:  # best 가 LB 로 제외될 때를 대비해 과제별 상위 후보 출처도 남긴다
        keep |= {c[2] for c in sorted(cands[t], key=lambda c: c[0])[:KEEP_TOP_PER_TASK]}
    prune(keep, drop_latest=free_gb() < 2 * DISK_MIN_GB)
    ratios = {t: REF[t] / best[t][0] for t in REF}
    gm = math.prod(ratios.values()) ** (1 / 3)
    for t in REF:
        log(f"best {t}: ratio {ratios[t]:.4f} from {best[t][2]}")
    log(f"portfolio local GM {gm:.5f}")

    now_utc = dt.datetime.now(dt.timezone.utc)
    today = now_utc.date().isoformat()
    combo = sorted(f"{t}:{sha_files(best[t][1])}" for t in REF)
    same_combo = any(sorted(h.get("keys", [])) == combo for h in state.get("history", []))
    # 수동 제출(감독·대화 세션)도 설명에 "GM xx.xxxxx" 를 넣으므로 같은 GM 이면 같은 조합으로 본다
    same_gm = any(f"GM {gm:.5f}" in r.get("description", "") for r in (sub_rows or []))
    n_kaggle = sum(1 for r in sub_rows if r.get("date", "").startswith(today)) if sub_rows is not None else None
    n_base = state.setdefault("baseline_submits", {}).get(today, 0)
    # 07:00 KST (22 UTC) 실행은 UTC 하루의 마지막 harvest 라 19:00 KST 기준점과 같은 날로 묶여 막혔다.
    # 감독 --supervisor-baseline 에만 기대지 않도록 늦은 실행에는 1회 더 허용 (2026-11-13 감독)
    base_cap = MAX_BASELINE_PER_DAY + (1 if now_utc.hour >= DAILY_MIN_UTC_HOUR else 0)
    improved = gm > baseline + MIN_GAIN
    log(f"submit check: GM {gm:.5f} vs baseline {baseline:.5f} (improved={improved}), same_combo={same_combo or same_gm}, "
        f"kaggle today(UTC {today})={n_kaggle}, harvest baseline today={n_base}/{base_cap}")
    reason = None
    if a.baseline_submit and improved and not (same_combo or same_gm) and n_base < base_cap \
            and n_kaggle is not None and n_kaggle < DAILY_CAP:
        reason = "baseline"
    elif a.supervisor_baseline and improved and not (same_combo or same_gm) \
            and n_kaggle is not None and n_kaggle < DAILY_CAP:
        reason = "supervisor-baseline"  # 07:00(22 UTC) harvest 는 19:00(10 UTC) 와 같은 UTC 날이라 한도에 막힌다 (2026-11-09 감독)
    elif a.daily_minimum and n_kaggle == 0 and now_utc.hour >= DAILY_MIN_UTC_HOUR:
        reason = "daily-min"  # 그날 낸 게 없으면 현재 best 를 무조건 1회 (2026-11-07 사용자 지시)
    if reason is None:
        if not improved:
            log(f"no improvement over baseline {baseline:.5f} (LB best / pending)")
        if a.daily_minimum and n_kaggle is None:
            log("daily-minimum: Kaggle 제출 목록 조회 실패 → 내지 않음")
        return
    z = build_zip({t: best[t][1] for t in REF}, H / "best")
    if a.no_submit:
        log(f"would submit [{reason}] {z} (GM {gm:.5f}); skipped (no-submit)")
        return
    msg = ("supervisor" if reason == "supervisor-baseline" else "auto-harvest") + " GM %.5f | " % gm + " ".join(f"{t}={ratios[t]:.3f}" for t in REF) + f" [{reason}]"
    r = subprocess.run(["kaggle", "competitions", "submit", "-c", COMP, "-f", str(z), "-m", msg],
                       capture_output=True, text=True)
    ok = "Successfully" in r.stdout
    log(f"submit {'OK' if ok else 'FAILED'}: {msg} {'' if ok else r.stdout[-300:] + r.stderr[-300:]}")
    if ok:
        state["best_gm"] = max(state.get("best_gm", 0.0), gm)
        state["submits"][today] = state["submits"].get(today, 0) + 1
        if reason == "baseline":
            state["baseline_submits"][today] = n_base + 1
        state.setdefault("history", []).append({"time": dt.datetime.now().isoformat(timespec="seconds"),
                                                "gm": gm, "ratios": ratios, "reason": reason,
                                                "sources": {t: best[t][2] for t in REF}, "keys": combo})
        STATE.write_text(json.dumps(state, indent=1))
        own = any(best[t][2].startswith("outputs/candidates") for t in REF)
        memo = {"baseline": "기준점 제출 (LB best 초과)", "supervisor-baseline": "감독 기준점 제출 (07:00 harvest 가 하루 1회 한도에 막힌 개선)", "daily-min": "일일 최소 제출 (그날 제출 0개)"}[reason]
        memo += ", 자체 후보 포함" if own else ", 공개 조합만 — 개선 작업 아님"
        with (ROOT / "EXPERIMENTS.md").open("a") as f:
            f.write(f"| {today} | harvest | 자동 포트폴리오 " + ", ".join(f"{t}←{best[t][2]}" for t in REF)
                    + f" | {gm:.5f} | (대기) | {memo} |\n")

if __name__ == "__main__":
    main()
