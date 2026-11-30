"""새 chem 테이블 (submission npz) → pi-gauge 고정 → 회로 0–14 자체 컴파일 → 제출 폴더 + 공식 verify.

gauge 목표: 공개 해의 열 유형을 따른다 (열마다 helper 패턴 truth(QUADS[col%5]) 또는 0).
회로 파라미터: k=0 uncoded blocks 3,7,11/5,13,15/6,14,1/9,10,2/12,4,8 (z 13x5), k=1..3 uncoded
blocks 1,5,8/2,10,11/3,4,9/6,12,13/7,14,15 (z 13x5), k>=4 coded z 4,5,4,4,0 (실패 시 여유 z 로 재시도).
Usage: uv run python src/chem_compile_all.py <sub.npz> <outdir> [--jobs 4] [--verify]
"""
import argparse, os, subprocess, sys, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PUB = ROOT / "outputs/harvest/kernels/seshurajup__quantum-circuits-3-tasks-lb-23-9062/851a9940c9284dac/dfthcsos/submission.npz"
QUADS = (3, 5, 6, 9, 10)
UNC0 = "3,7,11/5,13,15/6,14,1/9,10,2/12,4,8"
UNC = "1,5,8/2,10,11/3,4,9/6,12,13/7,14,15"


def gauge_target(A):
    from chem_gauge import gword
    pw = np.load(PUB)["angle_words"]; pg = gword(pw)
    xs = np.arange(A)
    tgt = np.zeros((A, 75), np.int64)
    for col in range(75):
        m = QUADS[col % 5]
        helper_pub = ((np.arange(len(pw)) & m) == m).astype(np.int64)
        if np.array_equal(pg[:, col], helper_pub):
            tgt[:, col] = ((xs & m) == m)
        else:
            assert not pg[:, col].any(), col
    return tgt


def regauge_sub(src, dst):
    from chem_gauge import regauge, check_same, gword
    d = dict(np.load(src)); w = d["angle_words"]; e = d["tree_edges"]
    tgt = gauge_target(len(w))
    w2 = regauge(w, e, tgt)
    assert check_same(w, w2, e) < 1e-9 and ((w2 & 1) == (w & 1)).all() and (gword(w2) == tgt).all()
    d["angle_words"] = w2
    np.savez(dst, **d)
    return len(w)


def compile_one(npz, k, work, env):
    py = ["uv", "run", "python"]
    plan = work / f"plan_k{k}.pkl"; out = work / f"angle_k_{k}.kmb"; log = open(work / f"k{k}.log", "w")
    if k == 0:
        trials = [["13,13,13,13,13", "--uncoded", "--blocks", UNC0]]
    elif k <= 3:
        trials = [["13,13,13,13,13", "--uncoded", "--blocks", UNC]]
    else:
        trials = [["4,5,4,4,0"], ["5,5,4,4,0"], ["5,5,5,4,0"], ["5,5,5,5,1"]]
    for tr in trials:
        r = subprocess.run(py + [str(ROOT / "src/joint_search2.py"), str(npz), str(k), *tr, "--out", str(plan)],
                           cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode == 0 and plan.exists():
            r2 = subprocess.run(py + [str(ROOT / "src/loader_joint_cli.py"), str(npz), str(k), str(plan), str(out)],
                                cwd=ROOT, env=env, capture_output=True, text=True)
            log.write(r2.stdout + r2.stderr); log.flush()
            if out.exists():
                return k, r2.stdout.strip().splitlines()[-1] if r2.stdout else "ok"
        plan.unlink(missing_ok=True)
    return k, "FAIL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sub"); ap.add_argument("outdir"); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--verify", action="store_true"); ap.add_argument("--only", default=None)
    a = ap.parse_args()
    out = Path(a.outdir).resolve(); dd = out / "dfthcsos"; dd.mkdir(parents=True, exist_ok=True)
    work = out / "work"; work.mkdir(exist_ok=True)
    npz = dd / "submission.npz"
    A = regauge_sub(a.sub, npz)
    env = dict(os.environ, VQCC_A=str(A), OMP_NUM_THREADS="1")
    ks = [int(x) for x in a.only.split(",")] if a.only else list(range(15))
    with ThreadPoolExecutor(a.jobs) as ex:
        for k, msg in ex.map(lambda k: compile_one(npz, k, work, env), ks):
            print(f"k={k}: {msg}", flush=True)
    for k in ks:
        f = work / f"angle_k_{k}.kmb"
        if f.exists():
            shutil.copy(f, dd / f.name)
    if a.verify:
        subprocess.run(["bash", str(ROOT / "scripts/verify_all.sh"), str(out), str(out / "verify"), "dfthcsos"], cwd=ROOT)
        print((out / "verify/dfthcsos.json").read_text()[:2000])


if __name__ == "__main__":
    main()
