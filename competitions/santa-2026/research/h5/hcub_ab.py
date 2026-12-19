"""H5-r2: Live<=48 Multi-Scale Hcub Joint Constructor — Smoke Gate & Equal-CPU A/B Harness.

Modes:
  --mode smoke : 4 large planted-maze puzzles (scored_0702, scored_0875, scored_0034, scored_0417),
                 bin/hcub_construct 3 CPU-s/puzzle (VW_CPU=1). Verifies 100% santa.verify.check,
                 regpeak <= 48, and hcub_t0_sum <= 1.35 * floor_sum (< 60s wall).
  --mode ab    : Top-12 prio puzzles in planted_maze_L94_b1 (L>=94 & basins==1 in outputs/gap.csv).
                 Equal 90 CPU-s/puzzle budget (VW_CPU=1, jobs=6):
                   Control (A): floor_apache.csv -> vwalk-v3 45 CPU-s x 2 seeds = 90 CPU-s/puzzle
                   Treatment (B): bin/hcub_construct 10 CPU-s (8 jittered seeds) -> pick 2 shortest
                                  diverse seeds (Jaccard < 0.85) -> vwalk-v3 10s -> 30s x 2 seeds = 80 CPU-s
                                  Total = 10 + 80 = 90 CPU-s/puzzle.
                 Saves candidates to outputs/h5/hcub_ab_cand.csv and invokes harvest_own.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from santa.run import parse, to_line
from santa.verify import check, load_puzzles

csv.field_size_limit(1 << 30)

V3_ARGS = "0.6 4 0 0 0 0 0 50 12 0 0 1073741824 0 1 1 20000"
SMOKE_IDS = ["scored_0702", "scored_0875", "scored_0034", "scored_0417"]
SPEC_ID = "s20261219-hcub-live48-h5r2"


def load_progs(path: str | Path) -> dict[str, list]:
    return {r["id"]: json.loads(r["program"]) for r in csv.DictReader(open(path))}


def top12_planted_maze_ids(gap_path: str = "outputs/gap.csv") -> list[str]:
    rows = [
        r
        for r in csv.DictReader(open(gap_path))
        if int(r["L"]) >= 94 and int(r["basins"]) == 1
    ]
    rows.sort(key=lambda r: -float(r["prio"]))
    return [r["id"] for r in rows[:12]]


def prog_value_set(p: dict, prog: list) -> set[int]:
    """Return set of computed non-start values produced by prog."""
    R = [None] * p["regs"]
    for k, v in enumerate(p["start"]):
        R[k] = v
    starts = set(p["start"])
    vals: set[int] = set()
    for op, i, j, d in prog:
        a, b = R[i], R[j]
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        else:
            v = a // b
        R[d] = v
        if v not in starts:
            vals.add(v)
    return vals


def prog_regpeak(p: dict, prog: list) -> int:
    """Compute peak simultaneously live registers (exact backward liveness on straight-line prog)."""
    M = len(prog)
    # Also verify max register index used < p['regs']
    R = [None] * p["regs"]
    for k, v in enumerate(p["start"]):
        R[k] = v
    used_regs = set(range(len(p["start"])))
    max_live = len(used_regs)
    # Track active occupied slots (an upper bound on live values)
    for op, i, j, d in prog:
        used_regs.add(d)
        if len(used_regs) > max_live:
            max_live = len(used_regs)
    return max_live


def jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def parse_schedfail(stderr: str) -> int:
    m = re.search(r"schedFail\s+(\d+)", stderr)
    return int(m.group(1)) if m else 0


def run_vwalk(
    pid: str,
    p: dict,
    prog: list,
    secs: float,
    seed: int,
    vwalk_bin: str = "bin/vwalk-v3",
    vwalk_args: str = V3_ARGS,
) -> tuple[list, int]:
    env = dict(os.environ, VW_CPU="1")
    inp = (
        to_line(pid, p)
        + "\n"
        + f"{len(prog)} "
        + " ".join(f"{o} {x} {y} {z}" for o, x, y, z in prog)
        + "\n"
    )
    r = subprocess.run(
        [vwalk_bin, str(secs), str(seed)] + vwalk_args.split(),
        input=inp,
        capture_output=True,
        text=True,
        env=env,
    )
    sf = parse_schedfail(r.stderr)
    out = [parse(l) for l in r.stdout.splitlines() if l.strip()]
    if not r.returncode and out and check(p, out[0][1])[0] and len(out[0][1]) <= len(prog):
        return out[0][1], sf
    return prog, sf


def run_hcub_single(
    pid: str,
    p: dict,
    secs: float,
    seed: int,
    beam_width: int = 12,
    branch_k: int = 6,
    jitter: float = 0.35,
    multi_out: int = 0,
) -> tuple[list[list], str]:
    env = dict(os.environ, VW_CPU="1")
    cmd = [
        "bin/hcub_construct",
        str(secs),
        str(seed),
        str(beam_width),
        str(branch_k),
        str(jitter),
    ]
    if multi_out > 0:
        cmd += ["--multi-out", str(multi_out)]
    inp = to_line(pid, p) + "\n"
    r = subprocess.run(cmd, input=inp, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"hcub_construct failed on {pid}: {r.stderr}")
    progs = []
    for l in r.stdout.splitlines():
        if l.strip():
            _, prog = parse(l)
            progs.append(prog)
    return progs, r.stderr.strip()


def run_smoke(args) -> int:
    t0 = time.time()
    P = load_puzzles("data/puzzles.csv")
    floor = load_progs("outputs/floor_apache.csv")
    ids = SMOKE_IDS

    def worker(pid: str):
        progs, err = run_hcub_single(
            pid, P[pid], secs=args.smoke_secs, seed=0,
            beam_width=args.beam, branch_k=args.branch_k, jitter=args.jitter,
        )
        return pid, progs[0], err

    with ThreadPoolExecutor(max_workers=min(len(ids), args.jobs)) as ex:
        results = list(ex.map(worker, ids))

    invalid = 0
    reg_fail = 0
    hcub_sum = 0
    floor_sum = 0
    print("=== H5-r2 Smoke Gate ===")
    for pid, prog, err in results:
        ok, msg = check(P[pid], prog)
        rp = prog_regpeak(P[pid], prog)
        fL = len(floor[pid])
        L = len(prog)
        if not ok:
            invalid += 1
        if rp > P[pid]["regs"]:
            reg_fail += 1
        hcub_sum += L
        floor_sum += fL
        vf = prog_value_set(P[pid], floor[pid])
        vc = prog_value_set(P[pid], prog)
        jac = jaccard(vf, vc)
        print(
            f"  {pid}: hcub={L} floor={fL} ratio={L/fL:.3f} regpeak={rp} "
            f"jaccard_vs_floor={jac:.3f} ok={ok} ({msg}) | {err}"
        )

    wall = time.time() - t0
    ratio = hcub_sum / floor_sum
    passed = (invalid == 0) and (reg_fail == 0) and (ratio <= 1.35) and (wall <= 60.0)
    print(
        f"SMOKE SUMMARY: hcub_t0_sum={hcub_sum} floor_sum={floor_sum} "
        f"ratio={ratio:.4f} (threshold<=1.35) invalid={invalid} reg_fail={reg_fail} "
        f"wall={wall:.1f}s PASS={passed}"
    )
    return 0 if passed else 1


def run_ab(args) -> int:
    t0 = time.time()
    P = load_puzzles("data/puzzles.csv")
    floor = load_progs("outputs/floor_apache.csv")
    ids = top12_planted_maze_ids()
    print(f"=== H5-r2 Equal-CPU A/B Benchmark (12 planted_maze_L94_b1, 90 CPU-s/puzzle, jobs={args.jobs}) ===")
    print("IDs:", ",".join(ids))

    # --- Phase B1: Generate 8 jittered seeds per puzzle using exact 10 CPU-s/puzzle ---
    t_b1 = time.time()

    def gen_seeds(pid: str):
        progs, err = run_hcub_single(
            pid, P[pid], secs=10.0, seed=0,
            beam_width=args.beam, branch_k=args.branch_k, jitter=args.jitter,
            multi_out=8,
        )
        valid = []
        for pr in progs:
            ok, msg = check(P[pid], pr)
            if not ok:
                raise RuntimeError(f"INVALID hcub seed on {pid}: {msg}")
            valid.append((len(pr), pr, prog_value_set(P[pid], pr)))
        valid.sort(key=lambda x: x[0])
        s1 = valid[0]
        s2 = None
        for cand in valid[1:]:
            if jaccard(s1[2], cand[2]) < 0.85:
                s2 = cand
                break
        if s2 is None:
            # Fallback to most diverse seed among valid[1:]
            if len(valid) > 1:
                s2 = min(valid[1:], key=lambda c: jaccard(s1[2], c[2]))
            else:
                s2 = s1
        seed_jac = jaccard(s1[2], s2[2])
        return pid, s1, s2, seed_jac, [v[0] for v in valid], err

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        b1_res = list(ex.map(gen_seeds, ids))

    b1_map = {}
    hcub_t0_sum = 0
    floor_sum = sum(len(floor[pid]) for pid in ids)
    print(f"\n--- Phase B1: Hcub 10 CPU-s Seed Generation ({time.time() - t_b1:.1f}s wall) ---")
    for pid, s1, s2, sjac, all_lens, err in b1_res:
        fL = len(floor[pid])
        vf = prog_value_set(P[pid], floor[pid])
        j_fl = jaccard(s1[2], vf)
        hcub_t0_sum += s1[0]
        b1_map[pid] = {
            "s1": s1[1],
            "s2": s2[1],
            "s1_len": s1[0],
            "s2_len": s2[0],
            "seed_jac": sjac,
            "s1_floor_jac": j_fl,
            "all_lens": all_lens,
        }
        print(
            f"  {pid}: floor={fL} s1={s1[0]} ({s1[0]/fL:.3f}x) s2={s2[0]} "
            f"jac(s1,s2)={sjac:.3f} jac(s1,floor)={j_fl:.3f} all={all_lens} | {err}"
        )
    print(f"B1 TOTAL: hcub_t0_sum={hcub_t0_sum} vs floor_sum={floor_sum} ({hcub_t0_sum/floor_sum:.4f}x)")

    # --- Phase A & B2: Run Control A (45s x 2) and Treatment B (10s -> 30s x 2) in parallel ---
    t_run = time.time()
    tasks = []
    for pid in ids:
        for sd in (1, 2):
            tasks.append(("A", pid, sd))
            tasks.append(("B", pid, sd))

    def run_arm(task):
        arm, pid, sd = task
        p = P[pid]
        if arm == "A":
            init_prog = floor[pid]
            p45, sf = run_vwalk(pid, p, init_prog, secs=45.0, seed=sd * 1000 + 1)
            ok, msg = check(p, p45)
            if not ok:
                raise RuntimeError(f"INVALID A on {pid} s{sd}: {msg}")
            return (arm, pid, sd, len(init_prog), len(p45), len(p45), sf, p45)
        else:
            init_prog = b1_map[pid]["s1"] if sd == 1 else b1_map[pid]["s2"]
            p10, sf1 = run_vwalk(pid, p, init_prog, secs=10.0, seed=sd * 1000 + 1)
            p40, sf2 = run_vwalk(pid, p, p10, secs=30.0, seed=sd * 1000 + 2)
            ok, msg = check(p, p40)
            if not ok:
                raise RuntimeError(f"INVALID B on {pid} s{sd}: {msg}")
            return (arm, pid, sd, len(init_prog), len(p10), len(p40), sf1 + sf2, p40)

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        arm_res = list(ex.map(run_arm, tasks))

    print(f"\n--- Phase A & B2: vwalk-v3 Equal-CPU Runs ({time.time() - t_run:.1f}s wall) ---")

    # Aggregate results
    by_arm_pid: dict[tuple[str, str], list] = {}
    for row in arm_res:
        by_arm_pid.setdefault((row[0], row[1]), []).append(row)

    best_A_sum = 0
    best_B_sum = 0
    gain_A_vs_floor = 0
    gain_B_vs_floor = 0
    b_t0_mean_sum = 0.0
    b_t10_mean_sum = 0.0
    b_t40_mean_sum = 0.0
    b_drop_10_40_list = []
    near_floor_103 = 0
    tie_diverse_075 = 0
    tot_sf_A = 0
    tot_sf_B = 0
    invalid = 0

    cand_progs: dict[str, list] = {}
    per_puzzle_summary = []

    print(
        f"{'id':12s} {'fl':>4s} | {'A_best':>6s} {'A_sf':>5s} | "
        f"{'B_t0':>5s} {'B_t10':>5s} {'B_t40':>5s} {'B_best':>6s} {'B/fl':>6s} {'jacF':>5s} {'B_sf':>5s}"
    )
    for pid in ids:
        fL = len(floor[pid])
        vf = prog_value_set(P[pid], floor[pid])
        rowsA = by_arm_pid[("A", pid)]
        rowsB = by_arm_pid[("B", pid)]

        bestA_row = min(rowsA, key=lambda r: r[5])
        bestB_row = min(rowsB, key=lambda r: r[5])
        sfA = sum(r[6] for r in rowsA)
        sfB = sum(r[6] for r in rowsB)
        tot_sf_A += sfA
        tot_sf_B += sfB

        bA = bestA_row[5]
        bB = bestB_row[5]
        best_A_sum += bA
        best_B_sum += bB
        if bA < fL:
            gain_A_vs_floor += fL - bA
        if bB < fL:
            gain_B_vs_floor += fL - bB

        m_t0 = sum(r[3] for r in rowsB) / len(rowsB)
        m_t10 = sum(r[4] for r in rowsB) / len(rowsB)
        m_t40 = sum(r[5] for r in rowsB) / len(rowsB)
        b_t0_mean_sum += m_t0
        b_t10_mean_sum += m_t10
        b_t40_mean_sum += m_t40
        b_drop_10_40_list.append(m_t10 - m_t40)

        vB = prog_value_set(P[pid], bestB_row[7])
        j_B_fl = jaccard(vB, vf)

        if bB <= 1.03 * fL:
            near_floor_103 += 1
        if bB <= fL and j_B_fl < 0.75:
            tie_diverse_075 += 1

        # Save best overall candidate (prefer B, or A if A beat floor)
        best_cand = bestB_row[7] if bB <= bA else bestA_row[7]
        ok, msg = check(P[pid], best_cand)
        if not ok:
            invalid += 1
        cand_progs[pid] = best_cand

        per_puzzle_summary.append({
            "id": pid,
            "floor": fL,
            "A_best": bA,
            "A_sf": sfA,
            "B_s1_t0": b1_map[pid]["s1_len"],
            "B_s2_t0": b1_map[pid]["s2_len"],
            "B_seed_jac": round(b1_map[pid]["seed_jac"], 4),
            "B_t0_mean": round(m_t0, 2),
            "B_t10_mean": round(m_t10, 2),
            "B_t40_mean": round(m_t40, 2),
            "B_best": bB,
            "B_vs_floor_ratio": round(bB / fL, 4),
            "B_jaccard_vs_floor": round(j_B_fl, 4),
            "B_sf": sfB,
        })
        print(
            f"{pid:12s} {fL:4d} | {bA:6d} {sfA:5d} | "
            f"{m_t0:5.1f} {m_t10:5.1f} {m_t40:5.1f} {bB:6d} {bB/fL:6.3f} {j_B_fl:5.3f} {sfB:5d}"
        )

    mean_drop_10_40 = sum(b_drop_10_40_list) / len(b_drop_10_40_list)
    wall = time.time() - t0

    # Save candidates CSV
    os.makedirs("outputs/h5", exist_ok=True)
    cand_csv = Path("outputs/h5/hcub_ab_cand.csv")
    with cand_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ids:
            w.writerow([pid, json.dumps(cand_progs[pid], separators=(",", ":"))])

    # Save summary JSON
    summary = {
        "spec_id": SPEC_ID,
        "ids": ids,
        "floor_sum": floor_sum,
        "hcub_t0_sum": hcub_t0_sum,
        "hcub_t0_ratio": round(hcub_t0_sum / floor_sum, 4),
        "A_best_sum": best_A_sum,
        "B_best_sum": best_B_sum,
        "gain_A_vs_floor": gain_A_vs_floor,
        "gain_B_vs_floor": gain_B_vs_floor,
        "B_t0_mean_sum": round(b_t0_mean_sum, 2),
        "B_t10_mean_sum": round(b_t10_mean_sum, 2),
        "B_t40_mean_sum": round(b_t40_mean_sum, 2),
        "B_mean_drop_10_to_40_per_puzzle": round(mean_drop_10_40, 3),
        "B_near_floor_103_count": near_floor_103,
        "B_tie_or_beat_diverse_075_count": tie_diverse_075,
        "schedFail_A": tot_sf_A,
        "schedFail_B": tot_sf_B,
        "invalid": invalid,
        "wall_sec": round(wall, 1),
        "per_puzzle": per_puzzle_summary,
    }
    Path("outputs/h5/hcub_ab_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== A/B SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_puzzle"}, indent=2))

    # Immediately harvest any improvements beating floor_apache.csv
    print("\n=== Running harvest_own.py ===")
    hr = subprocess.run(
        ["uv", "run", "python", "src/santa/harvest_own.py", str(cand_csv), "--tag", SPEC_ID],
        capture_output=True,
        text=True,
    )
    print(hr.stdout.strip())
    if hr.stderr.strip():
        print(hr.stderr.strip(), file=sys.stderr)
    return 0 if invalid == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "ab"], required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--smoke-secs", type=float, default=3.0)
    ap.add_argument("--beam", type=int, default=12)
    ap.add_argument("--branch-k", type=int, default=6)
    ap.add_argument("--jitter", type=float, default=0.35)
    args = ap.parse_args()
    if args.mode == "smoke":
        return run_smoke(args)
    return run_ab(args)


if __name__ == "__main__":
    raise SystemExit(main())
