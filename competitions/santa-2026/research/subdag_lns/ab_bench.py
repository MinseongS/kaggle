"""Smoke test and fixed-CPU A/B benchmark for bin/subdag_lns vs bin/vwalk-v3.

Usage:
  uv run python research/subdag_lns/ab_bench.py --mode smoke
  python3 ../../scripts/bench_lock.py uv run python research/subdag_lns/ab_bench.py --mode ab
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from santa.run import parse, to_line
from santa.verify import check, load_puzzles

csv.field_size_limit(1 << 30)

SPEC_ID = "s20261219-subdag-live48-lns"
SUBDAG_BIN = ROOT / "bin" / "subdag_lns"
VWALK_V3_BIN = ROOT / "bin" / "vwalk-v3"
VWALK_V3_ARGS = [
    "0.6", "4", "0", "0", "0", "0", "0",
    "50", "12", "0", "0", "1073741824", "0", "1", "1", "20000",
]
SUBDAG_ARGS = ["9", "0.25", "400"]

SMOKE_IDS = ["scored_0628", "scored_0422", "scored_0875", "scored_0855"]


def load_progs(path: Path) -> dict[str, list]:
    return {r["id"]: json.loads(r["program"]) for r in csv.DictReader(path.open())}


def save_progs(path: Path, progs: dict[str, list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in sorted(progs):
            w.writerow([pid, json.dumps(progs[pid], separators=(",", ":"))])


def fmt_prog_input(pid: str, puz: dict, prog: list) -> str:
    header = to_line(pid, puz)
    body = f"{len(prog)} " + " ".join(f"{o} {a} {b} {d}" for o, a, b, d in prog)
    return header + "\n" + body + "\n"


def run_solver_single(
    binary: Path,
    secs: float,
    seed: int,
    extra_args: list[str],
    pid: str,
    puz: dict,
    init_prog: list,
) -> tuple[str, list, str]:
    env = dict(os.environ)
    env["VW_CPU"] = "1"
    cmd = [str(binary), f"{secs}", str(seed)] + extra_args
    inp = fmt_prog_input(pid, puz, init_prog)
    r = subprocess.run(cmd, input=inp, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"{binary.name} failed on {pid} (rc={r.returncode}): {r.stderr[-1000:]}")
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"{binary.name} produced empty stdout on {pid}: {r.stderr[-500:]}")
    out_pid, out_prog = parse(lines[-1])
    if out_pid != pid:
        raise RuntimeError(f"PID mismatch: expected {pid}, got {out_pid}")
    return out_pid, out_prog, r.stderr.strip()


def run_batch(
    binary: Path,
    secs: float,
    seed_base: int,
    extra_args: list[str],
    ids: list[str],
    puzzles: dict[str, dict],
    init_progs: dict[str, list],
    jobs: int,
) -> tuple[dict[str, list], dict[str, str], int]:
    res: dict[str, list] = {}
    logs: dict[str, str] = {}
    invalid = 0

    def task(idx_pid: tuple[int, str]):
        idx, pid = idx_pid
        return run_solver_single(binary, secs, seed_base + idx, extra_args, pid, puzzles[pid], init_progs[pid])

    with ThreadPoolExecutor(max_workers=jobs) as ex:
        for pid, prog, err in ex.map(task, list(enumerate(ids))):
            ok, msg = check(puzzles[pid], prog)
            if not ok:
                invalid += 1
                print(f"INVALID [{binary.name}] {pid}: {msg}", file=sys.stderr)
                res[pid] = init_progs[pid]
            else:
                res[pid] = prog
            logs[pid] = err
    return res, logs, invalid


def inject_live_detours(puz: dict, prog: list, max_detours: int = 2) -> tuple[list, int]:
    """Replace up to max_detours live '+' instructions with a live 3-op equivalent detour (+2 ops each).

    For a live instruction ['+', i, j, d] where d != j, pick another live register c != d
    such that R[i] + R[c] <= limit and R[i] + R[c] + R[j] <= limit, and replace with:
        ['+', i, c, d]   # d = A + C
        ['+', d, j, d]   # d = A + C + B
        ['-', d, c, d]   # d = (A + C + B) - C = A + B
    This is NOT dead code: prune_dead cannot remove any of the 3 instructions; genuine
    window resynthesis is required to recover the 1-op computation.
    """
    lim = puz["limit"]
    R: list[int | None] = [None] * puz["regs"]
    for k, v in enumerate(puz["start"]):
        R[k] = v

    # Collect valid detour sites along the original execution
    candidates: list[tuple[int, int]] = []  # (idx, c_reg)
    for idx, (op, i, j, d) in enumerate(prog):
        a, b = R[i], R[j]
        assert a is not None and b is not None
        if op == "+" and d != j and idx >= 5 and idx < len(prog) - 5:
            # Find a small live register c != d
            best_c = None
            best_val = 1 << 64
            for c, cv in enumerate(R):
                if cv is None or c == d:
                    continue
                if a + cv <= lim and a + cv + b <= lim:
                    if cv < best_val:
                        best_val = cv
                        best_c = c
            if best_c is not None:
                candidates.append((idx, best_c))
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        else:
            v = a // b
        R[d] = v

    if not candidates:
        return list(prog), 0

    # Pick well-separated sites
    chosen: list[tuple[int, int]] = []
    step = max(1, len(candidates) // (max_detours + 1))
    for k in range(max_detours):
        cand = candidates[min(len(candidates) - 1, (k + 1) * step)]
        if not chosen or abs(cand[0] - chosen[-1][0]) >= 10:
            chosen.append(cand)
    chosen_map = dict(chosen)

    perturbed: list = []
    injected = 0
    for idx, ins in enumerate(prog):
        if idx in chosen_map:
            op, i, j, d = ins
            c = chosen_map[idx]
            perturbed.append(["+", i, c, d])
            perturbed.append(["+", d, j, d])
            perturbed.append(["-", d, c, d])
            injected += 2
        else:
            perturbed.append(ins)

    ok, msg = check(puz, perturbed)
    if not ok:
        raise RuntimeError(f"Perturbed program failed check: {msg}")
    return perturbed, injected


def ensure_vwalk_v3() -> None:
    if VWALK_V3_BIN.exists():
        return
    VWALK_V3_BIN.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["g++", "-O3", "-std=c++20", "-march=native", str(ROOT / "cpp" / "vwalk.cpp"), "-o", str(VWALK_V3_BIN)]
    subprocess.run(cmd, check=True)


def select_target_18() -> tuple[list[str], list[str], list[str]]:
    rows = list(csv.DictReader((ROOT / "outputs" / "gap.csv").open()))
    regwall = sorted(
        [r for r in rows if int(r["regpeak"]) >= 47],
        key=lambda r: float(r["prio"]),
        reverse=True,
    )[:12]
    regwall_ids = [r["id"] for r in regwall]
    seen = set(regwall_ids)
    fresh = sorted(
        [r for r in rows if int(r["fresh"]) == 1 and r["id"] not in seen],
        key=lambda r: float(r["prio"]),
        reverse=True,
    )[:6]
    fresh_ids = [r["id"] for r in fresh]
    return regwall_ids + fresh_ids, regwall_ids, fresh_ids


def mode_smoke() -> int:
    t0 = time.time()
    puzzles = load_puzzles(str(ROOT / "data" / "puzzles.csv"))
    floor = load_progs(ROOT / "outputs" / "floor_apache.csv")

    if not SUBDAG_BIN.exists():
        raise FileNotFoundError(f"Missing binary: {SUBDAG_BIN}")

    # (a) Synthetic detour recovery test (2 CPU-s each)
    perturbed: dict[str, list] = {}
    injected_ops: dict[str, int] = {}
    for pid in SMOKE_IDS:
        p_prog, inj = inject_live_detours(puzzles[pid], floor[pid], max_detours=2)
        perturbed[pid] = p_prog
        injected_ops[pid] = inj

    syn_out, syn_logs, syn_inv = run_batch(
        SUBDAG_BIN, 2.0, 42, SUBDAG_ARGS, SMOKE_IDS, puzzles, perturbed, jobs=4
    )
    per_syn = {}
    total_recovered = 0
    for pid in SMOKE_IDS:
        rec = len(perturbed[pid]) - len(syn_out[pid])
        total_recovered += rec
        per_syn[pid] = {
            "floor_L": len(floor[pid]),
            "perturbed_L": len(perturbed[pid]),
            "injected": injected_ops[pid],
            "recovered_L": len(syn_out[pid]),
            "recovered_gain": rec,
            "stderr": syn_logs[pid],
        }

    # (b) Original floor integrity test (3 CPU-s each)
    orig_out, orig_logs, orig_inv = run_batch(
        SUBDAG_BIN, 3.0, 142, SUBDAG_ARGS, SMOKE_IDS, puzzles, floor, jobs=4
    )
    per_orig = {}
    orig_gain = 0
    for pid in SMOKE_IDS:
        g = len(floor[pid]) - len(orig_out[pid])
        orig_gain += g
        per_orig[pid] = {
            "floor_L": len(floor[pid]),
            "out_L": len(orig_out[pid]),
            "gain": g,
            "stderr": orig_logs[pid],
        }

    elapsed = time.time() - t0
    total_inv = syn_inv + orig_inv
    passed = (elapsed <= 60.0) and (total_inv == 0) and (total_recovered >= 2)

    summary = {
        "mode": "smoke",
        "elapsed_s": round(elapsed, 2),
        "invalid": total_inv,
        "synthetic_recovered_gain": total_recovered,
        "orig_floor_gain": orig_gain,
        "smoke_passed": passed,
        "synthetic_detail": per_syn,
        "orig_detail": per_orig,
    }
    print(json.dumps(summary, indent=2))
    return 0 if passed else 1


def mode_ab(jobs: int) -> int:
    t0 = time.time()
    ensure_vwalk_v3()
    if not SUBDAG_BIN.exists():
        raise FileNotFoundError(f"Missing binary: {SUBDAG_BIN}")

    puzzles = load_puzzles(str(ROOT / "data" / "puzzles.csv"))
    frontier = load_progs(ROOT / "outputs" / "frontier_20nov.csv")
    floor = load_progs(ROOT / "outputs" / "floor_apache.csv")
    ids, regwall_ids, fresh_ids = select_target_18()
    regwall_set = set(regwall_ids)

    print(f"[AB] Target 18 puzzles: regwall(12)={regwall_ids} fresh(6)={fresh_ids}", flush=True)

    total_invalid = 0
    best_cand_progs: dict[str, list] = {}

    def record_cand(prog_map: dict[str, list]) -> None:
        for pid, prog in prog_map.items():
            if pid not in best_cand_progs or len(prog) < len(best_cand_progs[pid]):
                best_cand_progs[pid] = prog

    # =========================================================================
    # Experiment 1: Calibration from frontier_20nov.csv (15 CPU-s x 1 seed)
    # =========================================================================
    print("[AB] Exp 1: frontier_20nov.csv (15 CPU-s x 1 seed)...", flush=True)
    t1 = time.time()
    e1_ctrl, e1_ctrl_logs, inv = run_batch(
        VWALK_V3_BIN, 15.0, 101, VWALK_V3_ARGS, ids, puzzles, frontier, jobs=jobs
    )
    total_invalid += inv
    print(f"  Exp 1 Control (vwalk-v3 15s) done in {time.time()-t1:.1f}s, invalid={inv}", flush=True)

    t1b = time.time()
    e1_trt, e1_trt_logs, inv = run_batch(
        SUBDAG_BIN, 15.0, 101, SUBDAG_ARGS, ids, puzzles, frontier, jobs=jobs
    )
    total_invalid += inv
    record_cand(e1_trt)
    print(f"  Exp 1 Treatment (subdag_lns 15s) done in {time.time()-t1b:.1f}s, invalid={inv}", flush=True)

    t1c = time.time()
    e1_hyb_mid, _, inv1 = run_batch(
        VWALK_V3_BIN, 7.5, 101, VWALK_V3_ARGS, ids, puzzles, frontier, jobs=jobs
    )
    e1_hyb, e1_hyb_logs, inv2 = run_batch(
        SUBDAG_BIN, 7.5, 201, SUBDAG_ARGS, ids, puzzles, e1_hyb_mid, jobs=jobs
    )
    total_invalid += inv1 + inv2
    record_cand(e1_hyb)
    print(f"  Exp 1 Hybrid (7.5s vwalk + 7.5s subdag) done in {time.time()-t1c:.1f}s, invalid={inv1+inv2}", flush=True)

    def summarize_exp(init_map: dict[str, list], ctrl: dict[str, list], trt: dict[str, list], hyb: dict[str, list]):
        def stats(m: dict[str, list]):
            tot = sum(len(init_map[p]) - len(m[p]) for p in ids)
            rw = sum(len(init_map[p]) - len(m[p]) for p in regwall_ids)
            fr = sum(len(init_map[p]) - len(m[p]) for p in fresh_ids)
            return {"total_gain": tot, "regwall_gain": rw, "fresh_gain": fr}

        def vs_ctrl(m: dict[str, list]):
            wins = [p for p in ids if len(m[p]) < len(ctrl[p])]
            losses = [p for p in ids if len(m[p]) > len(ctrl[p])]
            rw_wins = [p for p in regwall_ids if len(m[p]) < len(ctrl[p])]
            return {
                "strict_wins": len(wins),
                "strict_losses": len(losses),
                "ties": len(ids) - len(wins) - len(losses),
                "regwall_strict_wins": len(rw_wins),
                "win_ids": wins,
            }

        per_puz = {}
        for p in ids:
            per_puz[p] = {
                "seg": "regwall" if p in regwall_set else "fresh",
                "init_L": len(init_map[p]),
                "ctrl_L": len(ctrl[p]),
                "trt_L": len(trt[p]),
                "hyb_L": len(hyb[p]),
                "ctrl_gain": len(init_map[p]) - len(ctrl[p]),
                "trt_gain": len(init_map[p]) - len(trt[p]),
                "hyb_gain": len(init_map[p]) - len(hyb[p]),
            }
        return {
            "control": stats(ctrl),
            "treatment_pure": stats(trt),
            "hybrid": stats(hyb),
            "treatment_vs_control": vs_ctrl(trt),
            "hybrid_vs_control": vs_ctrl(hyb),
            "per_puzzle": per_puz,
        }

    exp1_summary = summarize_exp(frontier, e1_ctrl, e1_trt, e1_hyb)
    print(
        f"[AB] Exp 1 Summary: ctrl_gain={exp1_summary['control']['total_gain']} "
        f"(rw={exp1_summary['control']['regwall_gain']}), "
        f"subdag_pure_gain={exp1_summary['treatment_pure']['total_gain']} "
        f"(rw={exp1_summary['treatment_pure']['regwall_gain']}, wins={exp1_summary['treatment_vs_control']['strict_wins']}), "
        f"hybrid_gain={exp1_summary['hybrid']['total_gain']} "
        f"(rw={exp1_summary['hybrid']['regwall_gain']}, wins={exp1_summary['hybrid_vs_control']['strict_wins']})",
        flush=True,
    )

    # =========================================================================
    # Experiment 2: Live floor breakthrough from floor_apache.csv (30s x 2 = 60 CPU-s)
    # =========================================================================
    print("[AB] Exp 2: floor_apache.csv (30 CPU-s x 2 seeds = 60 CPU-s)...", flush=True)
    t2 = time.time()
    e2_ctrl_s1, _, inv1 = run_batch(
        VWALK_V3_BIN, 30.0, 1001, VWALK_V3_ARGS, ids, puzzles, floor, jobs=jobs
    )
    e2_ctrl_s2, _, inv2 = run_batch(
        VWALK_V3_BIN, 30.0, 2001, VWALK_V3_ARGS, ids, puzzles, floor, jobs=jobs
    )
    total_invalid += inv1 + inv2
    e2_ctrl = {p: (e2_ctrl_s1[p] if len(e2_ctrl_s1[p]) <= len(e2_ctrl_s2[p]) else e2_ctrl_s2[p]) for p in ids}
    print(f"  Exp 2 Control (vwalk-v3 30sx2) done in {time.time()-t2:.1f}s, invalid={inv1+inv2}", flush=True)

    t2b = time.time()
    e2_trt_s1, e2_trt_s1_logs, inv1 = run_batch(
        SUBDAG_BIN, 30.0, 1001, SUBDAG_ARGS, ids, puzzles, floor, jobs=jobs
    )
    e2_trt_s2, e2_trt_s2_logs, inv2 = run_batch(
        SUBDAG_BIN, 30.0, 2001, SUBDAG_ARGS, ids, puzzles, floor, jobs=jobs
    )
    total_invalid += inv1 + inv2
    e2_trt = {p: (e2_trt_s1[p] if len(e2_trt_s1[p]) <= len(e2_trt_s2[p]) else e2_trt_s2[p]) for p in ids}
    record_cand(e2_trt)
    print(f"  Exp 2 Treatment Pure (subdag_lns 30sx2) done in {time.time()-t2b:.1f}s, invalid={inv1+inv2}", flush=True)

    # Seed 2 hybrid: 15s vwalk-v3 -> 15s subdag_lns, paired with Seed 1 pure 30s subdag_lns (= 60 CPU-s total)
    t2c = time.time()
    e2_hyb_mid, _, inv1 = run_batch(
        VWALK_V3_BIN, 15.0, 3001, VWALK_V3_ARGS, ids, puzzles, floor, jobs=jobs
    )
    e2_hyb_s2, e2_hyb_logs, inv2 = run_batch(
        SUBDAG_BIN, 15.0, 4001, SUBDAG_ARGS, ids, puzzles, e2_hyb_mid, jobs=jobs
    )
    total_invalid += inv1 + inv2
    e2_hyb = {p: (e2_trt_s1[p] if len(e2_trt_s1[p]) <= len(e2_hyb_s2[p]) else e2_hyb_s2[p]) for p in ids}
    record_cand(e2_hyb)
    print(f"  Exp 2 Hybrid (30s subdag + 15s vwalk->15s subdag) done in {time.time()-t2c:.1f}s, invalid={inv1+inv2}", flush=True)

    exp2_summary = summarize_exp(floor, e2_ctrl, e2_trt, e2_hyb)
    # Also record how much the 15s subdag stage alone added on top of 15s vwalk in hybrid seed 2
    hyb_s2_vwalk_gain = sum(len(floor[p]) - len(e2_hyb_mid[p]) for p in ids)
    hyb_s2_subdag_extra = sum(len(e2_hyb_mid[p]) - len(e2_hyb_s2[p]) for p in ids)
    exp2_summary["hybrid_s2_breakdown"] = {
        "vwalk_15s_gain_vs_floor": hyb_s2_vwalk_gain,
        "subdag_15s_extra_gain": hyb_s2_subdag_extra,
    }

    # Save candidate CSV and run harvester immediately
    cand_csv = ROOT / "outputs" / "bench" / "s20261219_subdag_lns_cand.csv"
    save_progs(cand_csv, best_cand_progs)
    harv = subprocess.run(
        ["uv", "run", "python", "src/santa/harvest_own.py", str(cand_csv), "--tag", SPEC_ID],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    harvest_out = (harv.stdout + "\n" + harv.stderr).strip()
    print(f"[AB] Harvest output: {harvest_out}", flush=True)

    # Also check if control beat floor on anything (reported separately, NOT mixed into candidate harvest)
    ctrl_floor_beats = {p: len(floor[p]) - len(e2_ctrl[p]) for p in ids if len(e2_ctrl[p]) < len(floor[p])}
    # Sample diagnostics from subdag_lns stderr on Exp 2 seed 1
    sample_logs = {p: e2_trt_s1_logs[p] for p in ids[:6]}

    report = {
        "mode": "ab",
        "spec_id": SPEC_ID,
        "elapsed_s": round(time.time() - t0, 2),
        "jobs": jobs,
        "total_invalid": total_invalid,
        "target_18": {"regwall_12": regwall_ids, "fresh_6": fresh_ids},
        "exp1_frontier_15s": exp1_summary,
        "exp2_floor_60s": exp2_summary,
        "ctrl_floor_beats_info": ctrl_floor_beats,
        "cand_csv": str(cand_csv.relative_to(ROOT)),
        "harvest_output": harvest_out,
        "sample_subdag_stderr": sample_logs,
    }

    report_path = ROOT / "outputs" / "bench" / "s20261219_subdag_lns_ab.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    print("\n=== AB BENCH SUMMARY ===")
    print(json.dumps({
        "elapsed_s": report["elapsed_s"],
        "total_invalid": total_invalid,
        "exp1_ctrl": exp1_summary["control"],
        "exp1_subdag_pure": exp1_summary["treatment_pure"],
        "exp1_hybrid": exp1_summary["hybrid"],
        "exp1_trt_vs_ctrl": exp1_summary["treatment_vs_control"],
        "exp1_hyb_vs_ctrl": exp1_summary["hybrid_vs_control"],
        "exp2_ctrl": exp2_summary["control"],
        "exp2_subdag_pure": exp2_summary["treatment_pure"],
        "exp2_hybrid": exp2_summary["hybrid"],
        "exp2_hybrid_s2_breakdown": exp2_summary["hybrid_s2_breakdown"],
        "harvest_output": harvest_out,
        "report_path": str(report_path.relative_to(ROOT)),
    }, indent=2))
    return 0 if total_invalid == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "ab"], required=True)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    if args.mode == "smoke":
        return mode_smoke()
    return mode_ab(args.jobs)


if __name__ == "__main__":
    raise SystemExit(main())
