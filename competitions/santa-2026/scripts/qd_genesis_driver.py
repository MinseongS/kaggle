#!/usr/bin/env python3
"""Pure Blank-Slate Cross-Scale Quotient-Difference (L_div U L_add) MITM Genesis Driver.

100% pure blank-slate pipeline (reads ONLY starts, targets, value_limit — NEVER reads any external program):
  Stage 1 (40%): bin/qd_lattice_construct (--multi-out 8, diverse (d1_budget, d2_budget, seed) combos)
  Stage 2 (15%): bin/linear_arborescence_lns on top 4 blank-slate seeds
  Stage 3 (15%): bin/quotient_cluster_lns on top 4 blank-slate seeds
  Stage 4 (30%): bin/genesis_ruin <s4> <seed> 38 6 0.65 over ONLY blank-slate seeds
  Verify       : strict check() via src/santa/verify.py (invalid == 0, sched_fail == 0)

All subprocess I/O uses temporary file redirection (NEVER capture_output=True memory pipes).

Modes:
  1) Stdin -> Stdout mode (100% compatible with farm.py & toolbox.json):
       uv run python scripts/qd_genesis_driver.py --secs 45 --seed 1 < input.txt
  2) Benchmark / Smoke mode (--puzzles):
       uv run python scripts/qd_genesis_driver.py --puzzles scored_0415,scored_0812,scored_0707 --secs 12 --seeds 1 --out outputs/qd_genesis_smoke.json
       uv run python scripts/qd_genesis_driver.py --puzzles scored_0415,... --secs 45 --seeds 1,2 --ab-compare-hcub --out outputs/qd_genesis_bench.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from santa.run import parse
from santa.verify import check, load_puzzles

csv.field_size_limit(1 << 30)

# Non-wall CORR validation subset for ratio tracking
CORR_NONWALL_SET = {
    "scored_0415",
    "scored_0384",
    "scored_0920",
    "scored_0812",
    "scored_0434",
    "scored_0783",
    "scored_0707",
    "scored_0532",
    "scored_0451",
}


def format_puz_header(pid: str, pz: dict) -> str:
    ns = len(pz["start"])
    nt = len(pz["targets"])
    s_str = " ".join(str(x) for x in pz["start"])
    t_str = " ".join(str(x) for x in pz["targets"])
    return f"{pid} {pz['limit']} {ns} {s_str} {nt} {t_str}"


def format_full_rec(pid: str, pz: dict, prog: list) -> str:
    body = f"{len(prog)} " + " ".join(f"{o} {a} {b} {d}" for o, a, b, d in prog)
    return format_puz_header(pid, pz) + "\n" + body + "\n"


def calc_regpeak(pz: dict, prog: list) -> int:
    nr = pz["regs"]
    last_read = [-1] * nr
    for s, (_, a, b, _) in enumerate(prog):
        last_read[a] = s
        last_read[b] = s
    live = [False] * nr
    cur = 0
    for i in range(len(pz["start"])):
        if last_read[i] >= 0:
            live[i] = True
            cur += 1
    peak = cur
    for s, (_, a, b, d) in enumerate(prog):
        if last_read[a] == s and live[a]:
            live[a] = False
            cur -= 1
        if b != a and last_read[b] == s and live[b]:
            live[b] = False
            cur -= 1
        if last_read[d] > s:
            if not live[d]:
                live[d] = True
                cur += 1
        else:
            if live[d]:
                live[d] = False
                cur -= 1
        if cur > peak:
            peak = cur
    return peak


def parse_stdin_puzzles(raw: str) -> tuple[list[str], dict[str, dict]]:
    """Parse header-only OR full farm records from stdin, ALWAYS ignoring any input program."""
    tokens = raw.split()
    idx = 0
    n = len(tokens)
    order: list[str] = []
    puzzles: dict[str, dict] = {}
    while idx + 3 <= n:
        pid = tokens[idx]
        lim = int(tokens[idx + 1])
        ns = int(tokens[idx + 2])
        idx += 3
        starts = [int(tokens[idx + k]) for k in range(ns)]
        idx += ns
        nt = int(tokens[idx])
        idx += 1
        targets = [int(tokens[idx + k]) for k in range(nt)]
        idx += nt
        # Optional program block: ALWAYS ignored for 100% pure blank-slate compliance
        if idx < n:
            try:
                plen = int(tokens[idx])
                if idx + 1 + 4 * plen <= n and (plen == 0 or tokens[idx + 1] in ("+", "-", "*", "/")):
                    idx += 1 + 4 * plen
            except ValueError:
                pass
        if pid not in puzzles:
            order.append(pid)
            puzzles[pid] = {"id": pid, "limit": lim, "regs": 48, "start": starts, "targets": targets}
    return order, puzzles


def run_bin_fileio(cmd: list[str], inp: str, env: dict, timeout_s: int) -> tuple[list[list], str]:
    """Run a binary using temporary file stdin/stdout/stderr redirection (zero memory pipes)."""
    with tempfile.TemporaryDirectory(prefix="qd_gen_") as td:
        td_path = Path(td)
        in_p = td_path / "in.txt"
        out_p = td_path / "out.txt"
        err_p = td_path / "err.txt"
        in_p.write_text(inp, encoding="utf-8")
        try:
            with in_p.open("r", encoding="utf-8") as fin, \
                 out_p.open("w", encoding="utf-8") as fout, \
                 err_p.open("w", encoding="utf-8") as ferr:
                proc = subprocess.run(
                    cmd,
                    cwd=str(ROOT),
                    stdin=fin,
                    stdout=fout,
                    stderr=ferr,
                    env=env,
                    timeout=timeout_s,
                )
        except subprocess.TimeoutExpired:
            err_txt = err_p.read_text(encoding="utf-8", errors="replace") if err_p.exists() else "timeout"
            return [], f"timeout: {err_txt[-300:]}"

        out_txt = out_p.read_text(encoding="utf-8", errors="replace") if out_p.exists() else ""
        err_txt = err_p.read_text(encoding="utf-8", errors="replace") if err_p.exists() else ""
        if proc.returncode != 0:
            return [], err_txt

        out: list[list] = []
        for line in out_txt.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                _, pr = parse(line)
                out.append(pr)
            except Exception:
                continue
        return out, err_txt


def dedup_progs(progs: list[list]) -> list[list]:
    seen = set()
    uniq = []
    for pr in progs:
        key = tuple((o, a, b, d) for o, a, b, d in pr)
        if key not in seen:
            seen.add(key)
            uniq.append(pr)
    return uniq


def solve_one_puzzle(
    pid: str,
    pz: dict,
    secs: float,
    seed: int,
    env: dict,
    engine: str = "qd",
    d1_budget: int = 22,
    d2_budget: int = 14,
    multi_out: int = 8,
) -> tuple[list, dict]:
    """Run 4-stage pure blank-slate pipeline on one puzzle and return (best_prog, stats)."""
    t0 = time.time()
    # Stage time allocation per spec: Stage 1 (40%), Stage 2 (15%), Stage 3 (15%), Stage 4 (30%)
    s1 = max(1.5, secs * 0.40)
    s2 = max(1.0, secs * 0.15)
    s3 = max(1.0, secs * 0.15)
    s4 = max(1.5, secs - s1 - s2 - s3)

    hdr = format_puz_header(pid, pz) + "\n"
    raw_seeds: list[list] = []
    s1_errs: list[str] = []

    if engine == "qd":
        # Two diverse (d1_budget, d2_budget, seed) calls producing up to multi_out blank-slate seeds
        half_s1 = max(0.8, s1 * 0.5)
        k1 = max(1, (multi_out + 1) // 2)
        k2 = max(1, multi_out - k1)
        configs = [
            (d1_budget, d2_budget, seed, k1),
            (max(12, d1_budget - 6), max(4, d2_budget - 6), seed + 997, k2),
        ]
        for d1_c, d2_c, sd_c, kc in configs:
            cmd = [
                "bin/qd_lattice_construct",
                f"{half_s1:.2f}",
                str(sd_c),
                str(d1_c),
                str(d2_c),
                "--multi-out",
                str(kc),
            ]
            res, err = run_bin_fileio(cmd, hdr, env, int(half_s1) + 90)
            raw_seeds.extend(res)
            if err.strip():
                s1_errs.append(err.strip().splitlines()[-1])
    else:
        # Pure blank-slate hcub control baseline
        cmd = [
            "bin/hcub_construct",
            f"{s1:.2f}",
            str(seed),
            "14",
            "6",
            "0.35",
            "--multi-out",
            "4",
        ]
        res, err = run_bin_fileio(cmd, hdr, env, int(s1) + 90)
        raw_seeds.extend(res)
        if err.strip():
            s1_errs.append(err.strip().splitlines()[-1])

    valid_s1: list[list] = []
    sched_fail = 0
    for p in dedup_progs(raw_seeds):
        ok, _ = check(pz, p)
        if ok:
            valid_s1.append(p)
        else:
            sched_fail += 1
    valid_s1.sort(key=len)
    if len(valid_s1) > multi_out:
        valid_s1 = valid_s1[:multi_out]
    s1_best = len(valid_s1[0]) if valid_s1 else 999999

    # Stage 2 & Stage 3: top 4 blank-slate seeds -> linear_arborescence_lns -> quotient_cluster_lns
    compressed: list[list] = []
    if valid_s1:
        n_comp = min(4, len(valid_s1))
        per_s2 = max(0.4, s2 / n_comp)
        per_s3 = max(0.4, s3 / n_comp)
        for idx, sp in enumerate(valid_s1):
            cur = sp
            if idx < n_comp:
                c2, _ = run_bin_fileio(
                    ["bin/linear_arborescence_lns", f"{per_s2:.2f}", str(seed + idx * 17)],
                    format_full_rec(pid, pz, cur),
                    env,
                    int(per_s2) + 60,
                )
                if c2 and check(pz, c2[0])[0] and len(c2[0]) <= len(cur):
                    cur = c2[0]
                c3, _ = run_bin_fileio(
                    ["bin/quotient_cluster_lns", f"{per_s3:.2f}", str(seed + idx * 31), "6", "96", "0.35"],
                    format_full_rec(pid, pz, cur),
                    env,
                    int(per_s3) + 60,
                )
                if c3 and check(pz, c3[0])[0] and len(c3[0]) <= len(cur):
                    cur = c3[0]
            compressed.append(cur)
    s23_best = min((len(p) for p in compressed), default=999999)

    # Stage 4: genesis_ruin crossover over ONLY blank-slate seeds
    candidates = list(valid_s1) + list(compressed)
    ruin_seeds = dedup_progs(sorted(compressed + valid_s1[:4], key=len))[:8]
    if ruin_seeds:
        ruin_inp = "".join(format_full_rec(pid, pz, pr) for pr in ruin_seeds)
        c4, _ = run_bin_fileio(
            ["bin/genesis_ruin", f"{s4:.2f}", str(seed), "38", "6", "0.65"],
            ruin_inp,
            env,
            int(s4) + 120,
        )
        candidates.extend(c4)

    best_valid: list | None = None
    for cand in candidates:
        ok, _ = check(pz, cand)
        if ok:
            if best_valid is None or len(cand) < len(best_valid):
                best_valid = cand

    elapsed = time.time() - t0
    stats = {
        "pid": pid,
        "engine": engine,
        "seed": seed,
        "n_s1": len(valid_s1),
        "s1_best": s1_best,
        "s23_best": s23_best,
        "final_len": len(best_valid) if best_valid is not None else 999999,
        "valid": best_valid is not None and check(pz, best_valid)[0],
        "sched_fail": sched_fail,
        "regpeak": calc_regpeak(pz, best_valid) if best_valid is not None else -1,
        "elapsed": round(elapsed, 2),
        "s1_diag": " | ".join(s1_errs),
    }
    return (best_valid if best_valid is not None else []), stats


def load_prog_lens(path: Path) -> dict[str, int]:
    """Read ONLY reference lengths for reporting (NEVER passes programs to solver)."""
    if not path.exists():
        return {}
    return {r["id"]: len(json.loads(r["program"])) for r in csv.DictReader(path.open())}


def run_batch(
    pids: list[str],
    P: dict[str, dict],
    seeds: list[int],
    secs: float,
    workers: int,
    env: dict,
    engine: str,
    d1: int,
    d2: int,
    multi_out: int,
) -> tuple[dict[str, tuple[list, dict]], list[dict]]:
    tasks = [(pid, sd) for pid in pids for sd in seeds]
    per_puz_best: dict[str, tuple[list, dict]] = {}
    all_runs: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        fut_map = {
            ex.submit(solve_one_puzzle, pid, P[pid], secs, sd, env, engine, d1, d2, multi_out): (pid, sd)
            for pid, sd in tasks
        }
        for fut in as_completed(fut_map):
            pid, _ = fut_map[fut]
            prog, st = fut.result()
            all_runs.append(st)
            if st["valid"]:
                prev = per_puz_best.get(pid)
                if prev is None or len(prog) < len(prev[0]):
                    per_puz_best[pid] = (prog, st)
    return per_puz_best, all_runs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzles", default="", help="Comma-separated puzzle IDs for benchmark mode")
    ap.add_argument("--puzzles-csv", default="data/puzzles.csv")
    ap.add_argument("--floor-csv", default="outputs/floor_apache.csv")
    ap.add_argument("--best-csv", default="outputs/best.csv")
    ap.add_argument("--secs", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=1, help="Single seed for stdin->stdout mode")
    ap.add_argument("--seeds", default="", help="Comma-separated seeds for --puzzles mode")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--d1", type=int, default=22)
    ap.add_argument("--d2", type=int, default=14)
    ap.add_argument("--multi-out", type=int, default=8)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--ab-compare-hcub", action="store_true", help="Also run pure blank-slate hcub control baseline")
    ap.add_argument("--out", default="", help="Optional output path (.json report + companion _progs.csv, or .csv)")
    ap.add_argument("--harvest-tag", default="", help="If set, run harvest_own.py when any puzzle beats floor/best")
    args = ap.parse_args()

    env = dict(os.environ, VW_CPU="1")

    # Mode 1: stdin -> stdout (single/multi puzzle, farm.py & toolbox.json compatible)
    if not args.puzzles:
        raw = sys.stdin.read()
        if not raw.strip():
            return 0
        order, puzzles = parse_stdin_puzzles(raw)
        for pid in order:
            best_prog, _ = solve_one_puzzle(
                pid, puzzles[pid], args.secs, args.seed, env, "qd", args.d1, args.d2, args.multi_out
            )
            flat = " ".join(f"{o} {a} {b} {d}" for o, a, b, d in best_prog)
            sys.stdout.write(f"{pid} {len(best_prog)} {flat}\n")
            sys.stdout.flush()
        return 0

    # Mode 2: Benchmark / Smoke mode (--puzzles)
    P = load_puzzles(ROOT / args.puzzles_csv)
    floor_lens = load_prog_lens(ROOT / args.floor_csv)
    best_lens = load_prog_lens(ROOT / args.best_csv)
    pids = [x.strip() for x in args.puzzles.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()] if args.seeds else [args.seed]

    t_all = time.time()
    cand_best, cand_runs = run_batch(
        pids, P, seeds, args.secs, args.workers, env, "qd", args.d1, args.d2, args.multi_out
    )

    ctrl_best: dict[str, tuple[list, dict]] = {}
    ctrl_runs: list[dict] = []
    if args.ab_compare_hcub:
        ctrl_best, ctrl_runs = run_batch(
            pids, P, seeds, args.secs, args.workers, env, "hcub", args.d1, args.d2, 4
        )

    hdr_ab = "  ctrl  gain" if args.ab_compare_hcub else ""
    print(f"\n=== Pure Blank-Slate Cross-Scale QD-MITM Genesis ({len(pids)} puzzles, seeds={seeds}, secs={args.secs}) ===")
    print(f"{'puzzle':<13} {'floor':>5} {'s1':>5} {'s23':>5} {'final':>5} {'delta':>6} {'ratio':>6}{hdr_ab} {'regpk':>5} {'ok':>4}")
    print("-" * (72 + (12 if args.ab_compare_hcub else 0)))

    n_valid = 0
    n_invalid = 0
    n_sched_fail = sum(r["sched_fail"] for r in cand_runs)
    n_beat_floor = 0
    n_beat_best = 0
    sum_cand = 0
    sum_floor = 0
    sum_ctrl = 0
    all_ratios = []
    per_puzzle_report = {}

    for pid in pids:
        f_ref = floor_lens.get(pid, -1)
        b_ref = best_lens.get(pid, f_ref)
        cL = len(ctrl_best[pid][0]) if pid in ctrl_best else -1
        if pid in cand_best:
            prog, st = cand_best[pid]
            ok, _ = check(P[pid], prog)
            L = len(prog)
            rp = st["regpeak"]
            if ok and rp <= 48:
                n_valid += 1
            else:
                n_invalid += 1
            delta = (L - f_ref) if f_ref > 0 else 0
            ratio = (L / f_ref) if f_ref > 0 else 0.0
            if f_ref > 0:
                sum_cand += L
                sum_floor += f_ref
                all_ratios.append(ratio)
                if L < f_ref:
                    n_beat_floor += 1
                if b_ref > 0 and L < b_ref:
                    n_beat_best += 1
            if cL > 0:
                sum_ctrl += cL
            ab_str = f" {cL:>5} {cL - L:>+5}" if args.ab_compare_hcub else ""
            print(
                f"{pid:<13} {f_ref:>5} {st['s1_best']:>5} {st['s23_best']:>5} {L:>5} "
                f"{delta:>+6} {ratio:>6.3f}{ab_str} {rp:>5} {'OK' if ok else 'FAIL':>4}"
            )
            per_puzzle_report[pid] = {
                "floor": f_ref,
                "best": b_ref,
                "s1_best": st["s1_best"],
                "s23_best": st["s23_best"],
                "final_len": L,
                "delta_vs_floor": delta,
                "ratio_vs_floor": round(ratio, 4),
                "ctrl_hcub_len": cL if args.ab_compare_hcub else None,
                "gain_vs_ctrl": (cL - L) if (args.ab_compare_hcub and cL > 0) else None,
                "regpeak": rp,
                "valid": ok,
                "s1_diag": st["s1_diag"],
            }
        else:
            n_invalid += 1
            print(f"{pid:<13} {f_ref:>5} {'-':>5} {'-':>5} {'FAIL':>5} {'-':>6} {'-':>6} {'-':>5} {'FAIL':>4}")
            per_puzzle_report[pid] = {"floor": f_ref, "valid": False}

    total_ratio = (sum_cand / sum_floor) if sum_floor > 0 else 0.0
    mean_ratio = (sum(all_ratios) / len(all_ratios)) if all_ratios else 0.0
    ctrl_total_ratio = (sum_ctrl / sum_floor) if (args.ab_compare_hcub and sum_floor > 0) else 0.0

    print("-" * (72 + (12 if args.ab_compare_hcub else 0)))
    print(
        f"ALL ({len(pids)}): valid={n_valid}/{len(pids)} invalid={n_invalid} sched_fail={n_sched_fail} "
        f"beat_floor={n_beat_floor} beat_best={n_beat_best} "
        f"sum={sum_cand}/{sum_floor} ({total_ratio:.4f}x) mean={mean_ratio:.4f}x wall={time.time() - t_all:.1f}s"
    )
    if args.ab_compare_hcub and sum_ctrl > 0:
        print(
            f"AB ALL  : cand={sum_cand} ({total_ratio:.4f}x) vs ctrl_hcub={sum_ctrl} ({ctrl_total_ratio:.4f}x) "
            f"net_saved={sum_ctrl - sum_cand:+d}"
        )

    csv_path: Path | None = None
    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".json":
            summary = {
                "puzzles": pids,
                "seeds": seeds,
                "secs": args.secs,
                "valid": n_valid,
                "invalid": n_invalid,
                "sched_fail": n_sched_fail,
                "beat_floor": n_beat_floor,
                "beat_best": n_beat_best,
                "sum_cand": sum_cand,
                "sum_floor": sum_floor,
                "total_ratio": round(total_ratio, 4),
                "mean_ratio": round(mean_ratio, 4),
                "ab_compare_hcub": args.ab_compare_hcub,
                "sum_ctrl_hcub": sum_ctrl if args.ab_compare_hcub else None,
                "ctrl_total_ratio": round(ctrl_total_ratio, 4) if args.ab_compare_hcub else None,
                "net_saved_vs_hcub": (sum_ctrl - sum_cand) if (args.ab_compare_hcub and sum_ctrl > 0) else None,
                "wall_secs": round(time.time() - t_all, 2),
                "per_puzzle": per_puzzle_report,
            }
            out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"Saved JSON report to {out_path}")
            csv_path = out_path.with_name(out_path.stem + "_progs.csv")
        else:
            csv_path = out_path

        if csv_path is not None and cand_best:
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                for pid in pids:
                    if pid in cand_best:
                        prog, _ = cand_best[pid]
                        if check(P[pid], prog)[0]:
                            w.writerow([pid, json.dumps(prog, separators=(",", ":"))])
            print(f"Saved {len(cand_best)} verified programs to {csv_path}")

        if args.harvest_tag and csv_path is not None and (n_beat_floor > 0 or n_beat_best > 0):
            with tempfile.TemporaryDirectory(prefix="qd_harv_") as td:
                out_h = Path(td) / "harv.out"
                with out_h.open("w", encoding="utf-8") as fh:
                    subprocess.run(
                        [sys.executable, str(ROOT / "src/santa/harvest_own.py"), str(csv_path), "--tag", args.harvest_tag],
                        cwd=str(ROOT),
                        stdout=fh,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                print(out_h.read_text(encoding="utf-8", errors="replace").strip())

    return 0 if (n_invalid == 0 and n_sched_fail == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
