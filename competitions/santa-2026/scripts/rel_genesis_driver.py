#!/usr/bin/env python3
"""Pure Blank-Slate Relation-First Arborescence Genesis Cascade Driver.

100% pure blank-slate pipeline (reads ONLY starts, targets, limit — NEVER uses external solution instructions):
  Stage 1 (22%): bin/rel_arborescence_construct --multi-out 4 (Phase 0-2 arborescence + pinned Hcub seeds)
  Stage 2 (14%): bin/linear_arborescence_lns on each blank-slate seed
  Stage 3 (14%): bin/quotient_cluster_lns on each blank-slate seed
  Stage 4 (50%): bin/genesis_ruin multi-basin crossover & deep hub ruin over the 4 compressed blank-slate seeds

Modes:
  1) Stdin -> Stdout mode (100% compatible with farm.py & toolbox.json):
       uv run python scripts/rel_genesis_driver.py --secs 35 --seed 1 < input.txt
  2) Benchmark mode (--puzzles):
       uv run python scripts/rel_genesis_driver.py --puzzles scored_0154,scored_0256 --secs 8 --seeds 1 --workers 2
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from santa.run import parse
from santa.verify import check, load_puzzles

csv.field_size_limit(1 << 30)


def format_puz_header(pid: str, pz: dict) -> str:
    ns = len(pz["start"])
    nt = len(pz["targets"])
    s_str = " ".join(str(x) for x in pz["start"])
    t_str = " ".join(str(x) for x in pz["targets"])
    return f"{pid} {pz['limit']} {ns} {s_str} {nt} {t_str}"


def format_full_rec(pid: str, pz: dict, prog: list) -> str:
    body = f"{len(prog)} " + " ".join(f"{o} {a} {b} {d}" for o, a, b, d in prog)
    return format_puz_header(pid, pz) + "\n" + body + "\n"


def compute_regpeak(pz: dict, prog: list) -> int:
    """Compute peak distinct live registers ever defined/used (exact upper bound on register footprint)."""
    used = set(range(len(pz["start"])))
    for _, i, j, d in prog:
        used.add(i)
        used.add(j)
        used.add(d)
    return len(used)


def parse_stdin_puzzles(raw: str) -> tuple[list[str], dict[str, dict]]:
    """Parse either header-only OR full farm records from stdin, ALWAYS ignoring any input program."""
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
        # Optional program block (ignored for 100% pure blank-slate compliance)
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


def run_bin(cmd: list[str], inp: str, env: dict, timeout_s: int) -> list[list]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            input=inp,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return []
    if proc.returncode != 0:
        return []
    out = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            _, pr = parse(line)
            out.append(pr)
        except Exception:
            continue
    return out


def solve_one_puzzle(
    pid: str,
    pz: dict,
    secs: float,
    seed: int,
    env: dict,
    beam_width: int = 14,
    branch_k: int = 6,
    jitter: float = 0.35,
) -> tuple[list, dict]:
    """Run 4-stage pure blank-slate pipeline on one puzzle and return (best_prog, stats)."""
    t0 = time.time()
    s1 = max(1.2, secs * 0.22)
    s2 = max(1.0, secs * 0.14)
    s3 = max(1.0, secs * 0.14)
    s4 = max(2.0, secs - s1 - s2 - s3)

    hdr = format_puz_header(pid, pz) + "\n"

    # Stage 1: Pure Blank-Slate Relation-First Arborescence Constructor (--multi-out 4)
    raw_seeds = run_bin(
        [
            "bin/rel_arborescence_construct",
            f"{s1:.2f}",
            str(seed),
            str(beam_width),
            str(branch_k),
            f"{jitter:.2f}",
            "--multi-out",
            "4",
        ],
        hdr,
        env,
        int(s1) + 60,
    )
    valid_s1 = [p for p in raw_seeds if check(pz, p)[0]]
    s1_best = min((len(p) for p in valid_s1), default=999999)

    # Stage 2 & 3: Linear Arborescence LNS (14%) + Quotient Cluster LNS (14%) on each blank-slate seed
    compressed: list[list] = []
    if valid_s1:
        per_s2 = max(0.8, s2 / len(valid_s1))
        per_s3 = max(0.8, s3 / len(valid_s1))
        for idx, sp in enumerate(valid_s1):
            cur = sp
            c2 = run_bin(
                ["bin/linear_arborescence_lns", f"{per_s2:.2f}", str(seed + idx * 17)],
                format_full_rec(pid, pz, cur),
                env,
                int(per_s2) + 60,
            )
            if c2 and check(pz, c2[0])[0] and len(c2[0]) <= len(cur):
                cur = c2[0]
            c3 = run_bin(
                ["bin/quotient_cluster_lns", f"{per_s3:.2f}", str(seed + idx * 31), "6", "96", "0.35"],
                format_full_rec(pid, pz, cur),
                env,
                int(per_s3) + 60,
            )
            if c3 and check(pz, c3[0])[0] and len(c3[0]) <= len(cur):
                cur = c3[0]
            compressed.append(cur)
    s23_best = min((len(p) for p in compressed), default=999999)

    # Stage 4: Multi-basin crossover & deep hub ruin (pure scratch basin pool!)
    candidates = list(valid_s1) + list(compressed)
    if compressed:
        ruin_inp = "".join(format_full_rec(pid, pz, pr) for pr in compressed)
        c4 = run_bin(
            ["bin/genesis_ruin", f"{s4:.2f}", str(seed), "40", "6", "0.65"],
            ruin_inp,
            env,
            int(s4) + 120,
        )
        candidates.extend(c4)

    best_valid: list | None = None
    for cand in candidates:
        if check(pz, cand)[0]:
            if best_valid is None or len(cand) < len(best_valid):
                best_valid = cand

    elapsed = time.time() - t0
    stats = {
        "pid": pid,
        "seed": seed,
        "n_s1": len(valid_s1),
        "s1_best": s1_best,
        "s23_best": s23_best,
        "final_len": len(best_valid) if best_valid is not None else 999999,
        "valid": best_valid is not None and check(pz, best_valid)[0],
        "regpeak": compute_regpeak(pz, best_valid) if best_valid is not None else -1,
        "elapsed": elapsed,
    }
    return (best_valid if best_valid is not None else []), stats


def load_best_csv(path: Path) -> dict[str, list]:
    if not path.exists():
        return {}
    return {r["id"]: json.loads(r["program"]) for r in csv.DictReader(path.open())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzles", default="", help="Comma-separated puzzle IDs for benchmark mode")
    ap.add_argument("--puzzles-csv", default="data/puzzles.csv")
    ap.add_argument("--best-csv", default="outputs/best.csv")
    ap.add_argument("--secs", type=float, default=35.0)
    ap.add_argument("--seed", type=int, default=1, help="Single seed for stdin->stdout mode")
    ap.add_argument("--seeds", default="", help="Comma-separated seeds for --puzzles mode")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--beam", type=int, default=14)
    ap.add_argument("--branch", type=int, default=6)
    ap.add_argument("--jitter", type=float, default=0.35)
    ap.add_argument("--out", default="", help="Optional output CSV path for verified best candidates")
    ap.add_argument("--harvest-tag", default="", help="If set, run harvest_own.py on --out when any puzzle beats floor/best")
    args = ap.parse_args()

    env = dict(os.environ, VW_CPU="1")

    # Mode 1: stdin -> stdout (farm.py / toolbox.json compatible)
    if not args.puzzles:
        raw = sys.stdin.read()
        if not raw.strip():
            return 0
        order, puzzles = parse_stdin_puzzles(raw)
        for pid in order:
            best_prog, _ = solve_one_puzzle(
                pid, puzzles[pid], args.secs, args.seed, env, args.beam, args.branch, args.jitter
            )
            flat = " ".join(f"{o} {a} {b} {d}" for o, a, b, d in best_prog)
            sys.stdout.write(f"{pid} {len(best_prog)} {flat}\n")
            sys.stdout.flush()
        return 0

    # Mode 2: Benchmark mode (--puzzles)
    P = load_puzzles(ROOT / args.puzzles_csv)
    best_map = load_best_csv(ROOT / args.best_csv)
    pids = [x.strip() for x in args.puzzles.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()] if args.seeds else [args.seed]

    tasks = [(pid, sd) for pid in pids for sd in seeds]
    per_puz_best: dict[str, tuple[list, dict]] = {}
    all_runs: list[dict] = []

    t_all = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        fut_map = {
            ex.submit(solve_one_puzzle, pid, P[pid], args.secs, sd, env, args.beam, args.branch, args.jitter): (pid, sd)
            for pid, sd in tasks
        }
        for fut in as_completed(fut_map):
            pid, sd = fut_map[fut]
            prog, st = fut.result()
            all_runs.append(st)
            if st["valid"]:
                prev = per_puz_best.get(pid)
                if prev is None or len(prog) < len(prev[0]):
                    per_puz_best[pid] = (prog, st)

    # Print summary table
    print(f"\n=== Pure Blank-Slate Relation-Arborescence Genesis ({len(pids)} puzzles, seeds={seeds}, secs={args.secs}) ===")
    print(f"{'puzzle':<13} {'best':>5} {'s1':>5} {'s23':>5} {'final':>5} {'delta':>6} {'ratio':>6} {'regpk':>5} {'ok':>4} {'time':>6}")
    print("-" * 74)

    n_valid = 0
    n_invalid = 0
    n_beat = 0
    sum_final = 0
    sum_best = 0
    ratios = []

    for pid in pids:
        bL = len(best_map[pid]) if pid in best_map else -1
        if pid in per_puz_best:
            prog, st = per_puz_best[pid]
            ok, msg = check(P[pid], prog)
            fL = len(prog)
            rp = st["regpeak"]
            if ok and rp <= 48:
                n_valid += 1
            else:
                n_invalid += 1
            delta = (fL - bL) if bL > 0 else 0
            ratio = (fL / bL) if bL > 0 else 0.0
            if bL > 0:
                sum_final += fL
                sum_best += bL
                ratios.append(ratio)
                if fL < bL:
                    n_beat += 1
            print(
                f"{pid:<13} {bL:>5} {st['s1_best']:>5} {st['s23_best']:>5} {fL:>5} "
                f"{delta:>+6} {ratio:>6.3f} {rp:>5} {'OK' if ok else 'FAIL':>4} {st['elapsed']:>5.1f}s"
            )
        else:
            n_invalid += 1
            print(f"{pid:<13} {bL:>5} {'-':>5} {'-':>5} {'FAIL':>5} {'-':>6} {'-':>6} {'-':>5} {'FAIL':>4} {'-':>6}")

    mean_ratio = sum(ratios) / len(ratios) if ratios else 0.0
    total_ratio = (sum_final / sum_best) if sum_best > 0 else 0.0
    print("-" * 74)
    print(
        f"Summary: valid={n_valid}/{len(pids)} invalid={n_invalid} beat_best={n_beat} "
        f"sum={sum_final}/{sum_best} ({total_ratio:.4f}x) mean_ratio={mean_ratio:.4f}x "
        f"wall={time.time() - t_all:.1f}s"
    )

    if args.out and per_puz_best:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            for pid in pids:
                if pid in per_puz_best:
                    prog, _ = per_puz_best[pid]
                    if check(P[pid], prog)[0]:
                        w.writerow([pid, json.dumps(prog, separators=(",", ":"))])
        print(f"Saved {len(per_puz_best)} verified programs to {out_path}")

        if args.harvest_tag and n_beat > 0:
            subprocess.run(
                [sys.executable, str(ROOT / "src/santa/harvest_own.py"), str(out_path), "--tag", args.harvest_tag],
                cwd=str(ROOT),
                check=False,
            )

    return 0 if n_invalid == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
