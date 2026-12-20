#!/usr/bin/env python3
"""Clean-Slate Multi-Target Genesis & Deep Ruin-Anneal Cascade Driver.

Modes:
  --mode scratch : 100% pure blank-slate synthesis from (starts, targets, limit) ONLY (ignores any input program!):
                     Stage 1: bin/hcub_construct --multi-out 3 (diverse live<=48 multi-scale cumulative-gain seeds)
                     Stage 2: bin/linear_arborescence_lns (multi-output {+,-} symbolic unfolding + LLL target tree)
                     Stage 3: bin/quotient_cluster_lns (multi-target ratio chaining + bilinear hub hitting-set)
                     Stage 4: bin/genesis_ruin (multi-basin crossover + deep hub ruin + slack-annealed knockout)
  --mode tear    : Generates 2 fresh blank-slate Hcub-compressed basins AND crosses/ruins them against input lineages
                   inside bin/genesis_ruin (tearing down 35-45% of multiplicative hubs with uphill slack + knockout).

Protocol (100% stdin -> stdout compatible with farm.py & toolbox.json):
  uv run python scripts/genesis_cascade.py --secs <secs> --seed <seed> [--mode tear|scratch]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from santa.run import parse
from santa.verify import check


def format_puz_header(pid: str, pz: dict) -> str:
    ns = len(pz["start"])
    nt = len(pz["targets"])
    s_str = " ".join(str(x) for x in pz["start"])
    t_str = " ".join(str(x) for x in pz["targets"])
    return f"{pid} {pz['limit']} {ns} {s_str} {nt} {t_str}"


def format_full_rec(pid: str, pz: dict, prog: list) -> str:
    body = f"{len(prog)} " + " ".join(f"{o} {a} {b} {d}" for o, a, b, d in prog)
    return format_puz_header(pid, pz) + "\n" + body + "\n"


def parse_stdin_records(raw: str) -> tuple[list[str], dict[str, dict], dict[str, list[list]]]:
    tokens = raw.split()
    idx = 0
    n = len(tokens)
    order: list[str] = []
    puzzles: dict[str, dict] = {}
    progs: dict[str, list[list]] = {}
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
        plen = int(tokens[idx])
        idx += 1
        prog = []
        for _ in range(plen):
            op = tokens[idx]
            a = int(tokens[idx + 1])
            b = int(tokens[idx + 2])
            d = int(tokens[idx + 3])
            idx += 4
            prog.append([op, a, b, d])
        if pid not in puzzles:
            order.append(pid)
            puzzles[pid] = {"id": pid, "limit": lim, "regs": 48, "start": starts, "targets": targets}
            progs[pid] = []
        progs[pid].append(prog)
    return order, puzzles, progs


def run_bin(cmd: list[str], inp: str, env: dict, timeout_s: int) -> list[list]:
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        input=inp,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout_s,
    )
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


def solve_one_puzzle(pid: str, pz: dict, in_progs: list[list], secs: float, seed: int, mode: str, env: dict) -> list:
    # Budget split:
    # 1) Pure Blank-Slate Hcub multi-seed construction (~15%)
    # 2) Multi-Output Linear Arborescence & Bilinear Hub Compression on blank-slate seeds (~20%)
    # 3) Deep Hub Ruin + Multi-Basin Crossover + Slack-Annealed Knockout (~65%)
    s_hcub = max(1.5, secs * 0.14)
    s_lin = max(1.5, secs * 0.13)
    s_qc = max(1.5, secs * 0.13)
    s_ruin = max(3.0, secs - s_hcub - s_lin - s_qc)

    hdr = format_puz_header(pid, pz) + "\n"
    scratch_seeds = run_bin(
        ["bin/hcub_construct", f"{s_hcub:.2f}", str(seed), "14", "6", "0.40", "--multi-out", "3"],
        hdr,
        env,
        int(s_hcub) + 45,
    )
    valid_scratch: list[list] = [p for p in scratch_seeds if check(pz, p)[0]]

    compressed_scratch: list[list] = []
    if valid_scratch:
        per_lin = max(1.0, s_lin / len(valid_scratch))
        per_qc = max(1.0, s_qc / len(valid_scratch))
        for idx, sp in enumerate(valid_scratch):
            cur = sp
            c1 = run_bin(
                ["bin/linear_arborescence_lns", f"{per_lin:.2f}", str(seed + idx * 17)],
                format_full_rec(pid, pz, cur),
                env,
                int(per_lin) + 45,
            )
            if c1 and check(pz, c1[0])[0] and len(c1[0]) <= len(cur):
                cur = c1[0]
            c2 = run_bin(
                ["bin/quotient_cluster_lns", f"{per_qc:.2f}", str(seed + idx * 31), "6", "96", "0.35"],
                format_full_rec(pid, pz, cur),
                env,
                int(per_qc) + 45,
            )
            if c2 and check(pz, c2[0])[0] and len(c2[0]) <= len(cur):
                cur = c2[0]
            compressed_scratch.append(cur)

    basin_pool: list[list] = []
    if mode == "scratch":
        basin_pool.extend(compressed_scratch)
    else:
        # Tear mode: combine verified input lineages (for deep 40% ruin + crossover) WITH fresh blank-slate basins!
        for pr in in_progs:
            if check(pz, pr)[0]:
                basin_pool.append(pr)
        basin_pool.extend(compressed_scratch)

    if not basin_pool:
        for pr in in_progs:
            if check(pz, pr)[0]:
                basin_pool.append(pr)
    if not basin_pool:
        return in_progs[0] if in_progs else []

    ruin_inp = "".join(format_full_rec(pid, pz, pr) for pr in basin_pool)
    c_final = run_bin(
        ["bin/genesis_ruin", f"{s_ruin:.2f}", str(seed), "40", "6", "0.65"],
        ruin_inp,
        env,
        int(s_ruin) + 90,
    )

    candidates = list(basin_pool) + c_final
    best_valid = None
    for cand in candidates:
        if check(pz, cand)[0]:
            if best_valid is None or len(cand) < len(best_valid):
                best_valid = cand
    return best_valid if best_valid is not None else basin_pool[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--mode", choices=["tear", "scratch"], default="tear")
    args = ap.parse_args()

    raw = sys.stdin.read()
    if not raw.strip():
        return 0
    order, puzzles, progs = parse_stdin_records(raw)
    env = dict(os.environ, VW_CPU="1")

    for pid in order:
        best_prog = solve_one_puzzle(pid, puzzles[pid], progs[pid], args.secs, args.seed, args.mode, env)
        flat = " ".join(f"{o} {a} {b} {d}" for o, a, b, d in best_prog)
        sys.stdout.write(f"{pid} {len(best_prog)} {flat}\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
