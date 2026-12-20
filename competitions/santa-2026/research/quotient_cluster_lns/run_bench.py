"""Driver and verification harness for bin/quotient_cluster_lns.

Usage:
  VW_CPU=1 uv run python research/quotient_cluster_lns/run_bench.py \
      --puzzles scored_0183,scored_0258 --secs 10 --seeds 1 \
      --out outputs/bench/p0183_0258_qclns_smoke.csv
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


def load_progs(path: Path) -> dict[str, list]:
    if not path.exists():
        return {}
    return {r["id"]: json.loads(r["program"]) for r in csv.DictReader(path.open())}


def prog_value_set(puz: dict, prog: list) -> set[int]:
    R: list[int | None] = [None] * puz["regs"]
    vals: set[int] = set()
    for k, v in enumerate(puz["start"]):
        R[k] = v
        vals.add(v)
    for op, i, j, d in prog:
        a, b = R[i], R[j]
        if a is None or b is None:
            return set()
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        else:
            v = a // b
        R[d] = v
        vals.add(v)
    return vals - set(puz["start"]) - set(puz["targets"])


def jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def parse_alt_in(path: Path) -> list | None:
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    if len(lines) < 2:
        return None
    f = lines[1].split()
    n = int(f[0])
    prog = []
    for k in range(n):
        op, a, b, d = f[1 + 4 * k : 5 + 4 * k]
        prog.append([op, int(a), int(b), int(d)])
    return prog


def load_pool_lineages(
    pool_csv: Path,
    target_pids: set[str],
    puzzles: dict[str, dict],
) -> dict[str, list[list]]:
    """Stream pool_programs.csv for Apache/CC0 programs belonging to target_pids."""
    out: dict[str, list[list]] = {pid: [] for pid in target_pids}
    if not pool_csv.exists():
        return out
    with pool_csv.open() as f:
        for r in csv.DictReader(f):
            pid = r["id"]
            if pid not in target_pids:
                continue
            lic = (r.get("source_license") or "").lower()
            if "apache" not in lic and "cc0" not in lic:
                continue
            try:
                prog = json.loads(r["program"])
            except Exception:
                continue
            ok, _ = check(puzzles[pid], prog)
            if ok:
                out[pid].append(prog)
    for pid in out:
        out[pid].sort(key=len)
    return out


def collect_lineages(
    pid: str,
    puz: dict,
    best_prog: list,
    pool_cands: list[list],
    max_alts: int = 3,
) -> list[list]:
    """Assemble [best] + alt*.in + top Apache/CC0 independent lineages (Jaccard < 0.5)."""
    chosen: list[list] = [best_prog]
    chosen_sets: list[set[int]] = [prog_value_set(puz, best_prog)]

    # 1. Load outputs/puzzles/<pid>/alt*.in if present
    pdir = ROOT / "outputs" / "puzzles" / pid
    if pdir.exists():
        for alt_path in sorted(pdir.glob("alt*.in")):
            if len(chosen) >= 1 + max_alts:
                break
            prog = parse_alt_in(alt_path)
            if prog is None:
                continue
            ok, _ = check(puz, prog)
            if not ok:
                continue
            vs = prog_value_set(puz, prog)
            if all(jaccard(vs, prev) < 0.85 for prev in chosen_sets):
                chosen.append(prog)
                chosen_sets.append(vs)

    # 2. Fill up to 2 independent lineages (Jaccard < 0.5) from pool_programs.csv
    added_pool = 0
    for prog in pool_cands:
        if len(chosen) >= 1 + max_alts or added_pool >= 2:
            break
        vs = prog_value_set(puz, prog)
        if all(jaccard(vs, prev) < 0.5 for prev in chosen_sets):
            chosen.append(prog)
            chosen_sets.append(vs)
            added_pool += 1

    return chosen


def fmt_multi_lineage_input(pid: str, puz: dict, lineages: list[list]) -> str:
    header = to_line(pid, puz)
    chunks = []
    for prog in lineages:
        body = f"{len(prog)} " + " ".join(f"{o} {a} {b} {d}" for o, a, b, d in prog)
        chunks.append(header + "\n" + body + "\n")
    return "".join(chunks)


def run_one(
    binary: Path,
    secs: float,
    seed: int,
    max_cluster_sz: int,
    knn_k: int,
    neutral_prob: float,
    pid: str,
    puz: dict,
    lineages: list[list],
) -> tuple[str, int, list, str, float]:
    cmd = [
        str(binary),
        f"{secs}",
        str(seed),
        str(max_cluster_sz),
        str(knn_k),
        f"{neutral_prob}",
    ]
    inp = fmt_multi_lineage_input(pid, puz, lineages)
    t0 = time.monotonic()
    r = subprocess.run(cmd, input=inp, capture_output=True, text=True, env=dict(os.environ))
    dt = time.monotonic() - t0
    if r.returncode != 0:
        raise RuntimeError(f"{binary.name} failed on {pid} seed={seed} (rc={r.returncode}): {r.stderr[-1000:]}")
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"{binary.name} empty stdout on {pid} seed={seed}: {r.stderr[-500:]}")
    out_pid, out_prog = parse(lines[-1])
    if out_pid != pid:
        raise RuntimeError(f"PID mismatch: expected {pid}, got {out_pid}")
    return pid, seed, out_prog, r.stderr.strip(), dt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzles", required=True, help="Comma-separated puzzle IDs")
    ap.add_argument("--secs", type=float, default=10.0)
    ap.add_argument("--seeds", default="1", help="Comma-separated integer seeds")
    ap.add_argument("--out", required=True, help="Output CSV path (id,program)")
    ap.add_argument("--max-cluster-sz", type=int, default=6)
    ap.add_argument("--knn-k", type=int, default=96)
    ap.add_argument("--neutral-prob", type=float, default=0.35)
    ap.add_argument("--jobs", type=int, default=0, help="Parallel workers (0=auto)")
    ap.add_argument("--bin", default=str(ROOT / "bin" / "quotient_cluster_lns"))
    ap.add_argument("--puzzles-csv", default=str(ROOT / "data" / "puzzles.csv"))
    ap.add_argument("--best-csv", default=str(ROOT / "outputs" / "best.csv"))
    ap.add_argument("--floor-csv", default=str(ROOT / "outputs" / "floor_apache.csv"))
    ap.add_argument(
        "--pool-csv",
        default=str(ROOT / "data" / "pub" / "santa-2026-frontier-history-pool" / "pool_programs.csv"),
    )
    args = ap.parse_args()

    pids = [p.strip() for p in args.puzzles.split(",") if p.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    binary = Path(args.bin)
    if not binary.exists():
        raise FileNotFoundError(f"Solver binary not found: {binary}")

    puzzles = load_puzzles(args.puzzles_csv)
    best_progs = load_progs(Path(args.best_csv))
    floor_progs = load_progs(Path(args.floor_csv))
    if not best_progs:
        best_progs = dict(floor_progs)

    pool_map = load_pool_lineages(Path(args.pool_csv), set(pids), puzzles)

    lineages_by_pid: dict[str, list[list]] = {}
    for pid in pids:
        lineages_by_pid[pid] = collect_lineages(pid, puzzles[pid], best_progs[pid], pool_map.get(pid, []))

    tasks = [(pid, seed) for pid in pids for seed in seeds]
    jobs = args.jobs if args.jobs > 0 else min(10, max(1, len(tasks)))

    t_all = time.monotonic()
    best_found: dict[str, list] = {pid: best_progs[pid] for pid in pids}
    logs_by_pid: dict[str, list[str]] = {pid: [] for pid in pids}
    invalid = 0

    def worker(item: tuple[str, int]):
        pid, seed = item
        return run_one(
            binary,
            args.secs,
            seed,
            args.max_cluster_sz,
            args.knn_k,
            args.neutral_prob,
            pid,
            puzzles[pid],
            lineages_by_pid[pid],
        )

    with ThreadPoolExecutor(max_workers=jobs) as ex:
        for pid, seed, prog, err, dt in ex.map(worker, tasks):
            ok, msg = check(puzzles[pid], prog)
            if not ok:
                invalid += 1
                print(f"INVALID {pid} seed={seed}: {msg}", file=sys.stderr)
            else:
                if len(prog) < len(best_found[pid]):
                    best_found[pid] = prog
            logs_by_pid[pid].append(f"s{seed}({dt:.1f}s): {err}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in pids:
            ok, msg = check(puzzles[pid], best_found[pid])
            if not ok:
                raise RuntimeError(f"Final verification failed on {pid}: {msg}")
            w.writerow([pid, json.dumps(best_found[pid], separators=(",", ":"))])

    tot_floor = 0
    tot_best = 0
    tot_cand = 0
    print(f"\n=== quotient_cluster_lns summary ({len(pids)} puzzles, seeds={seeds}, secs={args.secs}, wall={time.monotonic()-t_all:.1f}s) ===")
    for pid in pids:
        fl = len(floor_progs[pid]) if pid in floor_progs else len(best_progs[pid])
        bl = len(best_progs[pid])
        cl = len(best_found[pid])
        tot_floor += fl
        tot_best += bl
        tot_cand += cl
        g_fl = fl - cl
        g_bl = bl - cl
        print(
            f"  {pid}: lineages={len(lineages_by_pid[pid])} floor={fl} best={bl} cand={cl} "
            f"gain_floor={g_fl:+d} gain_best={g_bl:+d}"
        )
        for lg in logs_by_pid[pid]:
            print(f"    {lg}")
    print(
        f"TOTAL: floor={tot_floor} best={tot_best} cand={tot_cand} "
        f"gain_floor={tot_floor - tot_cand:+d} gain_best={tot_best - tot_cand:+d} "
        f"invalid={invalid} out={out_path}"
    )
    return 1 if invalid > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
