#!/usr/bin/env python3
"""Deep Multiplicative Hub Teardown, Prefix-Truncated Hcub Resynthesis & Multi-Lineage Cascade Driver.

Modes:
  --mode scratch : 100% pure blank-slate synthesis from (starts, targets, limit) ONLY (ignores any input program!):
                     Stage 1: bin/hcub_construct --multi-out 3 (diverse live<=48 multi-scale cumulative-gain seeds)
                     Stage 2: bin/linear_arborescence_lns (multi-output {+,-} symbolic unfolding + LLL target tree)
                     Stage 3: bin/quotient_cluster_lns (multi-target ratio chaining + bilinear hub hitting-set)
                     Stage 4: bin/genesis_ruin (multi-basin crossover + deep hub ruin + slack-annealed knockout)
  --mode tear    : Generates 2 fresh blank-slate seeds AND 2-3 prefix-truncated Hcub-resynthesized basins
                   (cutting in_progs[0] and most-diverse alt lineage at cut_frac in {0.24, 0.38} ->
                    bin/hcub_construct --resume-prefix -> linear_arborescence_lns -> quotient_cluster_lns),
                   then feeds all verified lineages + resynthesized basins into bin/genesis_ruin.

Protocols:
  1) Stdin -> stdout (100% compatible with farm.py & toolbox.json):
     uv run python scripts/genesis_cascade.py --secs <secs> --seed <seed> [--mode tear|scratch]
  2) Multi-puzzle parallel benchmark & harvest runner:
     uv run python scripts/genesis_cascade.py --puzzles id1,id2,... --secs 40 --seeds 1,2 --mode tear --workers 4
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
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


def prog_value_set(pz: dict, prog: list) -> set[int]:
    R = [0] * pz["regs"]
    for i, v in enumerate(pz["start"]):
        R[i] = v
    vals: set[int] = set()
    for op, a, b, d in prog:
        x, y = R[a], R[b]
        if op == "+":
            v = x + y
        elif op == "-":
            v = x - y
        elif op == "*":
            v = x * y
        else:
            v = x // y
        R[d] = v
        vals.add(v)
    return vals


def calc_regpeak(pz: dict, prog: list) -> int:
    nr = pz["regs"]
    m = len(prog)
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


def run_bin(cmd: list[str], inp: str, env: dict, timeout_s: int) -> tuple[list[list], str]:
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
        return [], ""
    if proc.returncode != 0:
        return [], proc.stderr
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
    return out, proc.stderr


def parse_ruin_stats(stderr_text: str) -> dict[str, str]:
    stats: dict[str, str] = {}
    for line in reversed(stderr_text.splitlines()):
        if "genesis_ruin " in line:
            for m in re.finditer(r"(\w+)=([^\s]+)", line):
                stats[m.group(1)] = m.group(2)
            stats["_raw"] = line.strip()
            break
    return stats


def compress_seed(pid: str, pz: dict, seed_prog: list, per_lin: float, per_qc: float, seed: int, env: dict) -> list:
    cur = seed_prog
    if per_lin >= 0.4:
        c1, _ = run_bin(
            ["bin/linear_arborescence_lns", f"{per_lin:.2f}", str(seed)],
            format_full_rec(pid, pz, cur),
            env,
            int(per_lin) + 45,
        )
        if c1 and check(pz, c1[0])[0] and len(c1[0]) <= len(cur):
            cur = c1[0]
    if per_qc >= 0.4:
        c2, _ = run_bin(
            ["bin/quotient_cluster_lns", f"{per_qc:.2f}", str(seed + 13), "6", "96", "0.35"],
            format_full_rec(pid, pz, cur),
            env,
            int(per_qc) + 45,
        )
        if c2 and check(pz, c2[0])[0] and len(c2[0]) <= len(cur):
            cur = c2[0]
    return cur


def pick_most_diverse_alt(pz: dict, valid_in: list[list]) -> list | None:
    if len(valid_in) < 2:
        return None
    v0 = prog_value_set(pz, valid_in[0])
    best_alt = None
    best_j = 2.0
    for pr in valid_in[1:]:
        vp = prog_value_set(pz, pr)
        uni = len(v0 | vp)
        j = (len(v0 & vp) / uni) if uni else 1.0
        if j < best_j:
            best_j = j
            best_alt = pr
    return best_alt


def solve_one_puzzle(
    pid: str,
    pz: dict,
    in_progs: list[list],
    secs: float,
    seed: int,
    mode: str,
    env: dict,
) -> tuple[list, dict[str, str]]:
    valid_in: list[list] = []
    seen_sigs: set[tuple] = set()
    for pr in sorted(in_progs, key=len):
        if check(pz, pr)[0]:
            sig = tuple(tuple(x) for x in pr)
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                valid_in.append(pr)

    # Budget split:
    # - Blank-slate Hcub (~10% in tear, ~16% in scratch)
    # - Prefix-truncated Hcub resynthesis (~14% in tear, 0% in scratch)
    # - Linear Arborescence + Quotient Cluster compression (~18% total)
    # - Deep Ruin + Sub-Cone Transplant + Slack-Annealed Knockout (~58%+)
    if mode == "scratch":
        s_hcub = max(1.2, secs * 0.16)
        s_pref_total = 0.0
        s_comp_total = max(1.6, secs * 0.24)
        n_scratch = 3
    else:
        s_hcub = max(0.8, secs * 0.09)
        s_pref_total = max(1.2, secs * 0.14) if valid_in else 0.0
        s_comp_total = max(1.4, secs * 0.18)
        n_scratch = 2
    s_ruin = max(3.0, secs - s_hcub - s_pref_total - s_comp_total)

    hdr = format_puz_header(pid, pz) + "\n"
    scratch_seeds, _ = run_bin(
        ["bin/hcub_construct", f"{s_hcub:.2f}", str(seed), "14", "6", "0.40", "--multi-out", str(n_scratch)],
        hdr,
        env,
        int(s_hcub) + 45,
    )
    synth_seeds: list[list] = [p for p in scratch_seeds if check(pz, p)[0]]

    # Prefix-truncated Hcub resynthesis in tear mode (cut_frac in {0.24, 0.38} on best + diverse alt)
    prefix_seeds: list[list] = []
    if mode == "tear" and valid_in and s_pref_total > 0.0:
        pref_jobs: list[tuple[list, float, int]] = [
            (valid_in[0], 0.24, seed * 37 + 11),
            (valid_in[0], 0.38, seed * 37 + 23),
        ]
        div_alt = pick_most_diverse_alt(pz, valid_in)
        if div_alt is not None and secs >= 18.0:
            pref_jobs.append((div_alt, 0.38, seed * 37 + 41))
        elif secs >= 18.0:
            pref_jobs.append((valid_in[0], 0.52, seed * 37 + 41))
        per_pref = max(0.5, s_pref_total / len(pref_jobs))
        for src_p, cfrac, s_k in pref_jobs:
            res_p, _ = run_bin(
                [
                    "bin/hcub_construct",
                    f"{per_pref:.2f}",
                    str(s_k),
                    "14",
                    "6",
                    "0.40",
                    "--resume-prefix",
                    f"{cfrac:.2f}",
                ],
                format_full_rec(pid, pz, src_p),
                env,
                int(per_pref) + 45,
            )
            for p in res_p:
                if check(pz, p)[0]:
                    prefix_seeds.append(p)

    # Compress synthesized seeds (prioritize prefix-truncated basins first since they are closer to floor!)
    all_new_seeds = prefix_seeds + synth_seeds
    compressed_new: list[list] = []
    if all_new_seeds:
        per_each = s_comp_total / len(all_new_seeds)
        per_lin = per_each * 0.50
        per_qc = per_each * 0.50
        for idx, sp in enumerate(all_new_seeds):
            cur = compress_seed(pid, pz, sp, per_lin, per_qc, seed + idx * 29 + 5, env)
            compressed_new.append(cur)

    basin_pool: list[list] = []
    if mode == "scratch":
        basin_pool.extend(compressed_new)
    else:
        basin_pool.extend(valid_in)
        basin_pool.extend(compressed_new)

    if not basin_pool:
        basin_pool.extend(valid_in)
    if not basin_pool:
        return (in_progs[0] if in_progs else []), {}

    ruin_inp = "".join(format_full_rec(pid, pz, pr) for pr in basin_pool)
    c_final, ruin_err = run_bin(
        ["bin/genesis_ruin", f"{s_ruin:.2f}", str(seed), "38", "6", "0.65"],
        ruin_inp,
        env,
        int(s_ruin) + 120,
    )
    stats = parse_ruin_stats(ruin_err)
    stats["prefix_seeds"] = str(len(prefix_seeds))
    stats["scratch_seeds"] = str(len(synth_seeds))
    stats["basins_in"] = str(len(basin_pool))

    if os.environ.get("GENESIS_STATS", "0") != "0" and "_raw" in stats:
        sys.stderr.write(stats["_raw"] + "\n")
        sys.stderr.flush()

    candidates = list(basin_pool) + c_final
    best_valid = None
    for cand in candidates:
        if check(pz, cand)[0]:
            if best_valid is None or len(cand) < len(best_valid):
                best_valid = cand
    return (best_valid if best_valid is not None else basin_pool[0]), stats


def load_csv_progs(path: Path) -> dict[str, list]:
    if not path.exists():
        return {}
    out: dict[str, list] = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            out[r["id"]] = json.loads(r["program"])
    return out


def load_puzzle_lineages(
    pid: str,
    pz: dict,
    best_map: dict[str, list],
    floor_map: dict[str, list],
    extra_floor_maps: list[dict[str, list]],
) -> list[list]:
    progs: list[list] = []
    seen: set[tuple] = set()

    def add_if_valid(pr: list | None) -> None:
        if not pr:
            return
        if not check(pz, pr)[0]:
            return
        sig = tuple(tuple(x) for x in pr)
        if sig not in seen:
            seen.add(sig)
            progs.append(pr)

    # 1) Load outputs/puzzles/<pid>/{best,alt*}.in if present
    pdir = ROOT / "outputs" / "puzzles" / pid
    if pdir.is_dir():
        in_files: list[Path] = []
        best_in = pdir / "best.in"
        if best_in.exists():
            in_files.append(best_in)
        for fp in sorted(pdir.glob("alt*.in")):
            in_files.append(fp)
        for fp in in_files:
            try:
                _, _, parsed = parse_stdin_records(fp.read_text())
                for pr in parsed.get(pid, []):
                    add_if_valid(pr)
            except Exception:
                continue

    # 2) Always ensure outputs/best.csv and outputs/floor_apache.csv are included
    add_if_valid(best_map.get(pid))
    add_if_valid(floor_map.get(pid))

    # 3) If fewer than 2 lineages loaded, pull diverse local lineages from outputs/floors/*.csv
    if len(progs) < 3:
        for fm in extra_floor_maps:
            add_if_valid(fm.get(pid))
            if len(progs) >= 4:
                break

    progs.sort(key=len)
    return progs


def run_puzzles_mode(args: argparse.Namespace) -> int:
    puz_ids = [x.strip() for x in args.puzzles.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if not seeds:
        seeds = [args.seed]

    all_puzzles = load_puzzles(str(ROOT / "data" / "puzzles.csv"))
    best_map = load_csv_progs(ROOT / "outputs" / "best.csv")
    floor_map = load_csv_progs(ROOT / "outputs" / "floor_apache.csv")

    extra_floor_maps: list[dict[str, list]] = []
    for fp in sorted(glob.glob(str(ROOT / "outputs" / "floors" / "floor-*.csv")), reverse=True)[:4]:
        extra_floor_maps.append(load_csv_progs(Path(fp)))

    lineages_by_pid: dict[str, list[list]] = {}
    for pid in puz_ids:
        if pid not in all_puzzles:
            print(f"ERROR: unknown puzzle id {pid}", file=sys.stderr)
            return 1
        lineages_by_pid[pid] = load_puzzle_lineages(pid, all_puzzles[pid], best_map, floor_map, extra_floor_maps)

    env = dict(os.environ, VW_CPU="1")
    t0 = time.time()

    tasks: list[tuple[str, int]] = [(pid, sd) for pid in puz_ids for sd in seeds]
    results: dict[str, list[tuple[int, list, dict[str, str]]]] = {pid: [] for pid in puz_ids}

    def worker(pid: str, sd: int) -> tuple[str, int, list, dict[str, str]]:
        prog, stats = solve_one_puzzle(
            pid,
            all_puzzles[pid],
            lineages_by_pid[pid],
            args.secs,
            sd,
            args.mode,
            env,
        )
        return pid, sd, prog, stats

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(worker, pid, sd) for pid, sd in tasks]
        for fut in as_completed(futs):
            pid, sd, prog, stats = fut.result()
            results[pid].append((sd, prog, stats))

    tot_before = 0
    tot_after = 0
    invalid_cnt = 0
    improved_progs: dict[str, list] = {}
    all_best_progs: dict[str, list] = {}

    print(f"=== genesis_cascade --mode {args.mode} secs={args.secs} seeds={seeds} workers={args.workers} ===")
    for pid in puz_ids:
        pz = all_puzzles[pid]
        base_len = len(best_map[pid]) if pid in best_map else (len(lineages_by_pid[pid][0]) if lineages_by_pid[pid] else 10**9)
        floor_len = len(floor_map[pid]) if pid in floor_map else base_len

        best_prog = None
        sum_ruin = 0
        sum_xover = 0
        sum_sf = 0
        sum_ssf = 0
        sum_sst = 0
        sum_dfs = 0
        min_set = 10**9

        for sd, pr, st in sorted(results[pid], key=lambda x: x[0]):
            ok, msg = check(pz, pr)
            if not ok:
                invalid_cnt += 1
                print(f"INVALID {pid} seed={sd}: {msg}", file=sys.stderr)
                continue
            if best_prog is None or len(pr) < len(best_prog):
                best_prog = pr
            sum_ruin += int(st.get("ruin_acc", "0").split("(")[0])
            sum_xover += int(st.get("xover_acc", "0"))
            sum_sf += int(st.get("sched_fail", "0"))
            sum_dfs += int(st.get("dfs_wins", "0"))
            ssf_raw = st.get("strict_sched_fail", "0/0")
            if "/" in ssf_raw:
                a_s, b_s = ssf_raw.split("/", 1)
                sum_ssf += int(a_s)
                sum_sst += int(b_s)
            else:
                sum_ssf += int(ssf_raw)
            ms = int(st.get("min_set", str(len(pr))))
            if ms < min_set:
                min_set = ms

        if best_prog is None:
            invalid_cnt += 1
            print(f"{pid}: NO VALID PROGRAM", file=sys.stderr)
            continue

        all_best_progs[pid] = best_prog
        after_len = len(best_prog)
        delta = after_len - base_len
        rp = calc_regpeak(pz, best_prog)
        tot_before += base_len
        tot_after += after_len

        if after_len < base_len or after_len < floor_len:
            improved_progs[pid] = best_prog

        print(
            f"{pid}: before={base_len} after={after_len} delta={delta:+d} regpeak={rp} "
            f"lineages={len(lineages_by_pid[pid])} min_set={min_set} ruin_acc={sum_ruin} "
            f"xover_acc={sum_xover} sched_fail={sum_sf} strict_sched_fail={sum_ssf}/{sum_sst} "
            f"dfs_wins={sum_dfs} valid=OK"
        )

    elapsed = time.time() - t0
    print(
        f"SUMMARY: puzzles={len(puz_ids)} total_before={tot_before} total_after={tot_after} "
        f"total_delta={tot_after - tot_before:+d} improved={len(improved_progs)} invalid={invalid_cnt} "
        f"wall={elapsed:.1f}s"
    )

    # Save candidate CSV and immediately harvest any puzzle beating floor_apache.csv or best.csv!
    if improved_progs:
        out_dir = ROOT / "outputs" / "bench"
        out_dir.mkdir(parents=True, exist_ok=True)
        cand_csv = out_dir / f"genesis_cascade_{args.tag}_{int(time.time())}.csv"
        with cand_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            for pid in sorted(improved_progs):
                w.writerow([pid, json.dumps(improved_progs[pid], separators=(",", ":"))])
        print(f"HARVESTING {len(improved_progs)} improved puzzle(s) from {cand_csv} ...")
        hproc = subprocess.run(
            ["uv", "run", "python", "src/santa/harvest_own.py", str(cand_csv), "--tag", args.tag],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        sys.stdout.write(hproc.stdout)
        if hproc.stderr:
            sys.stderr.write(hproc.stderr)

    return 0 if invalid_cnt == 0 else 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", type=str, default="")
    ap.add_argument("--mode", choices=["tear", "scratch"], default="tear")
    ap.add_argument("--puzzles", type=str, default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", type=str, default="p0826_0154_deep_mult_teardown_anneal")
    args = ap.parse_args()

    if args.puzzles.strip():
        return run_puzzles_mode(args)

    raw = sys.stdin.read()
    if not raw.strip():
        return 0
    order, puzzles, progs = parse_stdin_records(raw)
    env = dict(os.environ, VW_CPU="1")

    for pid in order:
        best_prog, _ = solve_one_puzzle(pid, puzzles[pid], progs[pid], args.secs, args.seed, args.mode, env)
        flat = " ".join(f"{o} {a} {b} {d}" for o, a, b, d in best_prog)
        sys.stdout.write(f"{pid} {len(best_prog)} {flat}\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
