#!/usr/bin/env python3
"""Multi-Basin Vertical Target-Cluster Super-Hub Ruin & Symbolic Collapse Driver.

Drives bin/superhub_ruin_collapse with:
  1) --ortho-litmus mode:
     Loads ONLY outputs/puzzles/<id>/alt*.in (STRICTLY excluding best.in / best.csv / floor_apache.csv)
     and proves real downward collapse strictly below init_min (resolving Layer 2 ortho_only bottleneck).
  2) Multi-Basin Full Run mode (--puzzles without --ortho-litmus):
     Loads outputs/puzzles/<id>/{best,alt*}.in (+ best.csv fallback when best.in is absent, e.g. scored_0353),
     generates 2-4 fresh orthogonal seeds via bin/horner_superhub_construct & bin/hcub_construct --resume-prefix,
     and runs bin/superhub_ruin_collapse over the enriched multi-basin pool.
  3) Stdin -> Stdout mode (omitting --puzzles):
     100% compatible with farm.py / toolbox.json multi-lineage stdin protocol.

All candidate programs are strictly verified with src/santa/verify.py (check()).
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from santa.run import parse
from santa.verify import check, load_puzzles

csv.field_size_limit(1 << 30)

STATS_RE = re.compile(
    r"superhub_ruin_collapse\s+(?P<pid>\S+)\s+"
    r"basins=(?P<basins>\d+)\s+init=(?P<init>\d+)\s+best_len=(?P<best_len>\d+)\s+"
    r"gain=(?P<gain>-?\d+)\s+min_set=(?P<min_set>\d+)\s+iters=(?P<iters>\d+)\s+"
    r"acc=(?P<acc>\d+)\s+ruin_acc=(?P<ruin_acc>\d+)\(V=(?P<ruin_v>\d+),B=(?P<ruin_b>\d+),C=(?P<ruin_c>\d+),A=(?P<ruin_a>\d+)\)\s+"
    r"superhub=(?P<superhub>\d+)\s+add_col=(?P<add_col>\d+)\s+xover=(?P<xover>\d+)\s+"
    r"wins=(?P<wins>\d+)\s+sched_fail=(?P<sched_fail>\d+)\s+"
    r"strict_sched_fail=(?P<strict_sched_fail>\d+)/(?P<strict_sched_tries>\d+)\s+"
    r"dfs_wins=(?P<dfs_wins>\d+)\s+remat_wins=(?P<remat_wins>\d+)\s+time=(?P<time>[0-9.]+)s"
)


def format_puz_header(pid: str, pz: dict) -> str:
    ns = len(pz["start"])
    nt = len(pz["targets"])
    s_str = " ".join(str(x) for x in pz["start"])
    t_str = " ".join(str(x) for x in pz["targets"])
    return f"{pid} {pz['limit']} {ns} {s_str} {nt} {t_str}"


def format_full_rec(pid: str, pz: dict, prog: list) -> str:
    body = f"{len(prog)} " + " ".join(f"{o} {a} {b} {d}" for o, a, b, d in prog)
    return format_puz_header(pid, pz) + "\n" + body + "\n"


def load_in_file(path: Path) -> list:
    toks = path.read_text().split()
    ns = int(toks[2])
    i = 3 + ns
    nt = int(toks[i])
    i += 1 + nt
    plen = int(toks[i])
    i += 1
    return [
        [toks[i + 4 * k], int(toks[i + 4 * k + 1]), int(toks[i + 4 * k + 2]), int(toks[i + 4 * k + 3])]
        for k in range(plen)
    ]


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


def prog_value_set(pz: dict, prog: list) -> set[int]:
    R = [0] * pz["regs"]
    for i, v in enumerate(pz["start"]):
        R[i] = v
    vals: set[int] = set()
    for o, a, b, d in prog:
        x, y = R[a], R[b]
        if o == "+":
            v = x + y
        elif o == "-":
            v = x - y
        elif o == "*":
            v = x * y
        else:
            v = x // y
        R[d] = v
        vals.add(v)
    return vals


def dedup_valid(pz: dict, progs: list[list], max_n: int = 10) -> list[list]:
    seen = set()
    out = []
    for pr in sorted(progs, key=len):
        if not pr or not check(pz, pr)[0]:
            continue
        sig = tuple(tuple(x) for x in pr)
        if sig not in seen:
            seen.add(sig)
            out.append(pr)
            if len(out) >= max_n:
                break
    return out


def run_bin(cmd: list[str], inp: str, env: dict, timeout_s: int) -> tuple[list[list], str, int]:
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
        out_text = proc.stdout
        err_text = proc.stderr
        rc = proc.returncode
    except subprocess.TimeoutExpired as e:
        out_text = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        err_text = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
        rc = -9
    progs = []
    for line in out_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            _, pr = parse(line)
            progs.append(pr)
        except Exception:
            continue
    return progs, err_text, rc


def parse_stats(err_text: str) -> dict:
    for line in reversed(err_text.splitlines()):
        m = STATS_RE.search(line)
        if m:
            d = m.groupdict()
            out = {"pid": d["pid"], "time": float(d["time"])}
            for k, v in d.items():
                if k not in ("pid", "time"):
                    out[k] = int(v)
            return out
    return {}


def generate_ortho_seeds(pid: str, pz: dict, base_progs: list[list], seed_budget: float, seed: int, env: dict) -> list[list]:
    """Generate 2-4 fresh orthogonal seeds via horner_superhub_construct & hcub_construct --resume-prefix."""
    if seed_budget < 1.2:
        return []
    seeds_out: list[list] = []
    hdr = format_puz_header(pid, pz) + "\n"

    horner_bin = ROOT / "bin/horner_superhub_construct"
    hcub_bin = ROOT / "bin/hcub_construct"

    s_horner = seed_budget * 0.50 if (horner_bin.exists() and hcub_bin.exists() and base_progs) else seed_budget
    s_pref = seed_budget - s_horner

    if horner_bin.exists() and s_horner >= 0.8:
        progs, _, rc = run_bin(
            ["bin/horner_superhub_construct", f"{s_horner:.2f}", str(seed * 19 + 7), "14", "6", "0.35", "--multi-out", "2"],
            hdr,
            env,
            int(s_horner) + 25,
        )
        if rc == 0:
            for p in progs:
                if check(pz, p)[0]:
                    seeds_out.append(p)

    if hcub_bin.exists() and base_progs and s_pref >= 0.8:
        pref_targets = [(base_progs[0], 0.34, seed * 37 + 11)]
        if len(base_progs) >= 2 and s_pref >= 2.0:
            pref_targets.append((base_progs[1], 0.38, seed * 37 + 29))
        elif s_pref >= 2.0:
            pref_targets.append((base_progs[0], 0.24, seed * 37 + 29))
        per_p = max(0.6, s_pref / len(pref_targets))
        for src_p, frac, sd in pref_targets:
            progs, _, rc = run_bin(
                ["bin/hcub_construct", f"{per_p:.2f}", str(sd), "14", "6", "0.40", "--resume-prefix", f"{frac:.2f}"],
                format_full_rec(pid, pz, src_p),
                env,
                int(per_p) + 25,
            )
            if rc == 0:
                for p in progs:
                    if check(pz, p)[0]:
                        seeds_out.append(p)
    return seeds_out


def solve_one_run(
    pid: str,
    pz: dict,
    init_progs: list[list],
    secs: float,
    seed: int,
    ruin_pct: int,
    slack_cap: int,
    t0_temp: float,
    ortho_litmus: bool,
    env: dict,
) -> tuple[list, dict]:
    t_wall0 = time.time()
    valid_init = dedup_valid(pz, init_progs, max_n=8)
    if not valid_init:
        return [], {
            "pid": pid,
            "seed": seed,
            "rc": -1,
            "valid": False,
            "invalid": 1,
            "init_min": 999999,
            "final_len": 999999,
            "elapsed": 0.0,
        }

    init_min = len(valid_init[0])
    pool = list(valid_init)

    # In multi-basin non-litmus mode, enrich pool with 2-4 fresh orthogonal seeds (<= 12% of secs, max 7s)
    extra_seeds_n = 0
    s_ruin = secs
    if not ortho_litmus and secs >= 12.0:
        seed_budget = min(7.0, max(2.0, secs * 0.12))
        extra = generate_ortho_seeds(pid, pz, valid_init, seed_budget, seed, env)
        extra_seeds_n = len(extra)
        pool = dedup_valid(pz, valid_init + extra, max_n=10)
        s_ruin = max(4.0, secs - seed_budget)

    inp = "".join(format_full_rec(pid, pz, pr) for pr in pool)
    # Generous wall-clock subprocess timeout (binary has strict internal deadline guards)
    timeout_s = int(s_ruin) + 45
    cmd = [
        "bin/superhub_ruin_collapse",
        f"{s_ruin:.2f}",
        str(seed),
        str(ruin_pct),
        str(slack_cap),
        f"{t0_temp:.2f}",
    ]
    out_progs, err_text, rc = run_bin(cmd, inp, env, timeout_s)
    st = parse_stats(err_text)

    invalid_cnt = 0
    best_prog = valid_init[0]
    for cand in out_progs:
        ok, _ = check(pz, cand)
        if not ok:
            invalid_cnt += 1
            continue
        if len(cand) < len(best_prog):
            best_prog = cand

    ok_final, _ = check(pz, best_prog)
    rp = calc_regpeak(pz, best_prog) if ok_final else -1
    if not ok_final or rp > 48:
        invalid_cnt += 1

    elapsed = time.time() - t_wall0
    rec = {
        "pid": pid,
        "seed": seed,
        "rc": rc,
        "timeout": (rc == -9),
        "valid": ok_final and rp <= 48 and invalid_cnt == 0,
        "invalid": invalid_cnt,
        "n_basins": len(pool),
        "n_extra_seeds": extra_seeds_n,
        "init_min": init_min,
        "final_len": len(best_prog),
        "delta_vs_init": len(best_prog) - init_min,
        "regpeak": rp,
        "iters": st.get("iters", 0),
        "acc": st.get("acc", 0),
        "ruin_acc": st.get("ruin_acc", 0),
        "ruin_v": st.get("ruin_v", 0),
        "ruin_b": st.get("ruin_b", 0),
        "ruin_c": st.get("ruin_c", 0),
        "ruin_a": st.get("ruin_a", 0),
        "superhub_hits": st.get("superhub", 0),
        "add_collapse_wins": st.get("add_col", 0),
        "xover_acc": st.get("xover", 0),
        "wins": st.get("wins", 0),
        "sched_fail": st.get("sched_fail", 0),
        "strict_sched_fail": st.get("strict_sched_fail", 0),
        "strict_sched_tries": st.get("strict_sched_tries", 0),
        "dfs_wins": st.get("dfs_wins", 0),
        "remat_wins": st.get("remat_wins", 0),
        "elapsed": round(elapsed, 2),
        "err_tail": err_text.strip().splitlines()[-1] if err_text.strip() else "",
    }
    return best_prog, rec


def load_csv_progs(path: Path) -> dict[str, list]:
    if not path.exists():
        return {}
    return {r["id"]: json.loads(r["program"]) for r in csv.DictReader(path.open())}


def load_puzzle_pool(
    pid: str,
    pz: dict,
    ortho_litmus: bool,
    best_csv: dict[str, list],
    floor_csv: dict[str, list],
) -> list[list]:
    pdir = ROOT / "outputs/puzzles" / pid
    progs: list[list] = []
    if ortho_litmus:
        # STRICT LITMUS RULE: ONLY alt*.in, NEVER best.in / best.csv / floor_apache.csv!
        for f in sorted(pdir.glob("alt*.in")):
            try:
                progs.append(load_in_file(f))
            except Exception:
                pass
    else:
        # Multi-basin run: best.in + alt*.in + best.csv/floor fallback (e.g. scored_0353)
        if pid in best_csv:
            progs.append(best_csv[pid])
        if pid in floor_csv:
            progs.append(floor_csv[pid])
        best_in = pdir / "best.in"
        if best_in.exists():
            try:
                progs.append(load_in_file(best_in))
            except Exception:
                pass
        for f in sorted(pdir.glob("alt*.in")):
            try:
                progs.append(load_in_file(f))
            except Exception:
                pass
        # Also include any orthogonal exported seeds in the puzzle directory if compact
        for f in sorted(pdir.glob("w*.in")):
            try:
                progs.append(load_in_file(f))
            except Exception:
                pass
    return dedup_valid(pz, progs, max_n=8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ortho-litmus", action="store_true", help="Exclude best.in/best.csv; test collapse on alt1..3 ONLY")
    ap.add_argument("--puzzles", default="", help="Comma-separated puzzle IDs")
    ap.add_argument("--puzzles-csv", default="data/puzzles.csv")
    ap.add_argument("--floor-csv", default="outputs/floor_apache.csv")
    ap.add_argument("--best-csv", default="outputs/best.csv")
    ap.add_argument("--secs", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", default="", help="Comma-separated seeds")
    ap.add_argument("--ruin-pct", type=int, default=38)
    ap.add_argument("--slack-cap", type=int, default=6)
    ap.add_argument("--t0", type=float, default=0.65)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default="", help="Output JSON report path (+ companion _progs.csv)")
    ap.add_argument("--harvest-tag", default="", help="Optional harvest_own.py tag")
    args = ap.parse_args()

    env = dict(os.environ, VW_CPU="1")

    # Mode 1: Stdin -> Stdout (farm.py compatible)
    if not args.puzzles:
        raw = sys.stdin.read()
        if not raw.strip():
            return 0
        order, puzzles, progs = parse_stdin_records(raw)
        for pid in order:
            best_pr, _ = solve_one_run(
                pid,
                puzzles[pid],
                progs[pid],
                args.secs,
                args.seed,
                args.ruin_pct,
                args.slack_cap,
                args.t0,
                args.ortho_litmus,
                env,
            )
            flat = " ".join(f"{o} {a} {b} {d}" for o, a, b, d in best_pr)
            sys.stdout.write(f"{pid} {len(best_pr)} {flat}\n")
            sys.stdout.flush()
        return 0

    # Mode 2: Benchmark / Litmus mode (--puzzles)
    P = load_puzzles(ROOT / args.puzzles_csv)
    floor_csv = load_csv_progs(ROOT / args.floor_csv)
    best_csv = load_csv_progs(ROOT / args.best_csv)
    pids = [x.strip() for x in args.puzzles.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()] if args.seeds else [args.seed]

    pools: dict[str, list[list]] = {}
    for pid in pids:
        pools[pid] = load_puzzle_pool(pid, P[pid], args.ortho_litmus, best_csv, floor_csv)

    t_all = time.time()
    tasks = [(pid, sd) for pid in pids for sd in seeds]
    per_puz_best: dict[str, tuple[list, dict]] = {}
    all_runs: list[dict] = []

    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(tasks)))) as ex:
        fut_map = {
            ex.submit(
                solve_one_run,
                pid,
                P[pid],
                pools[pid],
                args.secs,
                sd,
                args.ruin_pct,
                args.slack_cap,
                args.t0,
                args.ortho_litmus,
                env,
            ): (pid, sd)
            for pid, sd in tasks
        }
        for fut in as_completed(fut_map):
            pid, _ = fut_map[fut]
            prog, rec = fut.result()
            all_runs.append(rec)
            prev = per_puz_best.get(pid)
            if rec["valid"] and (prev is None or len(prog) < len(prev[0])):
                per_puz_best[pid] = (prog, rec)

    mode_lbl = "ORTHO-LITMUS (alt1..3 ONLY, NO best.in)" if args.ortho_litmus else "MULTI-BASIN SUPERHUB COLLAPSE"
    print(f"\n=== {mode_lbl} ({len(pids)} puzzles, seeds={seeds}, secs={args.secs}, ruin={args.ruin_pct}%, slack={args.slack_cap}) ===")
    print(
        f"{'puzzle':<13} {'ref':>5} {'init':>5} {'final':>5} {'dInit':>6} {'dRef':>6} "
        f"{'ruin(V/B/C/A)':>15} {'shub':>5} {'addC':>5} {'sFail':>6} {'remat':>5} {'pk':>3} {'rc':>3}"
    )
    print("-" * 102)

    total_invalid = sum(r["invalid"] for r in all_runs)
    total_timeouts = sum(1 for r in all_runs if r["timeout"])
    total_sched_fail = sum(r["sched_fail"] for r in all_runs)
    total_strict_sched_fail = sum(r["strict_sched_fail"] for r in all_runs)
    total_strict_sched_tries = sum(r["strict_sched_tries"] for r in all_runs)
    total_dfs_wins = sum(r["dfs_wins"] for r in all_runs)
    total_remat_wins = sum(r["remat_wins"] for r in all_runs)
    total_superhub = sum(r["superhub_hits"] for r in all_runs)
    total_add_col = sum(r["add_collapse_wins"] for r in all_runs)

    beat_init_cnt = 0
    beat_ref_cnt = 0
    net_gain_vs_init = 0
    net_gain_vs_ref = 0
    sum_ref = 0
    sum_init = 0
    sum_final = 0
    per_puzzle_report = {}

    for pid in pids:
        ref_len = len(best_csv[pid]) if pid in best_csv else (len(floor_csv[pid]) if pid in floor_csv else -1)
        p_runs = [r for r in all_runs if r["pid"] == pid]
        ruin_v = sum(r["ruin_v"] for r in p_runs)
        ruin_b = sum(r["ruin_b"] for r in p_runs)
        ruin_c = sum(r["ruin_c"] for r in p_runs)
        ruin_a = sum(r["ruin_a"] for r in p_runs)
        shub = sum(r["superhub_hits"] for r in p_runs)
        addc = sum(r["add_collapse_wins"] for r in p_runs)
        sfail = sum(r["strict_sched_fail"] for r in p_runs)
        remw = sum(r["remat_wins"] for r in p_runs)
        worst_rc = min((r["rc"] for r in p_runs), default=-1)

        if pid in per_puz_best:
            prog, best_rec = per_puz_best[pid]
            L = len(prog)
            init_m = best_rec["init_min"]
            d_init = L - init_m
            d_ref = (L - ref_len) if ref_len > 0 else 0
            if d_init < 0:
                beat_init_cnt += 1
                net_gain_vs_init += -d_init
            if ref_len > 0 and d_ref < 0:
                beat_ref_cnt += 1
                net_gain_vs_ref += -d_ref
            sum_init += init_m
            sum_final += L
            if ref_len > 0:
                sum_ref += ref_len
            ruin_str = f"{ruin_v}/{ruin_b}/{ruin_c}/{ruin_a}"
            print(
                f"{pid:<13} {ref_len:>5} {init_m:>5} {L:>5} {d_init:>+6} {d_ref:>+6} "
                f"{ruin_str:>15} {shub:>5} {addc:>5} {sfail:>6} {remw:>5} {best_rec['regpeak']:>3} {worst_rc:>3}"
            )
            per_puzzle_report[pid] = {
                "ref_best": ref_len,
                "init_min": init_m,
                "final_len": L,
                "delta_vs_init": d_init,
                "delta_vs_ref": d_ref,
                "regpeak": best_rec["regpeak"],
                "ruin_v": ruin_v,
                "ruin_b": ruin_b,
                "ruin_c": ruin_c,
                "ruin_a": ruin_a,
                "superhub_hits": shub,
                "add_collapse_wins": addc,
                "sched_fail": sum(r["sched_fail"] for r in p_runs),
                "strict_sched_fail": sfail,
                "strict_sched_tries": sum(r["strict_sched_tries"] for r in p_runs),
                "dfs_wins": sum(r["dfs_wins"] for r in p_runs),
                "remat_wins": remw,
                "worst_rc": worst_rc,
                "runs": p_runs,
            }
        else:
            print(f"{pid:<13} {ref_len:>5} {'-':>5} {'FAIL':>5} {'-':>6} {'-':>6} {'-':>15} {shub:>5} {addc:>5} {sfail:>6} {remw:>5} {'-':>3} {worst_rc:>3}")
            per_puzzle_report[pid] = {"ref_best": ref_len, "valid": False, "runs": p_runs}

    print("-" * 102)
    print(
        f"SUMMARY: valid={len(per_puz_best)}/{len(pids)} invalid={total_invalid} timeouts={total_timeouts} "
        f"beat_init={beat_init_cnt}(-{net_gain_vs_init}) beat_ref={beat_ref_cnt}(-{net_gain_vs_ref}) "
        f"sum={sum_final} (init={sum_init}, ref={sum_ref}) "
        f"superhub={total_superhub} add_col={total_add_col} "
        f"sched_fail={total_sched_fail} strict_sched_fail={total_strict_sched_fail}/{total_strict_sched_tries} "
        f"dfs_wins={total_dfs_wins} remat_wins={total_remat_wins} wall={time.time() - t_all:.1f}s"
    )

    csv_path: Path | None = None
    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".json":
            summary = {
                "ortho_litmus": args.ortho_litmus,
                "puzzles": pids,
                "seeds": seeds,
                "secs": args.secs,
                "ruin_pct": args.ruin_pct,
                "slack_cap": args.slack_cap,
                "valid_puzzles": len(per_puz_best),
                "invalid": total_invalid,
                "timeouts": total_timeouts,
                "beat_init_cnt": beat_init_cnt,
                "net_gain_vs_init": net_gain_vs_init,
                "beat_ref_cnt": beat_ref_cnt,
                "net_gain_vs_ref": net_gain_vs_ref,
                "sum_init": sum_init,
                "sum_ref": sum_ref,
                "sum_final": sum_final,
                "superhub_hits": total_superhub,
                "add_collapse_wins": total_add_col,
                "sched_fail": total_sched_fail,
                "strict_sched_fail": total_strict_sched_fail,
                "strict_sched_tries": total_strict_sched_tries,
                "dfs_wins": total_dfs_wins,
                "remat_wins": total_remat_wins,
                "wall_secs": round(time.time() - t_all, 2),
                "per_puzzle": per_puzzle_report,
            }
            out_path.write_text(json.dumps(summary, indent=2))
            print(f"Saved JSON report to {out_path}")
            csv_path = out_path.with_name(out_path.stem + "_progs.csv")
        else:
            csv_path = out_path

        if csv_path is not None and per_puz_best:
            with csv_path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                for pid in pids:
                    if pid in per_puz_best:
                        prog, _ = per_puz_best[pid]
                        if check(P[pid], prog)[0]:
                            w.writerow([pid, json.dumps(prog, separators=(",", ":"))])
            print(f"Saved {len(per_puz_best)} verified programs to {csv_path}")

        if args.harvest_tag and csv_path is not None and beat_ref_cnt > 0:
            subprocess.run(
                [sys.executable, str(ROOT / "src/santa/harvest_own.py"), str(csv_path), "--tag", args.harvest_tag],
                cwd=str(ROOT),
                check=False,
            )

    if total_invalid > 0 or total_timeouts > 0:
        return 1
    if args.ortho_litmus and beat_init_cnt == 0:
        print("ORTHO-LITMUS WARNING: no collapse strictly below init_min.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
