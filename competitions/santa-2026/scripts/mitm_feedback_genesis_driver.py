#!/usr/bin/env python3
"""Pure Blank-Slate 4-Stage Multi-Scale MITM Target-Feedback Genesis Driver & A/B Benchmark.

100% Pure Blank-Slate: extracts ONLY (id, limit, starts, targets) from data/puzzles.csv.
NEVER reads or passes any existing solution instructions to any solver binary.

Candidate pipeline (budget scaled from 45s = 24s / 4s / 4s / 13s):
  1. bin/mitm_feedback_construct <s1> <seed> <m2_cap> --multi-out 4
  2. bin/linear_arborescence_lns <s2> (on top blank-slate lineages)
  3. bin/quotient_cluster_lns <s3> (on top blank-slate lineages)
  4. bin/genesis_ruin <s4> (multi-lineage crossover over ONLY blank-slate lineages)

Control pipeline (identical budget split):
  1. bin/horner_superhub_construct <s1> <seed> 16 7 0.35 --multi-out 4
  2-4. Identical linear_arborescence_lns -> quotient_cluster_lns -> genesis_ruin
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from santa.run import parse, to_line
from santa.verify import check, load_puzzles

csv.field_size_limit(1 << 30)


def format_full_rec(pid: str, pz: dict, prog: list) -> str:
    body = f"{len(prog)} " + " ".join(f"{o} {a} {b} {d}" for o, a, b, d in prog)
    return to_line(pid, pz) + "\n" + body + "\n"


def calc_stats(pz: dict, prog: list) -> tuple[int, int]:
    """Return (regpeak, t_reused) for a verified program."""
    nr = pz["regs"]
    ns = len(pz["start"])
    R = [None] * nr
    ssa_reg = [-1] * nr
    ssa_val = list(pz["start"])
    ssa_uses = [0] * (ns + len(prog))
    for k, v in enumerate(pz["start"]):
        R[k] = v
        ssa_reg[k] = k
    last_read = [-1] * nr
    for s, (op, a, b, d) in enumerate(prog):
        last_read[a] = s
        last_read[b] = s
        va, vb = R[a], R[b]
        v = va + vb if op == "+" else (va - vb if op == "-" else (va * vb if op == "*" else va // vb))
        sa, sb = ssa_reg[a], ssa_reg[b]
        if sa >= 0:
            ssa_uses[sa] += 1
        if sb >= 0:
            ssa_uses[sb] += 1
        sid = ns + s
        ssa_val.append(v)
        R[d] = v
        ssa_reg[d] = sid
    tset = set(pz["targets"])
    reused = {ssa_val[i] for i in range(len(ssa_val)) if ssa_uses[i] > 0 and ssa_val[i] in tset}

    live = [False] * nr
    cur = 0
    for k in range(ns):
        if last_read[k] >= 0:
            live[k] = True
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
    return peak, len(reused)


def run_bin(cmd: list[str], inp: str, timeout_s: int) -> tuple[list[list], str]:
    env = dict(os.environ)
    env["VW_CPU"] = "1"
    try:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), input=inp, capture_output=True, text=True, env=env, timeout=timeout_s
        )
    except subprocess.TimeoutExpired:
        return [], "timeout"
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


def solve_one(task: tuple[str, dict, str, float, int, int]) -> dict:
    pid, pz, engine, secs, seed, m2_cap = task
    t0 = time.time()
    # Exact 24 / 4 / 4 / 13 split scaled to secs
    s1 = max(1.5, secs * (24.0 / 45.0))
    s2 = max(0.6, secs * (4.0 / 45.0))
    s3 = max(0.6, secs * (4.0 / 45.0))
    s4 = max(1.0, secs - s1 - s2 - s3)

    hdr = to_line(pid, pz) + "\n"
    if engine == "mitm_fb":
        s1_cmd = ["bin/mitm_feedback_construct", f"{s1:.2f}", str(seed), str(m2_cap), "--multi-out", "4"]
    else:
        s1_cmd = ["bin/horner_superhub_construct", f"{s1:.2f}", str(seed), "16", "7", "0.35", "--multi-out", "4"]

    raw_s1, s1_err = run_bin(s1_cmd, hdr, int(s1) + 90)
    valid_s1 = []
    invalid_cnt = 0
    for pr in raw_s1:
        ok, _ = check(pz, pr)
        if ok:
            valid_s1.append(pr)
        else:
            invalid_cnt += 1
    valid_s1.sort(key=len)
    s1_best = len(valid_s1[0]) if valid_s1 else 999999
    s1_reused = calc_stats(pz, valid_s1[0])[1] if valid_s1 else 0

    compressed: list[list] = []
    if valid_s1:
        n_comp = min(len(valid_s1), 4)
        per_s2 = max(0.4, s2 / n_comp)
        per_s3 = max(0.4, s3 / n_comp)
        for idx, sp in enumerate(valid_s1[:n_comp]):
            cur = sp
            c2, _ = run_bin(
                ["bin/linear_arborescence_lns", f"{per_s2:.2f}", str(seed + idx * 17)],
                format_full_rec(pid, pz, cur),
                int(per_s2) + 60,
            )
            if c2 and check(pz, c2[0])[0] and len(c2[0]) <= len(cur):
                cur = c2[0]
            c3, _ = run_bin(
                ["bin/quotient_cluster_lns", f"{per_s3:.2f}", str(seed + idx * 31), "6", "96", "0.35"],
                format_full_rec(pid, pz, cur),
                int(per_s3) + 60,
            )
            if c3 and check(pz, c3[0])[0] and len(c3[0]) <= len(cur):
                cur = c3[0]
            compressed.append(cur)
    s23_best = min((len(p) for p in compressed), default=999999)

    candidates = list(valid_s1) + list(compressed)
    if compressed:
        ruin_inp = "".join(format_full_rec(pid, pz, pr) for pr in compressed)
        c4, _ = run_bin(
            ["bin/genesis_ruin", f"{s4:.2f}", str(seed), "40", "6", "0.65"],
            ruin_inp,
            int(s4) + 120,
        )
        for pr in c4:
            if check(pz, pr)[0]:
                candidates.append(pr)
            else:
                invalid_cnt += 1

    best_prog = min(candidates, key=len) if candidates else []
    ok_final = bool(best_prog) and check(pz, best_prog)[0]
    rp, tr = calc_stats(pz, best_prog) if ok_final else (-1, 0)
    return {
        "pid": pid,
        "engine": engine,
        "seed": seed,
        "n_s1": len(valid_s1),
        "s1_best": s1_best,
        "s1_reused": s1_reused,
        "s23_best": s23_best,
        "final_len": len(best_prog) if ok_final else 999999,
        "valid": ok_final,
        "invalid_cnt": invalid_cnt,
        "regpeak": rp,
        "t_reused": tr,
        "n_targets": len(pz["targets"]),
        "elapsed": round(time.time() - t0, 2),
        "s1_diag": s1_err.strip().splitlines()[-1] if s1_err.strip() else "",
        "prog": best_prog if ok_final else [],
    }


def load_ref_lens(path: Path) -> dict[str, int]:
    """Read ONLY reference lengths for reporting (never feeds programs to solver)."""
    if not path.exists():
        return {}
    return {r["id"]: len(json.loads(r["program"])) for r in csv.DictReader(path.open())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzles", required=True, help="Comma-separated puzzle IDs")
    ap.add_argument("--secs", type=float, default=45.0)
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--m2-cap", type=int, default=380000)
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--out-csv", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    P = load_puzzles(str(ROOT / "data/puzzles.csv"))
    best_lens = load_ref_lens(ROOT / "outputs/best.csv")
    floor_lens = load_ref_lens(ROOT / "outputs/floor_apache.csv")
    pids = [x.strip() for x in args.puzzles.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    engines = ["mitm_fb"] if args.no_control else ["mitm_fb", "horner"]

    tasks = [(pid, P[pid], eng, args.secs, sd, args.m2_cap) for eng in engines for pid in pids for sd in seeds]
    results: list[dict] = []
    t_all = time.time()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(solve_one, t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            ref = best_lens.get(r["pid"], 0)
            ratio = (r["final_len"] / ref) if ref and r["valid"] else 0.0
            beat = " **BEAT_FLOOR!**" if (ref and r["valid"] and r["final_len"] < ref) else ""
            print(
                f"[{r['engine']:7s}] {r['pid']} s={r['seed']} "
                f"s1={r['s1_best']}({r['s1_reused']}/{r['n_targets']}) -> s23={r['s23_best']} -> fin={r['final_len']} "
                f"(ref={ref}, {ratio:.3f}x) tr={r['t_reused']}/{r['n_targets']} rp={r['regpeak']} "
                f"inv={r['invalid_cnt']} t={r['elapsed']}s{beat}",
                flush=True,
            )
            if r["s1_diag"]:
                print(f"    diag: {r['s1_diag']}", flush=True)

    # Summary A/B table
    by_key: dict[tuple[str, str], list[dict]] = {}
    for r in results:
        by_key.setdefault((r["engine"], r["pid"]), []).append(r)

    print("\n=== PURE BLANK-SLATE A/B SUMMARY ===", flush=True)
    header = f"{'puzzle':12s} {'floor':>5s} | {'mitm_s1':>7s} {'mitm_fin':>8s} {'ratio':>6s} {'tr':>5s} | {'ctrl_s1':>7s} {'ctrl_fin':>8s} {'ratio':>6s} | {'delta':>6s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)

    tot_floor = tot_cand = tot_ctrl = tot_cand_s1 = tot_ctrl_s1 = 0
    tot_invalid = 0
    best_cand_progs: dict[str, list] = {}
    beats: list[tuple[str, int, int]] = []

    for pid in pids:
        ref = best_lens.get(pid, floor_lens.get(pid, 0))
        tot_floor += ref
        c_runs = by_key.get(("mitm_fb", pid), [])
        h_runs = by_key.get(("horner", pid), [])
        for r in c_runs + h_runs:
            tot_invalid += r["invalid_cnt"] + (0 if r["valid"] else 1)

        c_best = min(c_runs, key=lambda x: x["final_len"]) if c_runs else None
        h_best = min(h_runs, key=lambda x: x["final_len"]) if h_runs else None
        c_fin = c_best["final_len"] if c_best else 999999
        c_s1 = min((r["s1_best"] for r in c_runs), default=999999)
        c_tr = f"{c_best['t_reused']}/{c_best['n_targets']}" if c_best else "-"
        h_fin = h_best["final_len"] if h_best else 0
        h_s1 = min((r["s1_best"] for r in h_runs), default=0)

        tot_cand += c_fin
        tot_cand_s1 += c_s1
        if h_best:
            tot_ctrl += h_fin
            tot_ctrl_s1 += h_s1
            delta_s = f"{c_fin - h_fin:+d}"
            h_rat = f"{h_fin / ref:.3f}x" if ref else "-"
        else:
            delta_s = "-"
            h_rat = "-"
        c_rat = f"{c_fin / ref:.3f}x" if ref else "-"
        print(
            f"{pid:12s} {ref:5d} | {c_s1:7d} {c_fin:8d} {c_rat:>6s} {c_tr:>5s} | {h_s1:7d} {h_fin:8d} {h_rat:>6s} | {delta_s:>6s}",
            flush=True,
        )
        if c_best and c_best["valid"]:
            best_cand_progs[pid] = c_best["prog"]
            if ref and c_fin < ref:
                beats.append((pid, c_fin, ref))

    print("-" * len(header), flush=True)
    c_tot_rat = f"{tot_cand / tot_floor:.3f}x" if tot_floor else "-"
    h_tot_rat = f"{tot_ctrl / tot_floor:.3f}x" if (tot_floor and tot_ctrl) else "-"
    tot_delta = f"{tot_cand - tot_ctrl:+d}" if tot_ctrl else "-"
    print(
        f"{'TOTAL':12s} {tot_floor:5d} | {tot_cand_s1:7d} {tot_cand:8d} {c_tot_rat:>6s} {'':>5s} | {tot_ctrl_s1:7d} {tot_ctrl:8d} {h_tot_rat:>6s} | {tot_delta:>6s}",
        flush=True,
    )
    print(f"invalid_total={tot_invalid} beats_floor={len(beats)} wall={time.time() - t_all:.1f}s", flush=True)
    for pid, clen, ref in beats:
        print(f"  FLOOR BEAT: {pid} {clen} < {ref} (save {ref - clen})", flush=True)

    if args.out_csv and best_cand_progs:
        out_p = Path(args.out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            for pid in pids:
                if pid in best_cand_progs:
                    w.writerow([pid, json.dumps(best_cand_progs[pid], separators=(",", ":"))])

    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        slim = [{k: v for k, v in r.items() if k != "prog"} for r in results]
        out_j.write_text(json.dumps({"results": slim, "tot_floor": tot_floor, "tot_cand": tot_cand, "tot_ctrl": tot_ctrl, "invalid_total": tot_invalid}, indent=2))

    return 0 if tot_invalid == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
