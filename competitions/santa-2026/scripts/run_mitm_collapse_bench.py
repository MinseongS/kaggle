#!/usr/bin/env python3
"""Multi-lineage Benchmark & --ortho-litmus Runner for bin/mitm_feedback_collapse.

Reads all available lineages in outputs/puzzles/<pid>/{best.in,alt1.in,alt2.in,alt3.in},
feeds them via stdin to bin/mitm_feedback_collapse, verifies EVERY output with
src/santa/verify.py (check), reports per-puzzle & aggregate telemetry, and saves
verified candidate programs to CSV for immediate harvesting.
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
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from santa.run import parse, to_line
from santa.verify import check, load_puzzles

csv.field_size_limit(1 << 30)

STAT_RE = re.compile(
    r"mitm_collapse\s+(?P<pid>\S+)\s+basins=(?P<basins>\d+)\s+init=(?P<init>\d+)\s+best=(?P<best>\d+)\s+"
    r"gain=(?P<gain>-?\d+)\s+iters=(?P<iters>\d+)\s+ruin_acc=(?P<ruin_acc>\d+)\s+mitm_hits=(?P<mitm_hits>\d+)\s+"
    r"graft_acc=(?P<graft_acc>\d+)\s+thm5_drops=(?P<thm5_drops>\d+)\s+sched_fail=(?P<sched_fail>\d+)\s+"
    r"strict_sched_fail=(?P<ssf>\d+)/(?P<sst>\d+)\s+dfs_wins=(?P<dfs_wins>\d+)\s+remat_wins=(?P<remat_wins>\d+)\s+"
    r"time=(?P<time>[0-9.]+)s"
)


def load_prog_csv(path: Path) -> dict[str, list]:
    if not path.exists():
        return {}
    return {r["id"]: json.loads(r["program"]) for r in csv.DictReader(path.open())}


def build_multi_lineage_stdin(pid: str, pz: dict, best_progs: dict[str, list]) -> tuple[str, list[int]]:
    """Collect best.in, alt1.in, alt2.in, alt3.in (fallback to best.csv if missing)."""
    pdir = ROOT / "outputs" / "puzzles" / pid
    chunks: list[str] = []
    lens: list[int] = []
    for fname in ("best.in", "alt1.in", "alt2.in", "alt3.in"):
        fp = pdir / fname
        if fp.exists():
            txt = fp.read_text().strip()
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            if len(lines) >= 2:
                chunks.append(lines[0] + "\n" + lines[1] + "\n")
                try:
                    lens.append(int(lines[1].split()[0]))
                except Exception:
                    pass
    if not chunks and pid in best_progs:
        pr = best_progs[pid]
        body = f"{len(pr)} " + " ".join(f"{o} {a} {b} {d}" for o, a, b, d in pr)
        chunks.append(to_line(pid, pz) + "\n" + body + "\n")
        lens.append(len(pr))
    return "".join(chunks), lens


def run_single(task: tuple) -> dict:
    pid, pz, inp_str, secs, seed, ruin_min, ruin_max, max_slack, litmus, bin_path = task
    cmd = [
        str(bin_path),
        f"{secs:.2f}",
        str(seed),
        str(ruin_min),
        str(ruin_max),
        str(max_slack),
    ]
    if litmus:
        cmd.append("--ortho-litmus")
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            input=inp_str,
            capture_output=True,
            text=True,
            timeout=int(secs) + 90,
        )
    except subprocess.TimeoutExpired:
        return {"pid": pid, "seed": seed, "ok": False, "error": "timeout", "elapsed": time.time() - t0}

    elapsed = time.time() - t0
    if proc.returncode != 0:
        return {"pid": pid, "seed": seed, "ok": False, "error": f"rc={proc.returncode} {proc.stderr[-300:]}", "elapsed": elapsed}

    prog = None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        out_pid, pr = parse(line)
        if out_pid == pid:
            prog = pr
            break

    if prog is None:
        return {"pid": pid, "seed": seed, "ok": False, "error": "no output", "elapsed": elapsed}

    valid, msg = check(pz, prog)
    m = STAT_RE.search(proc.stderr)
    stats = {k: (float(v) if k == "time" else int(v)) for k, v in m.groupdict().items() if k != "pid"} if m else {}
    return {
        "pid": pid,
        "seed": seed,
        "ok": valid,
        "verify_msg": msg,
        "prog": prog,
        "len": len(prog),
        "stats": stats,
        "stderr": proc.stderr.strip(),
        "elapsed": elapsed,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzles", required=True, help="Comma-separated puzzle IDs")
    ap.add_argument("--secs", type=float, default=55.0)
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ruin-min", type=int, default=25)
    ap.add_argument("--ruin-max", type=int, default=48)
    ap.add_argument("--max-slack", type=int, default=5)
    ap.add_argument("--litmus", action="store_true", help="Exclude best.in via --ortho-litmus")
    ap.add_argument("--bin", default="bin/mitm_feedback_collapse")
    ap.add_argument("--out-csv", default="", help="Optional CSV path to write best verified programs")
    ap.add_argument("--out-json", default="", help="Optional JSON path for detailed diagnostics")
    args = ap.parse_args()

    P = load_puzzles(str(ROOT / "data" / "puzzles.csv"))
    floor = load_prog_csv(ROOT / "outputs" / "floor_apache.csv")
    best_base = load_prog_csv(ROOT / "outputs" / "best.csv") or dict(floor)

    pids = [x.strip() for x in args.puzzles.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    bin_path = ROOT / args.bin

    tasks = []
    lineage_meta: dict[str, list[int]] = {}
    for pid in pids:
        inp_str, lens = build_multi_lineage_stdin(pid, P[pid], best_base)
        lineage_meta[pid] = lens
        for sd in seeds:
            tasks.append((pid, P[pid], inp_str, args.secs, sd, args.ruin_min, args.ruin_max, args.max_slack, args.litmus, bin_path))

    t0 = time.time()
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_single, t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            st = r.get("stats", {})
            print(
                f"[{r['pid']} s={r['seed']}] ok={r['ok']} init={st.get('init')} -> best={r.get('len')} "
                f"iters={st.get('iters')} ruin_acc={st.get('ruin_acc')} mitm_hits={st.get('mitm_hits')} "
                f"graft={st.get('graft_acc')} thm5={st.get('thm5_drops')} "
                f"sf={st.get('sched_fail')} ssf={st.get('ssf')}/{st.get('sst')} "
                f"dfs={st.get('dfs_wins')} remat={st.get('remat_wins')} t={r.get('elapsed', 0):.1f}s",
                flush=True,
            )

    # Aggregate per puzzle
    invalid = sum(1 for r in results if not r["ok"])
    by_pid: dict[str, list[dict]] = {pid: [] for pid in pids}
    for r in results:
        by_pid[r["pid"]].append(r)

    best_out: dict[str, list] = {}
    total_own_gain = 0
    total_init = 0
    total_new = 0
    total_sf = 0
    total_ssf = 0
    total_sst = 0
    litmus_ok = True
    rows_summary = []

    print("\n=== SUMMARY ===")
    for pid in pids:
        runs = [r for r in by_pid[pid] if r["ok"]]
        if not runs:
            print(f"{pid}: FAILED (no valid output)")
            litmus_ok = False
            continue
        best_r = min(runs, key=lambda x: x["len"])
        best_out[pid] = best_r["prog"]
        init_l = best_r["stats"].get("init", lineage_meta[pid][0] if lineage_meta[pid] else best_r["len"])
        new_l = best_r["len"]
        base_l = len(best_base[pid]) if pid in best_base else init_l
        own_gain = max(0, base_l - new_l)
        litmus_gain = init_l - new_l
        total_own_gain += own_gain
        total_init += init_l
        total_new += new_l

        ra = sum(r["stats"].get("ruin_acc", 0) for r in runs)
        mh = sum(r["stats"].get("mitm_hits", 0) for r in runs)
        sf = sum(r["stats"].get("sched_fail", 0) for r in runs)
        ssf = sum(r["stats"].get("ssf", 0) for r in runs)
        sst = sum(r["stats"].get("sst", 0) for r in runs)
        it = sum(r["stats"].get("iters", 0) for r in runs)
        total_sf += sf
        total_ssf += ssf
        total_sst += sst

        if args.litmus and not (new_l < init_l):
            litmus_ok = False

        rows_summary.append({
            "pid": pid,
            "base_best": base_l,
            "init": init_l,
            "new_best": new_l,
            "gain_vs_init": litmus_gain,
            "own_gain": own_gain,
            "iters": it,
            "ruin_acc": ra,
            "mitm_hits": mh,
            "sched_fail": sf,
            "strict_sched_fail": ssf,
            "strict_sched_tries": sst,
        })
        print(
            f"  {pid}: base={base_l} init={init_l} -> new={new_l} (d_init={litmus_gain:+d}, own_gain={own_gain:+d}) "
            f"iters={it} ruin_acc={ra} mitm_hits={mh} sf={sf} ssf={ssf}/{sst}"
        )

    wall = time.time() - t0
    print(
        f"TOTAL: puzzles={len(pids)} invalid={invalid} init_sum={total_init} -> new_sum={total_new} "
        f"(d_init={total_init - total_new:+d}) own_gain_delta={total_own_gain} "
        f"sched_fail={total_sf} strict_sched_fail={total_ssf}/{total_sst} wall={wall:.1f}s"
    )
    if args.litmus:
        print(f"LITMUS_PASSED={litmus_ok and invalid == 0 and total_ssf == 0}")

    if args.out_csv and best_out:
        out_p = Path(args.out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            for pid in sorted(best_out):
                w.writerow([pid, json.dumps(best_out[pid], separators=(",", ":"))])
        print(f"Wrote {len(best_out)} verified programs to {out_p}")

    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps({
            "litmus": args.litmus,
            "invalid": invalid,
            "own_gain_delta": total_own_gain,
            "total_init": total_init,
            "total_new": total_new,
            "sched_fail": total_sf,
            "strict_sched_fail": total_ssf,
            "strict_sched_tries": total_sst,
            "wall_s": round(wall, 2),
            "puzzles": rows_summary,
        }, indent=2))

    return 0 if invalid == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
