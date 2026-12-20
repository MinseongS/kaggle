"""Track C background compute farm for santa-2026.

Features:
  - Runs at low OS priority (nice 15) using limited cores (default 6 of 12 on M4 Pro).
  - Reads solver portfolio from automation/farm_portfolio.json (UCB-like yield weighting).
  - Prioritizes fresh puzzles (changed vs previous floor), then gap.csv prio order.
  - Bench-aware: pauses launching new tasks whenever /tmp/agy-bench.active exists.
  - Verifies every result with santa.verify.check and atomically merges improvements into outputs/own/farm-best.csv.

Subcommands:
  status [--json]
  start [--jobs 6]
  stop
  ensure-running [--jobs 6]
  run-loop [--jobs 6] [--batch 12]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from santa.run import parse, to_line
from santa.verify import check, load_puzzles

csv.field_size_limit(1 << 30)

ROOT = Path(__file__).resolve().parents[2]
PORTFOLIO_PATH = ROOT / "automation" / "farm_portfolio.json"
FARM_DIR = ROOT / "outputs" / "farm"
PID_FILE = FARM_DIR / "farm.pid"
STATE_FILE = FARM_DIR / "state.json"
STATS_FILE = FARM_DIR / "stats.json"
LOG_FILE = FARM_DIR / "farm.log"
FARM_BEST = ROOT / "outputs" / "own" / "farm-best.csv"
BENCH_ACTIVE = Path("/tmp/agy-bench.active")


def log(msg: str) -> None:
    FARM_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n"
    sys.stdout.write(line)
    sys.stdout.flush()


def read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def load_progs(path: Path) -> dict[str, list]:
    if not path.exists():
        return {}
    return {r["id"]: json.loads(r["program"]) for r in csv.DictReader(path.open())}


def save_progs_atomic(path: Path, progs: dict[str, list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in sorted(progs):
            w.writerow([pid, json.dumps(progs[pid], separators=(",", ":"))])
    tmp.replace(path)


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def get_running_pid() -> int | None:
    if not PID_FILE.exists():
        return None
    try:
        pid = int(PID_FILE.read_text().strip())
    except ValueError:
        return None
    return pid if pid_alive(pid) else None


def load_gap_rows() -> list[dict]:
    gp = ROOT / "outputs" / "gap.csv"
    if not gp.exists():
        return []
    rows = []
    puz_dir = ROOT / "outputs" / "puzzles"
    for r in csv.DictReader(gp.open()):
        pid = r["id"]
        regpeak = int(r["regpeak"])
        L = int(r["L"])
        fresh = int(r["fresh"])
        basins = int(r["basins"])
        resid = float(r.get("resid", 0.0))
        tags = set()
        if fresh:
            tags.add("fresh")
        if regpeak >= 47:
            tags.add("regwall")
        elif regpeak <= 42 and resid >= 5.0:
            tags.add("nonwall")
        if L >= 94 and basins == 1:
            tags.add("maze")
        if basins >= 2:
            tags.add("multi_lineage")
        prof_path = puz_dir / pid / "profile.json"
        if prof_path.exists():
            try:
                prof = json.loads(prof_path.read_text())
                tags.update(prof.get("tags", []))
            except Exception:
                pass
        rows.append({
            "id": pid,
            "L": L,
            "resid": resid,
            "regpeak": regpeak,
            "fresh": fresh,
            "basins": basins,
            "prio": float(r["prio"]),
            "tags": tags,
        })
    return rows


def filter_segment(rows: list[dict], segment: str) -> list[dict]:
    if not segment or segment in ("all", "fresh_and_top_prio"):
        sel = [r for r in rows if r["resid"] > 2.0 or r["fresh"] == 1]
    else:
        wanted = {s.strip() for s in segment.split(",") if s.strip()}
        sel = [r for r in rows if (r["tags"] & wanted) and (r["resid"] > 1.0 or r["fresh"] == 1)]
    if not sel:
        sel = list(rows)
    # Prioritize fresh first, then high residual / prio
    sel.sort(key=lambda r: (-r["fresh"], -r["prio"]))
    return sel


def select_solver(solvers: list[dict], stats: dict) -> dict:
    enabled = [s for s in solvers if s.get("enabled", True)]
    if not enabled:
        raise RuntimeError("No enabled solvers in automation/farm_portfolio.json")
    total_runs = sum(stats.get(s["name"], {}).get("runs", 0) for s in enabled) + 1
    best_score = -1.0
    chosen = enabled[0]
    for s in enabled:
        st = stats.get(s["name"], {"runs": 0, "cpu_sec": 0.0, "gain": 0})
        runs = st.get("runs", 0)
        cpu_h = max(st.get("cpu_sec", 0.0) / 3600.0, 1e-3)
        base_w = float(s.get("weight", 1.0))
        if runs == 0:
            score = 1e6 * base_w
        else:
            exploit = (st.get("gain", 0) / cpu_h)
            explore = math.sqrt(2.0 * math.log(total_runs + 1) / runs)
            score = base_w * (exploit + explore + 0.05)
        score += random.uniform(0, 1e-4)
        if score > best_score:
            best_score = score
            chosen = s
    return chosen


def run_one_task(solver: dict, pid: str, puzzle: dict, prog: list, seed: int) -> tuple[str, int, list | None, float]:
    secs = float(solver.get("secs_per_puzzle", 60))
    cmd_tpl = solver["cmd_template"]
    cmd = cmd_tpl.format(secs=f"{secs:g}", seed=seed)
    inp = to_line(pid, puzzle) + "\n" + f"{len(prog)} " + " ".join(f"{o} {x} {y} {z}" for o, x, y, z in prog) + "\n"
    if solver.get("multi_lineage"):
        pdir = ROOT / "outputs" / "puzzles" / pid
        if pdir.exists():
            for ap in sorted(pdir.glob("alt*.in"))[:3]:
                try:
                    inp += ap.read_text()
                except Exception:
                    pass
    env = dict(os.environ, VW_CPU="1")
    t0 = time.time()
    proc = subprocess.run(
        ["bash", "-lc", cmd],
        cwd=str(ROOT),
        input=inp,
        capture_output=True,
        text=True,
        env=env,
        timeout=int(secs) * 2 + 180,
    )
    elapsed = time.time() - t0
    if proc.returncode != 0:
        return pid, 0, None, elapsed
    outs = [parse(l) for l in proc.stdout.splitlines() if l.strip()]
    if not outs:
        return pid, 0, None, elapsed
    best_cand = None
    any_invalid = False
    for _, cand in outs:
        ok, _ = check(puzzle, cand)
        if not ok:
            any_invalid = True
            continue
        if best_cand is None or len(cand) < len(best_cand):
            best_cand = cand
    if best_cand is None:
        return pid, (-1 if any_invalid else 0), None, elapsed
    gain = max(0, len(prog) - len(best_cand))
    return pid, gain, (best_cand if gain > 0 else None), elapsed


def cmd_run_loop(args: argparse.Namespace) -> int:
    FARM_DIR.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(f"{os.getpid()}\n")
    try:
        os.nice(15)
    except OSError:
        pass

    stopping = False

    def _handle_sig(_sig, _frame):
        nonlocal stopping
        stopping = True
        log("received stop signal; shutting down after current batch")

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    P = load_puzzles(str(ROOT / "data" / "puzzles.csv"))
    log(f"farm run-loop started pid={os.getpid()} jobs={args.jobs} batch={args.batch}")

    while not stopping:
        if BENCH_ACTIVE.exists():
            log("bench lock active (/tmp/agy-bench.active); pausing 15s")
            time.sleep(15)
            continue

        portfolio = read_json(PORTFOLIO_PATH, {"solvers": []})
        solvers = [s for s in portfolio.get("solvers", []) if s.get("enabled", True)]
        if not solvers:
            log("no enabled solvers; sleeping 60s")
            time.sleep(60)
            continue

        floor = load_progs(ROOT / "outputs" / "floor_apache.csv")
        best = load_progs(ROOT / "outputs" / "best.csv") or dict(floor)
        farm_best = load_progs(FARM_BEST)
        for pid, pr in farm_best.items():
            if pid not in best or len(pr) < len(best[pid]):
                best[pid] = pr

        stats = read_json(STATS_FILE, {})
        state = read_json(STATE_FILE, {"scanned": {}, "counts": {}})
        scanned = state.setdefault("scanned", {})
        counts = state.setdefault("counts", {})

        solver = select_solver(solvers, stats)
        gap_rows = filter_segment(load_gap_rows(), solver.get("segment", "fresh_and_top_prio"))
        sname = solver["name"]

        def _passes_at_cur_len(pid: str) -> int:
            cur_l = len(best.get(pid, []))
            if scanned.get(f"{sname}:{pid}") != cur_l:
                return 0
            return max(1, int(counts.get(f"{sname}:{pid}:{cur_l}", 1)))

        # Sort by (passes at current length asc, fresh desc, prio desc) so Pass 2+ rotates cleanly across the whole segment!
        ranked_pool = sorted(gap_rows, key=lambda r: (_passes_at_cur_len(r["id"]), -r["fresh"], -r["prio"]))
        batch_rows = ranked_pool[: args.batch]
        if not batch_rows:
            time.sleep(30)
            continue

        log(
            f"batch solver={sname} seg={solver.get('segment')} n={len(batch_rows)} "
            f"secs={solver.get('secs_per_puzzle')} ids={[r['id'] for r in batch_rows[:4]]}..."
        )

        # Wait again if bench started right before execution
        if BENCH_ACTIVE.exists():
            continue

        base_seed = int(time.time()) % 100000
        tasks = [
            (r["id"], P[r["id"]], best[r["id"]], base_seed + i)
            for i, r in enumerate(batch_rows)
            if r["id"] in P and r["id"] in best
        ]

        batch_gain = 0
        batch_cpu = 0.0
        batch_invalid = 0
        new_wins = 0

        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            futs = [ex.submit(run_one_task, solver, pid, pz, pr, sd) for pid, pz, pr, sd in tasks]
            for f in futs:
                try:
                    pid, gain, new_prog, elapsed = f.result()
                except Exception as exc:
                    log(f"task error: {exc}")
                    continue
                batch_cpu += elapsed
                new_l = len(best[pid]) - max(0, gain)
                scanned[f"{sname}:{pid}"] = new_l
                ckey = f"{sname}:{pid}:{new_l}"
                counts[ckey] = (1 if gain > 0 else int(counts.get(ckey, 0)) + 1)
                if gain == -1:
                    batch_invalid += 1
                    log(f"INVALID output {pid} from {sname}")
                elif gain > 0 and new_prog is not None:
                    fL = len(floor.get(pid, new_prog))
                    if len(new_prog) < len(best[pid]):
                        best[pid] = new_prog
                    if len(new_prog) < fL and (pid not in farm_best or len(new_prog) < len(farm_best[pid])):
                        farm_best[pid] = new_prog
                        new_wins += 1
                        batch_gain += gain
                        log(f"WIN {sname} {pid}: -{gain} (now {len(new_prog)} vs floor {fL})")

        if new_wins > 0:
            save_progs_atomic(FARM_BEST, farm_best)

        st = stats.setdefault(sname, {"runs": 0, "cpu_sec": 0.0, "gain": 0, "invalid": 0, "last_batch_at": ""})
        st["runs"] += len(tasks)
        st["cpu_sec"] += float(len(tasks)) * float(solver.get("secs_per_puzzle", 60))
        st["gain"] += batch_gain
        st["invalid"] += batch_invalid
        st["last_batch_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        write_json(STATS_FILE, stats)
        write_json(STATE_FILE, state)
        log(f"batch done solver={sname} tasks={len(tasks)} wins={new_wins} gain={batch_gain} invalid={batch_invalid}")

    try:
        PID_FILE.unlink()
    except FileNotFoundError:
        pass
    log("farm run-loop exited cleanly")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    pid = get_running_pid()
    stats = read_json(STATS_FILE, {})
    farm_best = load_progs(FARM_BEST)
    floor = load_progs(ROOT / "outputs" / "floor_apache.csv")
    own_gain = sum(max(0, len(floor[k]) - len(v)) for k, v in farm_best.items() if k in floor)
    payload = {
        "running": pid is not None,
        "pid": pid,
        "bench_paused": BENCH_ACTIVE.exists(),
        "farm_best_puzzles": len(farm_best),
        "own_gain_vs_floor": own_gain,
        "solvers": stats,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(
            f"farm running={payload['running']} pid={pid} bench_paused={payload['bench_paused']} "
            f"wins_puzzles={payload['farm_best_puzzles']} own_gain={own_gain}"
        )
        for name, st in stats.items():
            print(f"  - {name}: runs={st['runs']} cpu_h={st['cpu_sec']/3600:.2f} gain={st['gain']} invalid={st['invalid']}")
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    pid = get_running_pid()
    if pid is not None:
        print(f"farm already running (pid={pid})")
        return 0
    FARM_DIR.mkdir(parents=True, exist_ok=True)
    log_fh = LOG_FILE.open("a")
    proc = subprocess.Popen(
        ["caffeinate", "-i", "uv", "run", "python", "src/santa/farm.py", "run-loop", "--jobs", str(args.jobs)],
        cwd=str(ROOT),
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    PID_FILE.write_text(f"{proc.pid}\n")
    print(f"started farm pid={proc.pid} jobs={args.jobs} log={LOG_FILE}")
    return 0


def cmd_stop(_: argparse.Namespace) -> int:
    pid = get_running_pid()
    if pid is None:
        print("farm not running")
        return 0
    os.kill(pid, signal.SIGTERM)
    print(f"sent SIGTERM to farm pid={pid}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status")
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=cmd_status)

    p_start = sub.add_parser("start")
    p_start.add_argument("--jobs", type=int, default=6)
    p_start.set_defaults(func=cmd_start)

    p_ens = sub.add_parser("ensure-running")
    p_ens.add_argument("--jobs", type=int, default=6)
    p_ens.set_defaults(func=cmd_start)

    p_stop = sub.add_parser("stop")
    p_stop.set_defaults(func=cmd_stop)

    p_loop = sub.add_parser("run-loop")
    p_loop.add_argument("--jobs", type=int, default=6)
    p_loop.add_argument("--batch", type=int, default=12)
    p_loop.set_defaults(func=cmd_run_loop)

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
