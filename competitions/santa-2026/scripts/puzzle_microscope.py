#!/usr/bin/env python3
"""Layer 1 (0 LLM tokens): Per-puzzle mathematical microscope + 10-day 1,000-puzzle rotation + Shared Toolbox sweep.

Modes:
  uv run python scripts/puzzle_microscope.py --batch-size 50 [--run-toolbox] [--jobs 6] [--ids id1,id2]

Outputs:
  - outputs/puzzles/<id>/profile.json  (per-puzzle detailed math + waste map)
  - outputs/pipeline/batch_latest.json (current batch selection: all_ids, triage_ids[10], deep_ids[2], toolbox_gains)
  - outputs/pipeline/batch_brief.md    (compact Markdown briefing for Layer 2 & Layer 3)
  - updates automation/rotation_state.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from santa.run import parse, to_line
from santa.verify import check, load_puzzles

csv.field_size_limit(1 << 30)

ROTATION_PATH = ROOT / "automation" / "rotation_state.json"
TOOLBOX_PATH = ROOT / "automation" / "toolbox.json"
OUT_PIPELINE = ROOT / "outputs" / "pipeline"
OUT_PUZZLES = ROOT / "outputs" / "puzzles"

# Primes <= 1000 for smoothness probe
def _primes_upto(n: int) -> list[int]:
    sieve = [True] * (n + 1)
    sieve[0] = sieve[1] = False
    for p in range(2, int(n**0.5) + 1):
        if sieve[p]:
            sieve[p * p : n + 1 : p] = [False] * len(range(p * p, n + 1, p))
    return [i for i, ok in enumerate(sieve) if ok]


PRIMES_1000 = _primes_upto(1000)


def lll_small_relations(targets: list[int], max_dim: int = 8) -> tuple[int, list]:
    """Fast LLL lattice reduction on up to `max_dim` targets to detect hidden small linear relations Σ c_i T_i = r."""
    n = min(len(targets), max_dim)
    if n < 3:
        return 0, []
    # Pick evenly spaced targets (or largest) to probe
    ts = targets[-n:]
    max_t = max(ts)
    max_bits = math.log2(max(max_t, 2))
    # Build (n) vectors of dim (n+1): [scale * T_i, 0, ..., W, ..., 0]
    W = max(1, int(max_t ** 0.35))
    B = []
    for i, t in enumerate(ts):
        v = [0] * (n + 1)
        v[0] = t
        v[i + 1] = W
        B.append(v)

    def dot(u, v):
        return sum(a * b for a, b in zip(u, v))

    def gram_schmidt(basis):
        m = len(basis)
        ortho = []
        mu = [[0.0] * m for _ in range(m)]
        norm2 = [0.0] * m
        for i in range(m):
            v = [float(x) for x in basis[i]]
            for j in range(i):
                if norm2[j] > 1e-18:
                    mu[i][j] = sum(basis[i][k] * ortho[j][k] for k in range(len(v))) / norm2[j]
                    for k in range(len(v)):
                        v[k] -= mu[i][j] * ortho[j][k]
            ortho.append(v)
            norm2[i] = sum(x * x for x in v)
        return mu, norm2

    mu, norm2 = gram_schmidt(B)
    k = 1
    iters = 0
    while k < n and iters < 250:
        iters += 1
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > 0.5:
                q = round(mu[k][j])
                if q != 0:
                    B[k] = [B[k][idx] - q * B[j][idx] for idx in range(n + 1)]
                    mu, norm2 = gram_schmidt(B)
        if norm2[k] >= (0.75 - mu[k][k - 1] ** 2) * norm2[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            mu, norm2 = gram_schmidt(B)
            k = max(k - 1, 1)

    hits = []
    for v in B:
        coeffs = [v[i + 1] // W for i in range(n)]
        l1 = sum(abs(c) for c in coeffs)
        nnz = sum(1 for c in coeffs if c != 0)
        if nnz >= 2 and l1 <= 12:
            rem = abs(v[0])
            rem_bits = math.log2(rem + 1)
            if rem_bits <= max_bits - 14:
                hits.append([coeffs, rem, round(max_bits - rem_bits, 1)])
    hits.sort(key=lambda x: -x[2])
    return len(hits), hits[:3]


def is_smooth_near(x: int, window: int = 20) -> bool:
    for d in range(-window, window + 1):
        v = x + d
        if v <= 1:
            continue
        for p in PRIMES_1000:
            while v % p == 0:
                v //= p
            if v == 1:
                return True
            if p * p > v:
                break
        if v <= 1000:
            return True
    return False


def load_progs(path: Path) -> dict[str, list]:
    if not path.exists():
        return {}
    return {r["id"]: json.loads(r["program"]) for r in csv.DictReader(path.open())}


def load_gap() -> dict[str, dict]:
    gp = ROOT / "outputs" / "gap.csv"
    if not gp.exists():
        subprocess.run(
            ["uv", "run", "python", "src/santa/gap.py", "outputs/floor_apache.csv"],
            cwd=str(ROOT),
            check=False,
            stdout=subprocess.DEVNULL,
        )
    if not gp.exists():
        return {}
    out = {}
    for r in csv.DictReader(gp.open()):
        out[r["id"]] = {
            "L": int(r["L"]),
            "L_hat": float(r["L_hat"]),
            "resid": float(r["resid"]),
            "regpeak": int(r["regpeak"]),
            "fresh": int(r["fresh"]),
            "basins": int(r["basins"]),
            "prio": float(r["prio"]),
            "bpi": float(r["bpi"]),
        }
    return out


def analyze_puzzle(pid: str, pz: dict, prog: list, gap_row: dict) -> dict:
    starts = pz["start"]
    targets = sorted(pz["targets"])
    target_set = set(targets)
    lim = pz["limit"]
    regs = pz["regs"]
    L = len(prog)

    # 1) Replay program to build exact DAG + live register curve
    R = [None] * regs
    reg_node = [None] * regs  # node index: -1..-k for starts, 0..L-1 for instrs
    for idx, v in enumerate(starts):
        R[idx] = v
        reg_node[idx] = -(idx + 1)

    last_read: dict[int, int] = {}
    for step, (op, a, b, d) in enumerate(prog):
        last_read[a] = step
        last_read[b] = step

    live = set(range(len(starts)))
    live_curve = []
    tight_steps = []
    values = []
    parents: list[tuple[int, int]] = []
    op_counts = Counter()
    first_target_step = L
    small_const_cnt = 0
    max_val_seen = max(starts) if starts else 0

    for step, (op, a, b, d) in enumerate(prog):
        va, vb = R[a], R[b]
        na, nb = reg_node[a], reg_node[b]
        if op == "+":
            val = va + vb
        elif op == "-":
            val = va - vb
        elif op == "*":
            val = va * vb
        else:
            val = va // vb
        op_counts[op] += 1
        values.append(val)
        parents.append((na, nb))
        if val < 4096:
            small_const_cnt += 1
        if val > max_val_seen:
            max_val_seen = val
        if val in target_set and first_target_step == L:
            first_target_step = step

        R[d] = val
        reg_node[d] = step
        live.add(d)
        cur_live = len(live)
        live_curve.append(cur_live)
        if cur_live >= 46:
            tight_steps.append(step)
        for r in (a, b):
            if last_read.get(r) == step and r != d:
                live.discard(r)

    # Reverse reachability: which targets depend on each instruction node
    dep_targets: list[set[int]] = [set() for _ in range(L)]
    seen_targets: set[int] = set()
    for step in range(L):
        if values[step] in target_set and values[step] not in seen_targets:
            dep_targets[step].add(values[step])
            seen_targets.add(values[step])
    for step in range(L - 1, -1, -1):
        dt = dep_targets[step]
        if not dt:
            continue
        pa, pb = parents[step]
        if pa >= 0:
            dep_targets[pa] |= dt
        if pb >= 0:
            dep_targets[pb] |= dt

    shared_backbone = []
    private_cone = 0
    # Track last step each instruction node is read to measure hub lifespan
    node_last_read = [step for step in range(L)]
    for step, (pa, pb) in enumerate(parents):
        if pa >= 0 and step > node_last_read[pa]:
            node_last_read[pa] = step
        if pb >= 0 and step > node_last_read[pb]:
            node_last_read[pb] = step

    hub_lifespans = []
    for step in range(L):
        val = values[step]
        if val in target_set:
            continue
        c = len(dep_targets[step])
        if c >= 2:
            shared_backbone.append((c, step, val))
            hub_lifespans.append(node_last_read[step] - step)
        elif c == 1:
            private_cone += 1
    shared_backbone.sort(reverse=True)
    top_hubs = [{"step": st, "val": v, "targets_hit": c} for c, st, v in shared_backbone[:5]]
    hub_life_avg = round(sum(hub_lifespans) / max(1, len(hub_lifespans)), 1)
    hub_life_max = max(hub_lifespans) if hub_lifespans else 0

    # 2) Number-theoretic target probes (fast O(nt^2))
    nt = len(targets)
    bits = [math.log2(max(t, 2)) for t in targets]
    max_ratio = max(targets) / max(1, lim)
    close_diffs = []
    shared_gcds = []
    near_ratios = []
    for i in range(nt):
        ti = targets[i]
        for j in range(i + 1, nt):
            tj = targets[j]
            diff = tj - ti
            if diff <= 65536:
                close_diffs.append([ti, tj, diff])
            g = math.gcd(ti, tj)
            if g > 1000 and g not in starts:
                shared_gcds.append([ti, tj, g])
            if ti > 0:
                q = round(tj / ti)
                if 2 <= q <= 256:
                    rem = abs(tj - q * ti)
                    if rem <= 4096:
                        near_ratios.append([ti, tj, q, rem])

    smooth_hits = sum(1 for t in targets if is_smooth_near(t, window=20)) if nt <= 45 else 0
    smooth_frac = round(smooth_hits / max(1, nt), 3)

    # 2b) Five extra zero-token mathematical probes
    # (1) LLL hidden linear relations Σ c_i T_i ≈ 0 (saves >=14 bits)
    lll_cnt, lll_sample = lll_small_relations(targets, max_dim=8)

    # (2) Shared Base-B Horner top-prefix collisions
    med_t = targets[nt // 2] if nt else 1
    cand_bases = [1 << 16, 1 << 20, 1 << 24, max(2, int(med_t ** 0.5))]
    horner_best = 0
    for B_base in cand_bases:
        if B_base < 16:
            continue
        qs = sorted(t // B_base for t in targets)
        # count targets whose top prefix is within ±2 of another target's prefix
        hits_q = sum(1 for idx in range(1, len(qs)) if qs[idx] - qs[idx - 1] <= 2)
        if hits_q > horner_best:
            horner_best = hits_q

    # (3) Target-to-target chaining jumps (consecutive T_i - T_{i-1} saves >=8 bits)
    chain_jumps = 0
    for idx in range(1, nt):
        diff = targets[idx] - targets[idx - 1]
        if diff > 0 and math.log2(diff) <= math.log2(targets[idx]) - 8:
            chain_jumps += 1

    # (4) Division-assisted scaling headroom (k*T <= value_limit for k>=2)
    div_mult_room = lim // max(1, targets[-1]) if targets else 1
    div_smooth_hits = 0
    if div_mult_room >= 2 and nt <= 45:
        k_max = min(5, div_mult_room)
        for t in targets:
            if any(is_smooth_near(k * t, window=10) for k in range(2, k_max + 1)):
                div_smooth_hits += 1

    # 3) Tags & composite waste score
    regpeak = max(live_curve) if live_curve else len(starts)
    resid = float(gap_row.get("resid", 0.0))
    basins = int(gap_row.get("basins", 0))
    fresh = int(gap_row.get("fresh", 0))

    tags = []
    if fresh:
        tags.append("fresh")
    if regpeak >= 47:
        tags.append("regwall")
    if L >= 94 and basins == 1:
        tags.append("maze")
    if max_ratio >= 0.85:
        tags.append("high_ratio")
    if first_target_step >= 28:
        tags.append("high_toolkit")
    if len(close_diffs) >= 2 or len(shared_gcds) >= 3 or len(near_ratios) >= 2:
        tags.append("shared_cluster")
    if smooth_frac >= 0.5:
        tags.append("smooth")
    if resid >= 8.0:
        tags.append("high_resid")
    if basins >= 2:
        tags.append("multi_lineage")
    if lll_cnt >= 1:
        tags.append("lll_hit")
    if horner_best >= max(3, nt // 4):
        tags.append("horner_prefix")
    if chain_jumps >= 3:
        tags.append("target_chain")
    if div_mult_room >= 2:
        tags.append("div_room")
    if regpeak >= 45 and hub_life_max >= int(0.65 * L) and hub_life_avg >= int(0.32 * L):
        tags.append("long_lifespan")

    waste_score = round(
        max(0.0, resid) * 2.0
        + (6.0 if fresh else 0.0)
        + (5.0 if regpeak >= 47 else 0.0)
        + (4.0 if (L >= 94 and basins == 1) else 0.0)
        + (3.0 if first_target_step >= 28 else 0.0)
        + (2.5 if "shared_cluster" in tags else 0.0),
        2,
    )

    return {
        "id": pid,
        "L": L,
        "L_hat": gap_row.get("L_hat", 0.0),
        "resid": resid,
        "bpi": gap_row.get("bpi", round(sum(bits) / max(1, L), 2)),
        "nt": nt,
        "nstart": len(starts),
        "starts": starts,
        "value_limit": lim,
        "max_target_limit_ratio": round(max_ratio, 4),
        "min_bits": round(min(bits), 1),
        "max_bits": round(max(bits), 1),
        "regpeak": regpeak,
        "tight_steps_ge46": len(tight_steps),
        "tight_span": [tight_steps[0], tight_steps[-1]] if tight_steps else [],
        "toolkit_len": first_target_step,
        "shared_backbone_cnt": len(shared_backbone),
        "private_cone_cnt": private_cone,
        "small_const_cnt": small_const_cnt,
        "op_counts": dict(op_counts),
        "top_hubs": top_hubs,
        "smooth_frac": smooth_frac,
        "close_diffs_cnt": len(close_diffs),
        "close_diffs_sample": close_diffs[:4],
        "shared_gcds_cnt": len(shared_gcds),
        "shared_gcds_sample": shared_gcds[:4],
        "near_ratios_cnt": len(near_ratios),
        "near_ratios_sample": near_ratios[:4],
        "lll_cnt": lll_cnt,
        "lll_sample": lll_sample,
        "horner_prefix_hits": horner_best,
        "chain_jumps": chain_jumps,
        "div_mult_room": div_mult_room,
        "div_smooth_hits": div_smooth_hits,
        "hub_life_avg": hub_life_avg,
        "hub_life_max": hub_life_max,
        "basins": basins,
        "fresh": fresh,
        "tags": tags,
        "waste_score": waste_score,
    }


def load_or_init_rotation(gap: dict[str, dict], P: dict | None = None, best: dict[str, list] | None = None, min_waste: float = 15.0) -> dict:
    if ROTATION_PATH.exists():
        rot = json.loads(ROTATION_PATH.read_text())
        if rot.get("min_waste") == min_waste:
            return rot
    # Score all puzzles to skip low-waste (already tight) puzzles unless fresh==1
    if P is not None and best is not None:
        scored = []
        for pid, gr in gap.items():
            if pid not in P or pid not in best:
                continue
            prof = analyze_puzzle(pid, P[pid], best[pid], gr)
            if prof["waste_score"] >= min_waste or prof["fresh"] == 1:
                scored.append((prof["waste_score"], prof["resid"], pid))
        scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
        ordered = [pid for _, _, pid in scored]
    else:
        ordered = [
            pid for pid, gr in sorted(gap.items(), key=lambda kv: (-kv[1]["fresh"], -kv[1]["prio"]))
            if gr["resid"] > 0 or gr["fresh"] == 1 or gr["regpeak"] >= 47
        ]
    return {
        "round": 1,
        "cursor": 0,
        "min_waste": min_waste,
        "batch_size_default": 50,
        "total_puzzles_in_round": len(ordered),
        "queue_order": ordered,
        "puzzles": {},
        "batches_completed": 0,
        "updated_at": "",
    }


def select_batch(rot: dict, gap: dict[str, dict], batch_size: int, explicit_ids: list[str] | None, P: dict | None = None, best: dict[str, list] | None = None) -> list[str]:
    if explicit_ids:
        return [pid for pid in explicit_ids if pid in gap]
    q = rot.get("queue_order", [])
    cur = int(rot.get("cursor", 0))
    if not q or cur >= len(q):
        # Advance round! Round 2+ focuses on top 200 highest waste puzzles (w>=28 priority)
        rot["round"] = int(rot.get("round", 1)) + 1
        if P is not None and best is not None:
            scored = []
            for pid, gr in gap.items():
                if pid in P and pid in best:
                    prof = analyze_puzzle(pid, P[pid], best[pid], gr)
                    scored.append((prof["waste_score"], prof["resid"], pid))
            scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
            ranked = [pid for _, _, pid in scored]
        else:
            ranked = [pid for pid, _ in sorted(gap.items(), key=lambda kv: (-kv[1]["fresh"], -kv[1]["prio"]))]
        q = ranked[:200] if rot["round"] >= 2 else ranked
        rot["queue_order"] = q
        rot["total_puzzles_in_round"] = len(q)
        cur = 0
    batch = q[cur : cur + batch_size]
    rot["cursor"] = cur + len(batch)
    rot["batches_completed"] = int(rot.get("batches_completed", 0)) + 1
    rot["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return batch


def run_toolbox_sweep(
    batch_profiles: list[dict],
    P: dict,
    best: dict[str, list],
    floor: dict[str, list],
    jobs: int,
    run_ts: str,
) -> dict:
    if not TOOLBOX_PATH.exists():
        return {"ran": False, "wins": 0, "gain": 0, "artifact": ""}
    tb = json.loads(TOOLBOX_PATH.read_text())
    tools = [t for t in tb.get("tools", []) if t.get("enabled", True)]
    if not tools:
        return {"ran": False, "wins": 0, "gain": 0, "artifact": ""}

    tasks = []
    base_seed = int(time.time()) % 100000
    for prof in batch_profiles:
        pid = prof["id"]
        tags = set(prof["tags"])
        for t_idx, tool in enumerate(tools):
            applies = tool.get("applies_tag", "all")
            if applies != "all" and applies not in tags:
                continue
            tasks.append((tool, pid, base_seed + t_idx * 1000))

    if not tasks:
        return {"ran": True, "tasks": 0, "wins": 0, "gain": 0, "artifact": ""}

    def _run_one(item):
        tool, pid, sd = item
        secs = float(tool.get("secs", 5))
        cmd = tool["cmd_template"].format(secs=f"{secs:g}", seed=sd)
        prog = best[pid]
        inp = to_line(pid, P[pid]) + "\n" + f"{len(prog)} " + " ".join(f"{o} {x} {y} {z}" for o, x, y, z in prog) + "\n"
        env = dict(os.environ, VW_CPU="1")
        proc = subprocess.run(
            ["bash", "-lc", cmd],
            cwd=str(ROOT),
            input=inp,
            capture_output=True,
            text=True,
            env=env,
            timeout=int(secs) + 90,
        )
        if proc.returncode != 0:
            return tool["name"], pid, None
        outs = [parse(l) for l in proc.stdout.splitlines() if l.strip()]
        if not outs:
            return tool["name"], pid, None
        cand = outs[0][1]
        ok, _ = check(P[pid], cand)
        if not ok or len(cand) >= len(prog):
            return tool["name"], pid, None
        return tool["name"], pid, cand

    wins_map: dict[str, list] = {}
    tool_gains = Counter()
    tool_runs = Counter()
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        for tname, pid, cand in ex.map(_run_one, tasks):
            tool_runs[tname] += 1
            if cand is not None:
                cur_best = wins_map.get(pid, best[pid])
                if len(cand) < len(cur_best):
                    gain = len(cur_best) - len(cand)
                    wins_map[pid] = cand
                    best[pid] = cand
                    tool_gains[tname] += gain

    # Update toolbox stats
    for tool in tb.get("tools", []):
        tn = tool["name"]
        tool["runs"] = int(tool.get("runs", 0)) + tool_runs[tn]
        tool["wins"] = int(tool.get("wins", 0)) + tool_gains[tn]
    TOOLBOX_PATH.write_text(json.dumps(tb, ensure_ascii=False, indent=2) + "\n")

    artifact = ""
    total_gain = 0
    if wins_map:
        out_csv = ROOT / "outputs" / "own" / f"toolbox-{run_ts}.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            for pid, prog in sorted(wins_map.items()):
                if len(prog) < len(floor.get(pid, prog)):
                    total_gain += len(floor[pid]) - len(prog)
                    w.writerow([pid, json.dumps(prog, separators=(",", ":"))])
        artifact = str(out_csv.relative_to(ROOT))

    return {
        "ran": True,
        "tasks": len(tasks),
        "wins": len(wins_map),
        "gain": total_gain,
        "artifact": artifact,
        "by_tool": dict(tool_gains),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=50, help="Puzzles per run (50 x 2/day = 100/day)")
    ap.add_argument("--min-waste", type=float, default=15.0, help="Skip low-waste puzzles (<min_waste, unless fresh==1)")
    ap.add_argument("--triage-k", type=int, default=10, help="Top puzzles sent to Layer 2 mini-batches")
    ap.add_argument("--deep-k", type=int, default=2, help="Top big-fish puzzles sent to Layer 3 Carbon dissection")
    ap.add_argument("--run-toolbox", action="store_true", help="Also run 0-token shared toolbox sweep on the batch")
    ap.add_argument("--no-advance", action="store_true", help="Do not advance rotation_state cursor (dry-run)")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--ids", default="", help="Optional comma-separated explicit puzzle IDs")
    args = ap.parse_args()

    run_ts = time.strftime("%Y%m%d-%H%M")
    P = load_puzzles(str(ROOT / "data" / "puzzles.csv"))
    floor = load_progs(ROOT / "outputs" / "floor_apache.csv")
    best = load_progs(ROOT / "outputs" / "best.csv") or dict(floor)
    gap = load_gap()

    rot = load_or_init_rotation(gap, P, best, min_waste=args.min_waste)
    orig_cursor = rot.get("cursor", 0)
    explicit = [x.strip() for x in args.ids.split(",") if x.strip()] if args.ids else None
    batch_ids = select_batch(rot, gap, args.batch_size, explicit, P, best)

    t0 = time.time()
    profiles = []
    for pid in batch_ids:
        prof = analyze_puzzle(pid, P[pid], best[pid], gap.get(pid, {}))
        profiles.append(prof)
        pdir = OUT_PUZZLES / pid
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "profile.json").write_text(json.dumps(prof, ensure_ascii=False, indent=2) + "\n")
        pst = rot.setdefault("puzzles", {}).setdefault(pid, {})
        pst["scanned_round"] = rot["round"]
        pst["last_len"] = prof["L"]
        pst["tags"] = prof["tags"]
        pst["waste_score"] = prof["waste_score"]

    tb_res = {"ran": False, "wins": 0, "gain": 0, "artifact": ""}
    if args.run_toolbox:
        tb_res = run_toolbox_sweep(profiles, P, best, floor, args.jobs, run_ts)

    # Re-sort batch by waste_score desc for Layer 2 & Layer 3 funnel
    ranked = sorted(profiles, key=lambda x: (-x["waste_score"], -x["resid"], -x["L"]))
    deep_ids = [p["id"] for p in ranked[: args.deep_k]]
    triage_ids = [p["id"] for p in ranked[: args.triage_k]]

    if args.no_advance:
        rot["cursor"] = orig_cursor
    else:
        ROTATION_PATH.parent.mkdir(parents=True, exist_ok=True)
        ROTATION_PATH.write_text(json.dumps(rot, ensure_ascii=False, indent=2) + "\n")

    tag_counts = Counter(t for p in profiles for t in p["tags"])
    batch_payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "round": rot["round"],
        "cursor": rot["cursor"],
        "total_in_round": rot["total_puzzles_in_round"],
        "batch_size": len(batch_ids),
        "batch_ids": batch_ids,
        "triage_ids": triage_ids,
        "deep_ids": deep_ids,
        "tag_counts": dict(tag_counts),
        "toolbox_sweep": tb_res,
        "top_profiles": ranked[: args.triage_k],
    }
    OUT_PIPELINE.mkdir(parents=True, exist_ok=True)
    (OUT_PIPELINE / "batch_latest.json").write_text(json.dumps(batch_payload, ensure_ascii=False, indent=2) + "\n")

    # Compact Markdown summary for Layer 2 & Layer 3
    lines = [
        f"### Layer 1 Microscope Batch (Round {rot['round']} · {rot['cursor']}/{rot['total_puzzles_in_round']} puzzles · {len(batch_ids)} scanned in {batch_payload['elapsed_sec']}s)",
        f"- Tag distribution: `{dict(tag_counts)}`",
        f"- Toolbox 0-token sweep: `{tb_res}`",
        f"- **Layer 3 Deep Dissection Targets ({len(deep_ids)})**: `{deep_ids}`",
        f"- **Layer 2 Triage Targets ({len(triage_ids)})**: `{triage_ids}`",
        "",
        "| id | L | resid | regpeak | tight46 | tk_len | hubs | ratio | diffs/gcds/rat | smooth | waste | tags |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p in ranked[: args.triage_k]:
        rel = f"{p['close_diffs_cnt']}/{p['shared_gcds_cnt']}/{p['near_ratios_cnt']}"
        lines.append(
            f"| {p['id']} | {p['L']} | {p['resid']:+.1f} | {p['regpeak']} | {p['tight_steps_ge46']} "
            f"| {p['toolkit_len']} | {p['shared_backbone_cnt']} | {p['max_target_limit_ratio']:.2f} "
            f"| {rel} | {p['smooth_frac']:.0%} | {p['waste_score']} | {','.join(p['tags'])} |"
        )
    (OUT_PIPELINE / "batch_brief.md").write_text("\n".join(lines) + "\n")
    print(
        f"microscope round={rot['round']} progress={rot['cursor']}/{rot['total_puzzles_in_round']} "
        f"batch={len(batch_ids)} elapsed={batch_payload['elapsed_sec']}s "
        f"deep={deep_ids} triage={triage_ids[:5]}... toolbox_gain={tb_res['gain']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
