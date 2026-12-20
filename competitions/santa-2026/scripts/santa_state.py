#!/usr/bin/env python3
"""Stage 0 state briefing generator for santa-2026 (0 LLM tokens).

Refreshes outputs/gap.csv (via src/santa/gap.py) and synthesizes:
  - outputs/pipeline/state_snapshot.json
  - outputs/pipeline/state_brief.md
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "pipeline"


def run_gap_refresh() -> None:
    floor = ROOT / "outputs" / "floor_apache.csv"
    if not floor.exists():
        return
    subprocess.run(
        ["uv", "run", "python", "src/santa/gap.py", "outputs/floor_apache.csv"],
        cwd=str(ROOT),
        check=False,
        stdout=subprocess.DEVNULL,
    )


def parse_latest_daily() -> dict:
    log_path = ROOT / "automation" / "daily_log.md"
    if not log_path.exists():
        return {}
    txt = log_path.read_text(errors="replace")
    floor_m = re.findall(r"floor\(public, license-safe\) (\d+) \| best (\d+) \| own gain vs floor: ([^\n|]+)", txt)
    lb_m = re.findall(
        r"\[([^\]]+UTC)\] teams (\d+) \| #1 (\d+) \| #10 (\d+) \| gold\(#(\d+)\) (\d+) \| silver\(#(\d+)\) (\d+) \| bronze\(#(\d+)\) (\d+) \| me ([0-9.]+) rank (\d+)",
        txt,
    )
    proj_m = re.findall(
        r"(first|gold|silver|bronze): ([-\d.]+)/day → 마감 예상 (\d+) \(감속 가정\) ~ (\d+) \(선형\)",
        txt,
    )
    out = {}
    if floor_m:
        f, b, own = floor_m[-1]
        out["floor"] = int(f)
        out["best"] = int(b)
        out["own_gain"] = own.strip()
    if lb_m:
        utc, teams, p1, p10, gn, g, sn, s, bn, b, me, rank = lb_m[-1]
        out.update({
            "lb_utc": utc,
            "teams": int(teams),
            "first": int(p1),
            "top10": int(p10),
            "gold": int(g),
            "silver": int(s),
            "bronze": int(b),
            "me": float(me),
            "rank": int(rank),
        })
        if "floor" in out:
            out["gap_vs_floor"] = {
                "first": out["first"] - out["floor"],
                "gold": out["gold"] - out["floor"],
                "silver": out["silver"] - out["floor"],
                "bronze": out["bronze"] - out["floor"],
            }
    if proj_m:
        proj = {}
        for k, rate, slow, lin in proj_m[-4:]:
            proj[k] = {"rate_per_day": float(rate), "slow": int(slow), "linear": int(lin)}
        out["projections"] = proj
    return out


def compute_segments() -> dict:
    gap_path = ROOT / "outputs" / "gap.csv"
    pz_path = ROOT / "data" / "puzzles.csv"
    if not gap_path.exists():
        return {}
    gap_rows = list(csv.DictReader(gap_path.open()))
    high_ratio_ids = []
    if pz_path.exists():
        for r in csv.DictReader(pz_path.open()):
            lim = float(r["value_limit"])
            tgs = json.loads(r["targets"])
            if lim > 0 and tgs and max(tgs) / lim >= 0.85:
                high_ratio_ids.append(r["id"])
    high_ratio_set = set(high_ratio_ids)

    fresh = [r for r in gap_rows if int(r["fresh"]) == 1]
    regwall = [r for r in gap_rows if int(r["regpeak"]) >= 47]
    maze = [r for r in gap_rows if int(r["L"]) >= 94 and int(r["basins"]) == 1]
    div_lim = [r for r in gap_rows if r["id"] in high_ratio_set]

    def top_ids(rows, n=10):
        return [r["id"] for r in sorted(rows, key=lambda x: -float(x["prio"]))[:n]]

    return {
        "total_puzzles": len(gap_rows),
        "total_floor_len": sum(int(r["L"]) for r in gap_rows),
        "fresh": {"count": len(fresh), "sum_L": sum(int(r["L"]) for r in fresh), "top": top_ids(fresh)},
        "regwall_peak47": {"count": len(regwall), "sum_L": sum(int(r["L"]) for r in regwall), "top": top_ids(regwall)},
        "planted_maze_L94_b1": {"count": len(maze), "sum_L": sum(int(r["L"]) for r in maze), "top": top_ids(maze)},
        "high_target_limit_85pct": {"count": len(div_lim), "sum_L": sum(int(r["L"]) for r in div_lim), "top": top_ids(div_lim)},
        "top_prio_10": [
            {
                "id": r["id"],
                "L": int(r["L"]),
                "resid": float(r["resid"]),
                "regpeak": int(r["regpeak"]),
                "basins": int(r["basins"]),
                "prio": float(r["prio"]),
            }
            for r in gap_rows[:10]
        ],
    }


def farm_status() -> dict:
    try:
        proc = subprocess.run(
            ["uv", "run", "python", "src/santa/farm.py", "status", "--json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip())
    except Exception:
        pass
    return {"running": False}


def tail_experiments(n: int = 8) -> list[str]:
    ep = ROOT / "EXPERIMENTS.md"
    if not ep.exists():
        return []
    rows = [line for line in ep.read_text(errors="replace").splitlines() if line.startswith("| 2026")]
    return rows[-n:]


def main() -> int:
    run_gap_refresh()
    daily = parse_latest_daily()
    segs = compute_segments()
    farm = farm_status()
    ledger = json.loads((ROOT / "automation" / "track_ledger.json").read_text()) if (ROOT / "automation" / "track_ledger.json").exists() else {}
    exps = tail_experiments(8)
    locked = [k for k, v in ledger.get("families", {}).items() if isinstance(v, dict) and v.get("status") == "LOCKED"]

    snap = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "daily": daily,
        "segments": segs,
        "farm": farm,
        "locked_families": locked,
        "recent_experiments": exps,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "state_snapshot.json").write_text(json.dumps(snap, ensure_ascii=False, indent=2) + "\n")

    gaps = daily.get("gap_vs_floor", {})
    lines = [
        f"### Snapshot ({snap['generated_at']})",
        f"- Floor(Apache/CC0): `{daily.get('floor', '?')}` | Best: `{daily.get('best', '?')}` | Own gain: `{daily.get('own_gain', '?')}`",
        f"- LB ({daily.get('lb_utc', '?')}): me `{daily.get('me', '?')}` rank `{daily.get('rank', '?')}/{daily.get('teams', '?')}`",
        f"- Cuts: #1 `{daily.get('first', '?')}` ({gaps.get('first', '?')}) | gold `{daily.get('gold', '?')}` ({gaps.get('gold', '?')}) | silver `{daily.get('silver', '?')}` ({gaps.get('silver', '?')}) | bronze `{daily.get('bronze', '?')}` ({gaps.get('bronze', '?')})",
        f"- Track C Farm: running=`{farm.get('running')}` pid=`{farm.get('pid')}` wins=`{farm.get('farm_best_puzzles', 0)}` own_gain=`{farm.get('own_gain_vs_floor', 0)}`",
        "- Track C Solvers: " + (
            "; ".join(
                f"`{k}`(runs={v.get('runs',0)}, cpu_h={v.get('cpu_sec',0)/3600:.1f}h, gain={v.get('gain',0)})"
                for k, v in (farm.get("solvers") or {}).items()
            ) or "none"
        ),
        f"- Locked families ({len(locked)}): `{', '.join(locked)}`",
        "",
        "### Puzzle Segments (`outputs/gap.csv`)",
    ]
    if segs:
        lines += [
            f"- `fresh` (changed vs prev floor): **{segs['fresh']['count']}** puzzles, ΣL={segs['fresh']['sum_L']}, top={segs['fresh']['top'][:6]}",
            f"- `regwall_peak47` (regpeak>=47): **{segs['regwall_peak47']['count']}** puzzles, ΣL={segs['regwall_peak47']['sum_L']}, top={segs['regwall_peak47']['top'][:6]}",
            f"- `planted_maze_L94_b1` (L>=94 & single basin): **{segs['planted_maze_L94_b1']['count']}** puzzles, ΣL={segs['planted_maze_L94_b1']['sum_L']}, top={segs['planted_maze_L94_b1']['top'][:6]}",
            f"- `high_target_limit_85pct` (max(t)/limit>=0.85): **{segs['high_target_limit_85pct']['count']}** puzzles, ΣL={segs['high_target_limit_85pct']['sum_L']}, top={segs['high_target_limit_85pct']['top'][:6]}",
            "- Top prio puzzles: " + "; ".join(
                f"{r['id']}(L={r['L']},res={r['resid']},rp={r['regpeak']},b={r['basins']})"
                for r in segs["top_prio_10"][:8]
            ),
        ]
    lines += [
        "",
        "### Recent EXPERIMENTS.md (last 8)",
        *exps,
    ]
    (OUT_DIR / "state_brief.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT_DIR / 'state_brief.md'} (floor={daily.get('floor')}, locked={len(locked)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
