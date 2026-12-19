"""Verify candidate programs and harvest any per-puzzle improvements over the floor into outputs/own/.

Usage:
  uv run python src/santa/harvest_own.py <candidate_csv> [--tag exp] [--puzzles data/puzzles.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from santa.verify import check, load_puzzles

csv.field_size_limit(1 << 30)


def load_progs(path: str | Path) -> dict[str, list]:
    p = Path(path)
    if not p.exists():
        return {}
    return {r["id"]: json.loads(r["program"]) for r in csv.DictReader(p.open())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate_csv", help="CSV with id,program columns")
    ap.add_argument("--tag", default="exp", help="Tag for outputs/own/harvest-<tag>.csv")
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--floor", default="outputs/floor_apache.csv")
    ap.add_argument("--best", default="outputs/best.csv")
    args = ap.parse_args()

    P = load_puzzles(args.puzzles)
    floor = load_progs(args.floor)
    best = load_progs(args.best) or dict(floor)
    cand = load_progs(args.candidate_csv)

    out_path = Path("outputs/own") / f"harvest-{args.tag}.csv"
    existing = load_progs(out_path)

    invalid = 0
    beat_floor = 0
    beat_best = 0
    gain_vs_floor = 0
    gain_vs_best = 0
    updated = dict(existing)

    for pid, prog in cand.items():
        if pid not in P:
            continue
        ok, msg = check(P[pid], prog)
        if not ok:
            invalid += 1
            print(f"INVALID {pid}: {msg}", file=sys.stderr)
            continue
        L = len(prog)
        fL = len(floor[pid]) if pid in floor else 10**9
        bL = len(best[pid]) if pid in best else fL
        if L < fL:
            beat_floor += 1
            gain_vs_floor += fL - L
            if pid not in updated or L < len(updated[pid]):
                updated[pid] = prog
        if L < bL:
            beat_best += 1
            gain_vs_best += bL - L

    if updated:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            for pid in sorted(updated):
                w.writerow([pid, json.dumps(updated[pid], separators=(",", ":"))])
        tmp.replace(out_path)

    print(
        f"checked={len(cand)} invalid={invalid} beat_floor={beat_floor} "
        f"gain_vs_floor={gain_vs_floor} beat_best={beat_best} gain_vs_best={gain_vs_best} "
        f"out={out_path if updated else 'none'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
