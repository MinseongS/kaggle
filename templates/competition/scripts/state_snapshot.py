#!/usr/bin/env python3
"""Minimal Stage 0 state snapshot generator for __SLUG__ (0 LLM tokens)."""
from __future__ import annotations

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "pipeline"


def tail_experiments(n: int = 8) -> list[str]:
    ep = ROOT / "EXPERIMENTS.md"
    if not ep.exists():
        return []
    return [line for line in ep.read_text(errors="replace").splitlines() if line.startswith("| 202")][-n:]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ledger_path = ROOT / "automation" / "track_ledger.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    locked = [k for k, v in ledger.get("families", {}).items() if isinstance(v, dict) and v.get("status") == "LOCKED"]
    exps = tail_experiments(8)
    lines = [
        f"### Snapshot ({time.strftime('%Y-%m-%d %H:%M:%S')}) — __SLUG__",
        f"- Locked families ({len(locked)}): `{', '.join(locked) or 'none'}`",
        "",
        "### Recent EXPERIMENTS.md (last 8)",
        *(exps or ["(none yet)"]),
    ]
    (OUT_DIR / "state_brief.md").write_text("\n".join(lines) + "\n")
    (OUT_DIR / "state_snapshot.json").write_text(json.dumps({"slug": "__SLUG__", "locked": locked, "recent_experiments": exps}, indent=2) + "\n")
    print(f"wrote {OUT_DIR / 'state_brief.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
