#!/usr/bin/env python3
"""Stage 0 state snapshot generator for novartis-breastcancer (0 LLM tokens)."""
from __future__ import annotations

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "pipeline"


def tail_experiments(n: int = 10) -> list[str]:
    ep = ROOT / "EXPERIMENTS.md"
    if not ep.exists():
        return []
    return [line for line in ep.read_text(errors="replace").splitlines() if line.startswith("| 202")][-n:]


def load_best_metrics() -> dict:
    for rel in ("outputs/champion/metrics.json", "outputs/baseline/baseline_metrics.json"):
        p = ROOT / rel
        if p.exists():
            try:
                data = json.loads(p.read_text())
                data["_source"] = rel
                return data
            except Exception:
                pass
    return {}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ledger_path = ROOT / "automation" / "track_ledger.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    fams = ledger.get("families", {})
    locked = sorted(k for k, v in fams.items() if isinstance(v, dict) and v.get("status") == "LOCKED")
    active = sorted(k for k, v in fams.items() if isinstance(v, dict) and v.get("status") != "LOCKED")
    exps = tail_experiments(10)
    best = load_best_metrics()
    blend = best.get("blend_eq") or best.get("champion") or {}

    lines = [
        f"### Snapshot ({time.strftime('%Y-%m-%d %H:%M:%S')}) — novartis-breastcancer",
        f"- Dataset: train n=1,146 (100% STUDYTYPE=2, 606 events / 540 censored, Day>=100), hidden test has STUDYTYPE=1 & 2",
        f"- Locked families ({len(locked)}): `{', '.join(locked) or 'none'}`",
        f"- Active tracked families ({len(active)}): `{', '.join(active) or 'none'}`",
    ]
    if blend:
        lines.append(
            f"- Current benchmark ({best.get('_source')}): "
            f"`CV_reg={blend.get('cv_reg_mean', 0):.5f}`, "
            f"`CV_day56={blend.get('cv_day56_mean', 0):.5f}`, "
            f"`CV_no_qsecg={blend.get('cv_no_qsecg_mean', 0):.5f}`, "
            f"`CV_composite={blend.get('cv_composite', 0):.5f}`, "
            f"`OOF={blend.get('oof_reg_cindex', 0):.5f}`"
        )
    lines += [
        "",
        "### Recent EXPERIMENTS.md (last 10)",
        *(exps or ["(none yet)"]),
    ]
    (OUT_DIR / "state_brief.md").write_text("\n".join(lines) + "\n")
    (OUT_DIR / "state_snapshot.json").write_text(
        json.dumps(
            {
                "slug": "novartis-breastcancer",
                "locked": locked,
                "active": active,
                "benchmark": blend,
                "recent_experiments": exps,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {OUT_DIR / 'state_brief.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
