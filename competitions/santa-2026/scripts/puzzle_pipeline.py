#!/usr/bin/env python3
"""santa-2026 3-Layer Per-Puzzle + Shared-Knowledge Pipeline Orchestrator.

10-day 1,000-puzzle rotation (50 puzzles x 2 runs/day = 100/day; Round 2+ focuses top 200 highest-waste puzzles):
  Layer 0 (0 tokens)           : daily.sh + santa_state.py + farm ensure-running
  Layer 1 (0 tokens)           : puzzle_microscope.py (50 puzzles math/waste profile + Shared Toolbox sweep)
  Layer 2 (Helium/Neon, 2x5)   : batch triage & tailored per-puzzle attacks on top 10 puzzles (2 calls x 5 puzzles)
  Layer 3A (Carbon High)       : deep mathematical dissection of top 1-2 big-fish puzzles (read-only, <=6 calls)
  Layer 3B (Neon High)         : specialist implementation & validation on big-fish (+ matching puzzles if generalizable)
  Layer 3C (Carbon High)       : knowledge gate (PUZZLE_ONLY_WIN vs PROMOTE_SHARED -> SHARED_KNOWLEDGE.md + toolbox.json vs KILL -> track_ledger.json)

Subcommands:
  run [--batch-size 50] [--triage-k 10] [--deep-k 2] [--skip-ops] [--skip-layer2] [--commit]
  dry-run [--batch-size 50]
  status
  smoke-schemas
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

COMP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = COMP_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import agy_pipeline as core  # reuse clean_env, run_agy_headless, ledger helpers, selective git commit

SCHEMA_DIR = REPO_ROOT / "scripts" / "schemas"
BENCH_LOCK = REPO_ROOT / "scripts" / "bench_lock.py"
SHARED_KNOWLEDGE = COMP_DIR / "research" / "SHARED_KNOWLEDGE.md"
TOOLBOX_PATH = COMP_DIR / "automation" / "toolbox.json"
ROTATION_PATH = COMP_DIR / "automation" / "rotation_state.json"

csv.field_size_limit(1 << 30)


def load_puzzle_snippet(pid: str) -> str:
    pdir = COMP_DIR / "outputs" / "puzzles" / pid
    prof_path = pdir / "profile.json"
    prof = core.load_json(prof_path, {}) or {}
    p_row = None
    for r in csv.DictReader((COMP_DIR / "data" / "puzzles.csv").open()):
        if r["id"] == pid:
            p_row = r
            break
    prog = []
    best_path = COMP_DIR / "outputs" / "best.csv"
    if best_path.exists():
        for r in csv.DictReader(best_path.open()):
            if r["id"] == pid:
                prog = json.loads(r["program"])
                break
    note_path = pdir / "note.md"
    prior_note = core.read_text_safe(note_path, 1500)
    in_files = sorted(str(p.relative_to(COMP_DIR)) for p in pdir.glob("*.in")) if pdir.exists() else []
    regime = prof.get("regime", "unknown")
    linked = prof.get("linked_target_cnt", 0)
    return (
        f"#### Puzzle `{pid}` [REGIME: `{regime}`, linked_targets=`{linked}/{prof.get('nt', 0)}`]\n"
        f"- Pre-exported solver inputs (`best.in` + independent `alt*.in` lineages): `{in_files}`\n"
        f"- Profile: `{json.dumps(prof, ensure_ascii=False)}`\n"
        f"- Targets ({len(json.loads(p_row['targets'])) if p_row else 0}): `{p_row['targets'] if p_row else '[]'}`\n"
        f"- Current best length: `{len(prog)}` (program file: `outputs/best.csv`, id `{pid}`)\n"
        + (f"- Prior note:\n{prior_note}\n" if prior_note else "")
    )


def build_layer2_prompt(
    batch_id: str,
    puzzle_ids: list[str],
    shared_knowledge: str,
    toolbox_json: str,
    run_ts: str,
    timeout_sec: int,
) -> str:
    snippets = "\n".join(load_puzzle_snippet(pid) for pid in puzzle_ids)
    return f"""You are **Layer 2: Per-Puzzle Multi-Target Triage & Tailored Executor** for `santa-2026`.
Working directory: `{COMP_DIR}`. Mini-batch `{batch_id}` ({len(puzzle_ids)} puzzles): `{puzzle_ids}`.

## CORE MISSION — CLEAN-SLATE GENESIS & DEEP TEAR-DOWN ONLY (NO SHALLOW POLISHING!)
All shallow `Delta <= 0` local polishers on frozen public backbones are RETIRED & LOCKED (120+ CPU-h, 0 wins).
For each puzzle, NEVER leave 90% of the public `(*,/)` backbone frozen! Instead, attack via **Clean-Slate Multi-Target Genesis** or **Deep 35-50% Multiplicative-Hub Ruin + Slack Annealing**:

1. **If `REGIME == "correlated_targets"`** (`linked_targets >= 3`, `shared_cluster`, `lll_hit`, `target_chain`, `horner_prefix`, `smooth`):
   - Build a **From-Scratch Relation-First Constructor** or **Deep `(*,/)` + `(+,-)` Joint Ruin** for this puzzle inside `outputs/puzzles/<id>/`: synthesize ONLY the root/base targets (`diff_gcd_bases`, `horner_prefix`, or minimal root subset of `near_ratios_sample` / `lll_sample`) via a compact multiplicative ladder, chain dependent targets directly (`T_j = q*T_i +- r`, LLL identities), and compress/anneal through `scripts/genesis_cascade.py` or `bin/genesis_ruin`!
2. **If `REGIME == "independent_hubs"`** (`linked_targets == 0`, `smooth == 0%` pure random 50-60b targets):
   - Tear down the trapped single-basin multiplicative backbone! Generate diverse blank-slate multi-target seeds (`bin/hcub_construct --multi-out 4`, or custom backward power/product anchor ladders in `outputs/puzzles/<id>/`), cross them with `best.in` + `alt*.in`, and run deep 40-55% hub ruin + `+4..+7` uphill slack annealing (`uv run python scripts/genesis_cascade.py --secs 25 --seed <sd> --mode tear` or `bin/genesis_ruin`).

## EXECUTION RULES
- Keep **puzzle-specific scripts/scratch files** strictly inside `outputs/puzzles/<id>/` (DO NOT pollute `src/`, `cpp/`, `HYPOTHESES.md`, `EXPERIMENTS.md`, or `research/SHARED_KNOWLEDGE.md`).
- Wrap CPU-heavy runs with `python3 {BENCH_LOCK} <cmd>`.
- Verify EVERY candidate with `src/santa/verify.py` (`check()`). Whenever ANY puzzle achieves `len(cand) < len(floor)` or `< len(best)`, immediately harvest it via:
  `uv run python src/santa/harvest_own.py <cand_csv> --tag l2-{batch_id}`
  and record a 2-line note in `outputs/puzzles/<id>/note.md`.
- **TIME BUDGET (CRITICAL — NO BACKGROUND TASKS):** Hard `{timeout_sec}s` timeout. **NEVER launch async/background tasks** (`WaitMsBeforeAsync` must wait synchronously or run a single Python driver script with `timeout=240` wall-seconds total across all {len(puzzle_ids)} puzzles). Finish all solver runs within **<= 4 minutes wall time total** so you ALWAYS have plenty of time to harvest wins and return strict JSON!

## SHARED KNOWLEDGE (`research/SHARED_KNOWLEDGE.md`)
{shared_knowledge}

## AVAILABLE TOOLBOX (`automation/toolbox.json`)
```json
{toolbox_json}
```

## ASSIGNED PUZZLES ({len(puzzle_ids)})
{snippets}
"""


def build_layer3a_prompt(
    deep_ids: list[str],
    state_brief: str,
    batch_brief: str,
    shared_knowledge: str,
    ledger: dict[str, Any],
    layer2_results: list[dict[str, Any]],
    cfg: dict[str, Any],
    extra_err: str = "",
) -> str:
    locked = {
        k: v for k, v in ledger.get("families", {}).items()
        if isinstance(v, dict) and v.get("status") == "LOCKED"
    }
    snippets = "\n".join(load_puzzle_snippet(pid) for pid in deep_ids)
    l2_obs = [
        obs
        for r in layer2_results
        for obs in r.get("cross_puzzle_observations", [])
    ]
    err_block = f"\n## PREVIOUS VALIDATION ERROR\n{extra_err}\n" if extra_err else ""
    return f"""You are **Layer 3A: Deep Multi-Target Mathematical Architect** (Gemini Carbon High) for `santa-2026`.
Working directory: `{COMP_DIR}`. Target big-fish puzzle(s): `{deep_ids}`.

## STRICT ROLE RULES
1. **DO NOT edit, create, or delete any file under `src/`, `cpp/`, `bin/`, or `data/`.**
2. **TOOL/TIME BUDGET (CRITICAL):** Hard `{cfg['timeouts_sec']['architect']}s` timeout. Do **AT MOST 6 fast read-only inspections** (<= 3 minutes total) to examine the exact numbers, `outputs/puzzles/<id>/best.in` + `alt*.in` traces, and multi-target structure of `{deep_ids}`, then **IMMEDIATELY output the final JSON**. NEVER debug solver code in `python3 -c`.
3. **NORTH STAR — CLEAN-SLATE MULTI-TARGET GENESIS & DEEP TEAR-DOWN (ALL SHALLOW `Delta <= 0` POLISHERS ARE RETIRED!):**
   - 120+ CPU-h proved that keeping 90% of the public `(*,/)` multiplicative backbone frozen and doing `Delta <= 0` local cone or `(+,-)`-only LNS (`e041`, `e042`, `e043`) yields **ZERO** wins. NEVER propose another monotone `Delta <= 0` polisher on a frozen public backbone!
   - Our Clean-Slate baseline (`scripts/genesis_cascade.py --mode scratch`: `bin/hcub_construct` -> `bin/linear_arborescence_lns` -> `bin/quotient_cluster_lns` -> `bin/genesis_ruin`) ALREADY reaches **`1.11x` floor (`107` vs `96`) in 18s from 100% pure blank slate** (zero public program used!).
   - **Mandatory Clean-Slate Design Choices (pick 1 or 2):**
     - **Option A — Blank-Slate Multi-Target Constructor Breakthrough (`genesis-from-scratch`)**: Design a structurally superior from-scratch constructor (taking ONLY `(starts, targets, limit)`!) that closes the remaining `1.11x -> <1.00x` gap before cascading into `linear_arborescence_lns` + `genesis_ruin`!
       - For `CORR` (`correlated_targets`): build a **Relation-First Arborescence Constructor** that selects an optimal directed spanning forest of `T_j = q*T_i +- r` / LLL linear identities / shared affine base `D` FIRST, uses multiplicative beam/anchor synthesis ONLY for the small subset of root targets + shared remainders (`live <= 48`), and emits all dependent targets in 1–2 ops each!
       - For `HUBS` (`independent_hubs`): build a **Backward Multiplicative-Anchor / Joint Multi-Target Lookahead Constructor** (e.g. compact power/squaring grid `A*B +- r` or 2-step Hcub lookahead) that builds denser shared `(*,/)` hubs than 1-step greedy `hcub_construct`.
     - **Option B — Deep `(*,/)` Multiplicative-Hub Tear-Down & Slack-Annealed Collapse (`deep-mult-ruin-anneal`)**: Tear down 25%–55% of the program INCLUDING shared `(*,/)` multiplicative anchors AND their attached `(+,-)` layers simultaneously (with Tabu on evicted hubs + `+2..+7` uphill slack + multi-basin crossover + Thm5 Horn knockout + 320-try/DFS `live <= 48` rescue scheduling).
   - Set `scope: "puzzle_only"` if tailored to these exact puzzle(s); set `scope: "generalizable"` (and supply 6–10 matching `validation_puzzle_ids` from `outputs/gap.csv` matching the SAME regime, INCLUDING >=3 non-wall high-residual puzzles with `regpeak <= 40` to separate algorithmic leverage from `sched_fail` noise) if it should be promoted into `automation/toolbox.json` & `automation/farm_portfolio.json`.
   - **Mandatory Engineering Guardrails:**
     - Estimate candidate dictionary entropy vs target bits in 1 line first (never repeat `|W|^2 ≈ 2^31.2 ≪ 2^60` under-covering).
     - **Coupled `live <= 48` Scheduling:** Every modified DAG or constructive beam MUST preserve `live <= 48` via either in-state live-register tracking or a **`guide_prog` order-preserving ALAP/ASAP scheduler** (`nfree + freed == 0` guard, no greedy early pull of old `grow<0` nodes, and **`>=192` rescue tries / local backtracking whenever a strict DAG reduction `new_cost < old_cost` is found**). Never lose a strict DAG win to a naive 32-try list scheduler!
   - NEVER use any `family_id` already `LOCKED` below!
{err_block}
## LOCKED FAMILIES (FORBIDDEN)
```json
{json.dumps(locked, ensure_ascii=False, indent=2)}
```

## SHARED KNOWLEDGE (`research/SHARED_KNOWLEDGE.md`)
{shared_knowledge}

## STAGE 0 STATE BRIEF
{state_brief}

## LAYER 1 MICROSCOPE BATCH BRIEF
{batch_brief}

## LAYER 2 CROSS-PUZZLE OBSERVATIONS
{json.dumps(l2_obs, ensure_ascii=False, indent=2)}

## TARGET BIG-FISH PUZZLES
{snippets}
"""


def build_layer3b_prompt(plan: dict[str, Any], cfg: dict[str, Any], run_ts: str) -> str:
    return f"""You are **Layer 3B: Neon Specialist Builder** (Gemini Neon High) for `santa-2026`.
Working directory: `{COMP_DIR}`. Run timestamp: `{run_ts}`.

## STRICT ROLE RULES
1. Implement ONLY the assigned per-puzzle / specialist plan faithfully.
   - If `scope == "puzzle_only"`, place scratch/one-off scripts under `outputs/puzzles/<first_pid>/` (do not clutter `src/`/`cpp/` with throwaway files).
   - If `scope == "generalizable"`, place clean reusable code in `cpp/` (compile `-O3 -std=c++20 -march=native` into `bin/`) or `research/<spec_id>/`.
2. Verify EVERY generated program with `src/santa/verify.py` (`check()`). Zero invalid programs allowed.
   - If scheduling a modified DAG under `live <= 48`, ALWAYS include a `guide_prog` order-preserving pass (no forced early reordering of old `grow<0` nodes; skip `nfree + freed == 0` candidates; `>=96` tries for strict DAG reductions) and report `sched_fail` + `strict_sched_fail` separately in `diagnostics`.
3. Wrap CPU-heavy runs with `python3 {BENCH_LOCK} <cmd>`.
4. Whenever ANY puzzle beats `outputs/floor_apache.csv` or `outputs/best.csv`, immediately harvest it via:
   `uv run python src/santa/harvest_own.py <cand_csv> --tag {plan['spec_id']}`
5. Do NOT edit `HYPOTHESES.md`, `EXPERIMENTS.md`, `research/SHARED_KNOWLEDGE.md`, or `automation/track_ledger.json`.
6. **TIME BUDGET:** Hard `{cfg['timeouts_sec']['builder']}s` limit (target <= 15 min total; always leave >= 2 min to return JSON).
7. Return output strictly matching `builder_output.schema.json`.

## ASSIGNED PLAN
```json
{json.dumps(plan, ensure_ascii=False, indent=2)}
```
"""


def build_layer3c_prompt(
    state_brief: str,
    batch_payload: dict[str, Any],
    layer2_results: list[dict[str, Any]],
    deep_plans: list[dict[str, Any]],
    deep_results: list[dict[str, Any]],
    shared_knowledge: str,
    ledger: dict[str, Any],
    run_ts: str,
    timeout_sec: int,
) -> str:
    now = core.now_kst()
    is_evening = now.hour >= 18
    retro_rule = (
        f"- **EVENING RETRO**: Append 5 lines (`## {now.strftime('%Y-%m-%d')}`) to `research/RETRO.md`."
        if is_evening
        else "- Evening RETRO not required for morning run."
    )
    return f"""You are **Layer 3C: Knowledge Gatekeeper & Judge** (Gemini Carbon High) for `santa-2026`.
Working directory: `{COMP_DIR}`. Run timestamp: `{run_ts}` (KST {now.strftime('%Y-%m-%d %H:%M')}).

## CORE RULE: SEPARATE PUZZLE-SPECIFIC WINS FROM SHARED KNOWLEDGE
1. Evaluate every Layer 3 plan against measured Layer 3B outputs:
   - `KILL`: 0 verified gain and missed success criterion (orchestrator increments `track_ledger.json`, auto-LOCKED at 2 consecutive failures).
   - `PUZZLE_ONLY_WIN`: Verified `own_gain_delta > 0` on target puzzle(s), but NOT proven reusable across >=2 general puzzles. Keep `research/SHARED_KNOWLEDGE.md` CLEAN!
   - `PROMOTE_SHARED`: Verified reusable win across >=2 puzzles (or clear segment win). Provide `shared_knowledge_entry` (1 concise Korean line) and set `toolbox_enabled: true` with `toolbox_name`, `toolbox_cmd_template`, `toolbox_applies_tag`, `toolbox_secs` so ALL future 100-puzzle batches automatically run this weapon at 0 tokens!
2. **Update Documentation** (Korean, concise, <= 4 tool calls):
   - Append concise experiment row(s) to `EXPERIMENTS.md`.
   - Update `HYPOTHESES.md` if a hypothesis progressed or was falsified.
   - If any verdict is `PROMOTE_SHARED`, add the 1-line verified entry to `research/SHARED_KNOWLEDGE.md` (keep file <= 80 lines).
   - Do NOT edit `automation/track_ledger.json`, `automation/toolbox.json`, or `automation/farm_portfolio.json` directly (orchestrator updates them deterministically from your JSON).
   - Do NOT edit `src/`, `cpp/`, `bin/`, or `dashboard/`.
   {retro_rule}
3. **TIME BUDGET:** Hard `{timeout_sec}s` limit. Return strict JSON promptly.

## STATE BRIEF
{state_brief}

## ROTATION BATCH SUMMARY
```json
{json.dumps({k: batch_payload.get(k) for k in ('round','cursor','total_in_round','batch_size','deep_ids','triage_ids','toolbox_sweep')}, ensure_ascii=False, indent=2)}
```

## LAYER 2 MINI-BATCH RESULTS
```json
{json.dumps(layer2_results, ensure_ascii=False, indent=2)}
```

## LAYER 3A PLANS
```json
{json.dumps(deep_plans, ensure_ascii=False, indent=2)}
```

## LAYER 3B RESULTS
```json
{json.dumps(deep_results, ensure_ascii=False, indent=2)}
```

## CURRENT SHARED KNOWLEDGE
{shared_knowledge}

## CURRENT TRACK LEDGER
```json
{json.dumps(ledger, ensure_ascii=False, indent=2)}
```
"""


def apply_knowledge_gate(
    cfg: dict[str, Any],
    ledger: dict[str, Any],
    verdicts: list[dict[str, Any]],
    deep_by_id: dict[str, dict[str, Any]],
    run_ts: str,
) -> tuple[list[dict[str, Any]], bool]:
    max_fail = int(cfg["max_consecutive_failures_per_family"])
    any_gain_or_promote = False
    families = ledger.setdefault("families", {})
    history = ledger.setdefault("history", [])
    portfolio_path = COMP_DIR / "automation" / "farm_portfolio.json"

    for v in verdicts:
        sid = v["spec_id"]
        fid = v["family_id"]
        verdict = v["verdict"]
        b_res = deep_by_id.get(sid, {})
        gain = float(b_res.get("own_gain_delta") or 0.0)

        fam = families.setdefault(fid, {
            "status": "ACTIVE",
            "consecutive_failures": 0,
            "wins": 0,
            "reason": "",
            "updated_at": run_ts,
        })
        if verdict in ("PROMOTE_SHARED", "PUZZLE_ONLY_WIN") or gain > 0:
            any_gain_or_promote = True
            fam["consecutive_failures"] = 0
            fam["wins"] = int(fam.get("wins", 0)) + 1
            fam["status"] = "ACTIVE"
            fam["updated_at"] = run_ts
            if verdict == "PROMOTE_SHARED" and v.get("toolbox_enabled") and v.get("toolbox_name") and v.get("toolbox_cmd_template"):
                tb = core.load_json(TOOLBOX_PATH, {"tools": []}) or {"tools": []}
                tools = tb.setdefault("tools", [])
                entry = {
                    "name": v["toolbox_name"],
                    "enabled": True,
                    "cmd_template": v["toolbox_cmd_template"],
                    "applies_tag": v.get("toolbox_applies_tag") or "all",
                    "secs": float(v.get("toolbox_secs") or 10),
                    "runs": 0,
                    "wins": 0,
                    "added_at": run_ts,
                    "note": v.get("shared_knowledge_entry", ""),
                }
                tools = [t for t in tools if t.get("name") != entry["name"]] + [entry]
                tb["tools"] = tools
                core.save_json(TOOLBOX_PATH, tb)

                # Also promote to background farm_portfolio.json
                if portfolio_path.exists():
                    pf = core.load_json(portfolio_path, {"solvers": []}) or {"solvers": []}
                    solvers = [s for s in pf.get("solvers", []) if s.get("name") != entry["name"]]
                    solvers.append({
                        "name": entry["name"],
                        "enabled": True,
                        "cmd_template": entry["cmd_template"],
                        "segment": entry["applies_tag"],
                        "secs_per_puzzle": max(60.0, entry["secs"] * 4.0),
                        "weight": 1.2,
                        "added_at": run_ts,
                        "spec_id": sid,
                    })
                    pf["solvers"] = solvers
                    core.save_json(portfolio_path, pf)
        else:
            fam["consecutive_failures"] = int(fam.get("consecutive_failures", 0)) + 1
            fam["reason"] = v.get("reason", "")
            fam["updated_at"] = run_ts
            if fam["consecutive_failures"] >= max_fail:
                fam["status"] = "LOCKED"
                fam["locked_at"] = run_ts

        history.append({
            "at": run_ts,
            "spec_id": sid,
            "family_id": fid,
            "verdict": verdict,
            "own_gain_delta": gain,
        })

    ledger["history"] = history[-100:]
    core.save_ledger(COMP_DIR, ledger)
    return verdicts, any_gain_or_promote


def cmd_status(_: argparse.Namespace) -> int:
    rot = core.load_json(ROTATION_PATH, {}) or {}
    tb = core.load_json(TOOLBOX_PATH, {"tools": []}) or {"tools": []}
    ledger = core.load_ledger(COMP_DIR)
    print(f"Rotation: round={rot.get('round', 1)} progress={rot.get('cursor', 0)}/{rot.get('total_puzzles_in_round', 1000)} batches={rot.get('batches_completed', 0)}")
    print(f"Toolbox ({len(tb.get('tools', []))}): " + ", ".join(f"{t['name']}[{t.get('applies_tag')}] wins={t.get('wins',0)}" for t in tb.get("tools", [])))
    print(f"Locked families ({len(core.locked_family_ids(ledger))}): {', '.join(core.locked_family_ids(ledger))}")
    brief = COMP_DIR / "outputs" / "pipeline" / "batch_brief.md"
    if brief.exists():
        print("\n" + brief.read_text())
    return 0


def cmd_dry_run(args: argparse.Namespace) -> int:
    core.run_shell_hook(
        f"uv run python scripts/puzzle_microscope.py --batch-size {args.batch_size} --triage-k {args.triage_k} --deep-k {args.deep_k} --no-advance",
        COMP_DIR,
        "layer1-microscope-dry",
        timeout=300,
    )
    batch = core.load_json(COMP_DIR / "outputs" / "pipeline" / "batch_latest.json", {})
    cfg = core.load_config(COMP_DIR)
    ledger = core.load_ledger(COMP_DIR)
    sk = core.read_text_safe(SHARED_KNOWLEDGE, 8000)
    sb = core.read_text_safe(COMP_DIR / "outputs" / "pipeline" / "state_brief.md", 8000)
    bb = core.read_text_safe(COMP_DIR / "outputs" / "pipeline" / "batch_brief.md", 8000)
    l2p = build_layer2_prompt("mb1", batch.get("triage_ids", [])[:5], sk, TOOLBOX_PATH.read_text(), "DRY", 600)
    l3p = build_layer3a_prompt(batch.get("deep_ids", []), sb, bb, sk, ledger, [], cfg)
    print(f"\n=== DRY RUN OK ===\nLayer 2 prompt chars: {len(l2p)} (5 puzzles)\nLayer 3A prompt chars: {len(l3p)} ({batch.get('deep_ids')})")
    print(bb)
    return 0


def cmd_smoke_schemas(_: argparse.Namespace) -> int:
    model = "gemini-helium-low"
    tests = [
        ("puzzle_triage_output.schema.json", "Return a minimal valid dummy triage response (1 puzzle, gain=0). Do not run tools."),
        ("puzzle_deep_dissect.schema.json", "Return a minimal valid dummy deep dissection response (1 puzzle_only plan). Do not run tools."),
        ("puzzle_knowledge_gate.schema.json", "Return a minimal valid dummy knowledge gate response (1 KILL verdict, toolbox_enabled=false). Do not run tools."),
    ]
    with tempfile.TemporaryDirectory() as td:
        for fname, prompt in tests:
            res = core.run_agy_headless(
                prompt=prompt,
                model=model,
                schema_path=SCHEMA_DIR / fname,
                cwd=Path(td),
                timeout_sec=60,
                stage_name=f"smoke:{fname}",
            )
            print(f"  OK {fname}: keys={sorted(res['structured'].keys())}", flush=True)
    print("All per-puzzle schemas passed headless agy validation.")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = core.load_config(COMP_DIR)
    lock_file = Path("/tmp/agy-pipeline-santa-2026.lock")
    with lock_file.open("a+") as lf:
        try:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("santa-2026 pipeline already running; skipping.")
            return 0

        run_ts = core.ts_kst()
        run_dir = COMP_DIR / "outputs" / "pipeline" / "runs" / f"puz-{run_ts}"
        run_dir.mkdir(parents=True, exist_ok=True)
        stage_stats: list[dict[str, Any]] = []
        total_own_gain = 0

        # Layer 0: Ops (0 tokens)
        if not args.skip_ops and cfg["hooks"].get("pre_ops_cmd"):
            core.run_shell_hook(cfg["hooks"]["pre_ops_cmd"], COMP_DIR, "layer0-ops", timeout=900)

        # Layer 1: 0-token Microscope + Shared Toolbox sweep
        tb_flag = "--run-toolbox" if not args.no_toolbox else ""
        micro_cmd = (
            f"python3 {BENCH_LOCK} uv run python scripts/puzzle_microscope.py "
            f"--batch-size {args.batch_size} --triage-k {args.triage_k} --deep-k {args.deep_k} {tb_flag}"
        )
        core.run_shell_hook(micro_cmd, COMP_DIR, "layer1-microscope", timeout=900)

        batch = core.load_json(COMP_DIR / "outputs" / "pipeline" / "batch_latest.json", {}) or {}
        total_own_gain += int(batch.get("toolbox_sweep", {}).get("gain", 0))
        state_brief = core.read_text_safe(COMP_DIR / "outputs" / "pipeline" / "state_brief.md", 12000)
        batch_brief = core.read_text_safe(COMP_DIR / "outputs" / "pipeline" / "batch_brief.md", 12000)
        shared_knowledge = core.read_text_safe(SHARED_KNOWLEDGE, 8000)
        toolbox_txt = core.read_text_safe(TOOLBOX_PATH, 4000)

        # Layer 2: Mini-batch Triage & Tailored Execution (2 calls x 5 puzzles)
        layer2_results: list[dict[str, Any]] = []
        if not args.skip_layer2:
            triage_ids = batch.get("triage_ids", [])
            l2_model = cfg.get("per_puzzle", {}).get("layer2_model", "gemini-4-neon-high")
            l2_timeout = int(cfg.get("per_puzzle", {}).get("layer2_timeout_sec", 900))
            chunk_sz = 5
            for idx in range(0, len(triage_ids), chunk_sz):
                chunk = triage_ids[idx : idx + chunk_sz]
                if not chunk:
                    continue
                mb_id = f"mb{idx // chunk_sz + 1}"
                p_l2 = build_layer2_prompt(mb_id, chunk, shared_knowledge, toolbox_txt, run_ts, l2_timeout)
                try:
                    res_l2 = core.run_agy_headless(
                        prompt=p_l2,
                        model=l2_model,
                        schema_path=SCHEMA_DIR / "puzzle_triage_output.schema.json",
                        cwd=COMP_DIR,
                        timeout_sec=l2_timeout,
                        stage_name=f"layer2-{mb_id}",
                        save_path=run_dir / f"layer2_{mb_id}.json",
                    )
                    stage_stats.append({"stage": f"layer2-{mb_id}", "model": l2_model, **res_l2})
                    st = res_l2["structured"]
                    layer2_results.append(st)
                    for pr in st.get("puzzle_results", []):
                        total_own_gain += max(0, int(pr.get("gain", 0)))
                except Exception as exc:
                    print(f"[layer2-{mb_id}] WARN failed/timeout: {exc}", file=sys.stderr, flush=True)
                    layer2_results.append({
                        "batch_id": mb_id,
                        "puzzle_results": [],
                        "cross_puzzle_observations": [f"layer2-{mb_id} failed/timeout: {str(exc)[:300]}"],
                    })

        # Layer 3A: Carbon Deep Dissector on top 1-2 big-fish puzzles
        ledger = core.load_ledger(COMP_DIR)
        deep_ids = batch.get("deep_ids", [])
        arch_model = cfg["models"]["architect"]
        arch_timeout = int(cfg["timeouts_sec"]["architect"])
        valid_plans: list[dict[str, Any]] = []
        dissect_out: dict[str, Any] = {}
        extra_err = ""

        for attempt in range(2):
            before_git = core.git_status_snapshot(COMP_DIR)
            p_3a = build_layer3a_prompt(deep_ids, state_brief, batch_brief, shared_knowledge, ledger, layer2_results, cfg, extra_err)
            res_3a = core.run_agy_headless(
                prompt=p_3a,
                model=arch_model,
                schema_path=SCHEMA_DIR / "puzzle_deep_dissect.schema.json",
                cwd=COMP_DIR,
                timeout_sec=arch_timeout,
                stage_name=f"layer3a-dissect#{attempt + 1}",
                save_path=run_dir / f"layer3a_dissect_{attempt + 1}.json",
            )
            stage_stats.append({"stage": f"layer3a-dissect#{attempt + 1}", "model": arch_model, **res_3a})
            reverted = core.revert_unauthorized_changes(before_git, core.git_status_snapshot(COMP_DIR))
            if reverted:
                print(f"[layer3a] WARN reverted unauthorized edits: {reverted}", file=sys.stderr, flush=True)
            dissect_out = res_3a["structured"]
            locked_set = set(core.locked_family_ids(ledger))
            valid_plans = [p for p in dissect_out.get("puzzle_plans", [])[:2] if p["family_id"] not in locked_set]
            if valid_plans:
                break
            extra_err = f"Proposed plans targeted LOCKED families: {sorted(locked_set)}. Choose a new family_id."

        # Layer 3B: Neon Specialist Builder
        builder_model = cfg["models"]["builder"]
        builder_timeout = int(cfg["timeouts_sec"]["builder"])
        deep_results: list[dict[str, Any]] = []
        for idx, plan in enumerate(valid_plans, start=1):
            p_3b = build_layer3b_prompt(plan, cfg, run_ts)
            try:
                res_3b = core.run_agy_headless(
                    prompt=p_3b,
                    model=builder_model,
                    schema_path=SCHEMA_DIR / "builder_output.schema.json",
                    cwd=COMP_DIR,
                    timeout_sec=builder_timeout,
                    stage_name=f"layer3b-builder-{idx}:{plan['spec_id']}",
                    save_path=run_dir / f"layer3b_builder_{idx}_{plan['spec_id']}.json",
                )
                stage_stats.append({"stage": f"layer3b-builder-{idx}", "model": builder_model, **res_3b})
                st = res_3b["structured"]
                deep_results.append(st)
                total_own_gain += max(0, int(st.get("own_gain_delta") or 0))
            except Exception as exc:
                print(f"[layer3b-builder-{idx}] WARN failed/timeout: {exc}", file=sys.stderr, flush=True)
                deep_results.append({
                    "spec_id": plan["spec_id"],
                    "implemented_files": [],
                    "build_ok": False,
                    "verify_ok": False,
                    "smoke_passed": False,
                    "ab_ran": False,
                    "control_value": "",
                    "candidate_value": "",
                    "own_gain_delta": 0,
                    "own_artifact_path": "",
                    "diagnostics": f"builder timeout/error: {str(exc)[:400]}",
                    "promote_command_hint": "",
                })

        # Layer 3C: Carbon Knowledge Gatekeeper
        judge_model = cfg["models"]["judge"]
        judge_timeout = int(cfg["timeouts_sec"]["judge"])
        p_3c = build_layer3c_prompt(
            state_brief, batch, layer2_results, valid_plans, deep_results,
            shared_knowledge, ledger, run_ts, judge_timeout,
        )
        res_3c = core.run_agy_headless(
            prompt=p_3c,
            model=judge_model,
            schema_path=SCHEMA_DIR / "puzzle_knowledge_gate.schema.json",
            cwd=COMP_DIR,
            timeout_sec=judge_timeout,
            stage_name="layer3c-gate",
            save_path=run_dir / "layer3c_gate.json",
        )
        stage_stats.append({"stage": "layer3c-gate", "model": judge_model, **res_3c})
        gate_out = res_3c["structured"]

        deep_by_id = {r["spec_id"]: r for r in deep_results}
        verdicts, promoted = apply_knowledge_gate(cfg, ledger, gate_out.get("verdicts", []), deep_by_id, run_ts)

        # Immediate merge & Kaggle submit if ANY layer gained instructions!
        if (total_own_gain > 0 or promoted) and cfg["hooks"].get("post_promote_cmd"):
            core.run_shell_hook(cfg["hooks"]["post_promote_cmd"], COMP_DIR, "post-promote-submit", timeout=900)
        if cfg["hooks"].get("post_run_cmd"):
            core.run_shell_hook(cfg["hooks"]["post_run_cmd"], COMP_DIR, "post-run", timeout=600)
        if (COMP_DIR / "dashboard" / "build.py").exists():
            core.run_shell_hook("uv run python dashboard/build.py", COMP_DIR, "dashboard-refresh", timeout=120)

        # Write report
        summary_ko = gate_out.get("summary_ko_5lines", "").strip()
        report_path = COMP_DIR / "outputs" / "daily" / f"report-puz-{run_ts}.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# santa-2026 Per-Puzzle Pipeline Report — {run_ts} KST",
            "",
            "## 5줄 요약",
            summary_ko,
            "",
            batch_brief,
            "",
            "## Layer 3 판정 (공용 승격 vs 문제 전용 vs 기각)",
            "| spec_id | family | verdict | reason | shared_entry |",
            "|---|---|---|---|---|",
            *[
                f"| {v['spec_id']} | {v['family_id']} | {v['verdict']} | {v.get('reason','')} | {v.get('shared_knowledge_entry','')} |"
                for v in verdicts
            ],
            "",
            "## 비용 / 시간 감사",
            "| stage | model | seconds | total_tokens | thinking_tokens | conv_id |",
            "|---|---|---|---|---|---|",
            *[
                f"| {s['stage']} | {s['model']} | {s.get('duration_seconds',0):.1f} | {s.get('usage',{}).get('total_tokens',0)} | {s.get('usage',{}).get('thinking_tokens',0)} | `{s.get('conversation_id','')}` |"
                for s in stage_stats
            ],
        ]
        report_path.write_text("\n".join(lines) + "\n")

        if args.commit:
            first_line = summary_ko.splitlines()[0] if summary_ko else f"round {batch.get('round')} {batch.get('cursor')}/{batch.get('total_in_round')}"
            core.selective_git_commit_push(cfg, run_ts, first_line)

        print("\n=== SUMMARY ===")
        print(summary_ko)
        print(f"REPORT: {report_path}")
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="santa-2026 3-Layer Per-Puzzle + Shared-Knowledge Pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--batch-size", type=int, default=50)
    p_run.add_argument("--triage-k", type=int, default=10)
    p_run.add_argument("--deep-k", type=int, default=2)
    p_run.add_argument("--skip-ops", action="store_true")
    p_run.add_argument("--skip-layer2", action="store_true")
    p_run.add_argument("--no-toolbox", action="store_true")
    p_run.add_argument("--commit", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_dr = sub.add_parser("dry-run")
    p_dr.add_argument("--batch-size", type=int, default=50)
    p_dr.add_argument("--triage-k", type=int, default=10)
    p_dr.add_argument("--deep-k", type=int, default=2)
    p_dr.set_defaults(func=cmd_dry_run)

    p_st = sub.add_parser("status")
    p_st.set_defaults(func=cmd_status)

    p_sm = sub.add_parser("smoke-schemas")
    p_sm.set_defaults(func=cmd_smoke_schemas)

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
