#!/usr/bin/env python3
"""Antigravity 4-Stage Multi-Model Kaggle Pipeline Orchestrator (stdlib-only).

Stages:
  0. Ops (0 LLM tokens)        : runs hooks.pre_ops_cmd -> reads outputs/pipeline/state_brief.md
  1. Architect (Carbon High)   : diagnoses gaps, locks dead families, outputs 1..N orthogonal specs (no src/cpp edits)
  2. Builder/Bench (Neon High) : implements spec, verifies, runs smoke test -> gated A/B bench via bench_lock.py
  3. Judge/Gate (Carbon High)  : records verdicts, enforces 2-strike lock & 1-refine cap, promotes winners, writes report

Subcommands:
  run --comp <slug> [--commit] [--skip-ops] [--max-specs N]
  ops --comp <slug>
  status --comp <slug>
  dry-run --comp <slug>
  smoke-schemas
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DIR = REPO_ROOT / "scripts" / "schemas"
BENCH_LOCK = REPO_ROOT / "scripts" / "bench_lock.py"

KST = dt.timezone(dt.timedelta(hours=9))

STRIP_ENV_KEYS = (
    "ANTIGRAVITY_AGENT",
    "ANTIGRAVITY_TRAJECTORY_ID",
    "ANTIGRAVITY_CONVERSATION_ID",
    "ANTIGRAVITY_ROOT_CONVERSATION_ID",
    "ANTIGRAVITY_SOURCE_METADATA",
    "ANTIGRAVITY_LS_ADDRESS",
    "ANTIGRAVITY_CSRF_TOKEN",
)


def now_kst() -> dt.datetime:
    return dt.datetime.now(tz=KST)


def ts_kst() -> str:
    return now_kst().strftime("%Y%m%d-%H%M")


def resolve_agy() -> str:
    found = shutil.which("agy")
    if found:
        return found
    fallback = Path("/Users/minseong/.local/bin/agy")
    if fallback.exists():
        return str(fallback)
    raise RuntimeError("agy binary not found in PATH or /Users/minseong/.local/bin/agy")


def clean_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in STRIP_ENV_KEYS:
        env.pop(k, None)
    extra_paths = [
        "/Users/minseong/.local/bin",
        "/opt/homebrew/bin",
        "/opt/homebrew/Caskroom/miniconda/base/bin",
    ]
    cur = env.get("PATH", "")
    parts = [p for p in cur.split(":") if p]
    for p in reversed(extra_paths):
        if p not in parts:
            parts.insert(0, p)
    env["PATH"] = ":".join(parts)
    return env


def read_text_safe(path: Path, limit: int = 30000) -> str:
    if not path.exists():
        return ""
    txt = path.read_text(errors="replace")
    if len(txt) > limit:
        return txt[:limit] + f"\n... [truncated {len(txt) - limit} chars]"
    return txt


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text())


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def comp_dir(slug: str) -> Path:
    d = REPO_ROOT / "competitions" / slug
    if not d.is_dir():
        raise FileNotFoundError(f"Competition directory not found: {d}")
    return d


def load_config(cdir: Path) -> dict[str, Any]:
    cfg_path = cdir / "automation" / "pipeline.json"
    cfg = load_json(cfg_path, {}) or {}
    cfg.setdefault("slug", cdir.name)
    cfg.setdefault("type", "tabular")
    cfg.setdefault("models", {})
    cfg["models"].setdefault("architect", "gemini-4-carbon-high")
    cfg["models"].setdefault("builder", "gemini-4-neon-high")
    cfg["models"].setdefault("judge", "gemini-4-carbon-high")
    cfg.setdefault("timeouts_sec", {})
    cfg["timeouts_sec"].setdefault("architect", 900)
    cfg["timeouts_sec"].setdefault("builder", 1800)
    cfg["timeouts_sec"].setdefault("judge", 900)
    cfg.setdefault("max_parallel_specs", 1)
    cfg.setdefault("max_consecutive_failures_per_family", 2)
    cfg.setdefault("max_refines_per_hypothesis", 1)
    cfg.setdefault("hooks", {})
    cfg.setdefault("domain_guidance", "")
    cfg.setdefault("builder_notes", "")
    cfg.setdefault("git_paths", [
        f"competitions/{cdir.name}/DIRECTIVES.md",
        f"competitions/{cdir.name}/DAILY.md",
        f"competitions/{cdir.name}/REVIEW.md",
        f"competitions/{cdir.name}/HYPOTHESES.md",
        f"competitions/{cdir.name}/EXPERIMENTS.md",
        f"competitions/{cdir.name}/automation",
        f"competitions/{cdir.name}/research",
        f"competitions/{cdir.name}/scripts",
        f"competitions/{cdir.name}/src",
        f"competitions/{cdir.name}/cpp",
        f"insights/inbox/{cdir.name}.md",
    ])
    return cfg


def load_ledger(cdir: Path) -> dict[str, Any]:
    path = cdir / "automation" / "track_ledger.json"
    data = load_json(path, None)
    if not isinstance(data, dict):
        data = {}
    data.setdefault("families", {})
    data.setdefault("refines", {})
    data.setdefault("pending_refines", {})
    data.setdefault("history", [])
    return data


def save_ledger(cdir: Path, ledger: dict[str, Any]) -> None:
    save_json(cdir / "automation" / "track_ledger.json", ledger)


def locked_family_ids(ledger: dict[str, Any]) -> list[str]:
    return sorted(
        fid for fid, info in ledger.get("families", {}).items()
        if isinstance(info, dict) and info.get("status") == "LOCKED"
    )


def run_shell_hook(cmd: str, cwd: Path, label: str, timeout: int = 900) -> subprocess.CompletedProcess[str]:
    print(f"[{label}] $ {cmd}", flush=True)
    proc = subprocess.run(
        ["bash", "-lc", cmd],
        cwd=str(cwd),
        env=clean_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.stdout.strip():
        print(f"[{label} stdout]\n{proc.stdout.strip()}", flush=True)
    if proc.stderr.strip():
        print(f"[{label} stderr]\n{proc.stderr.strip()}", file=sys.stderr, flush=True)
    if proc.returncode != 0:
        print(f"[{label}] WARN exit={proc.returncode}", file=sys.stderr, flush=True)
    return proc


def parse_envelope(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if not text:
        raise ValueError("Empty stdout from agy -p")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Fallback: locate last JSON object line
        for line in reversed(text.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                return json.loads(line)
        raise


def run_agy_headless(
    *,
    prompt: str,
    model: str,
    schema_path: Path,
    cwd: Path,
    timeout_sec: int,
    stage_name: str,
    save_path: Path | None = None,
) -> dict[str, Any]:
    agy = resolve_agy()
    cmd = [
        agy,
        "-p", prompt,
        "--model", model,
        "--dangerously-skip-permissions",
        "--disable-slash-commands",
        "--add-dir", str(REPO_ROOT),
        "--output-format", "json",
        "--json-schema", str(schema_path),
        "--print-timeout", f"{timeout_sec}s",
    ]
    print(f"[{stage_name}] invoking {model} (timeout {timeout_sec}s)...", flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=clean_env(),
        capture_output=True,
        text=True,
        timeout=timeout_sec + 120,
    )
    if proc.stderr.strip():
        stderr_tail = proc.stderr.strip()[-1500:]
        print(f"[{stage_name} stderr] {stderr_tail}", file=sys.stderr, flush=True)
    if save_path is not None and proc.stdout.strip():
        try:
            save_json(save_path, parse_envelope(proc.stdout))
        except Exception:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.with_suffix(".raw.txt").write_text(proc.stdout + "\n---STDERR---\n" + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{stage_name} failed (exit={proc.returncode}): {proc.stdout[-1000:]} {proc.stderr[-1000:]}"
        )
    env_obj = parse_envelope(proc.stdout)
    if save_path is not None:
        save_json(save_path, env_obj)
    if env_obj.get("status") != "SUCCESS":
        raise RuntimeError(f"{stage_name} non-SUCCESS status={env_obj.get('status')} error={env_obj.get('error')}")
    structured = env_obj.get("structured_output")
    if structured is None:
        # Attempt parsing response text as JSON
        structured = json.loads(env_obj.get("response", ""))
    usage = env_obj.get("usage", {})
    print(
        f"[{stage_name}] done in {env_obj.get('duration_seconds', 0):.1f}s "
        f"(tokens={usage.get('total_tokens', 0)}, thinking={usage.get('thinking_tokens', 0)})",
        flush=True,
    )
    return {
        "structured": structured,
        "conversation_id": env_obj.get("conversation_id", ""),
        "duration_seconds": env_obj.get("duration_seconds", 0),
        "usage": usage,
    }


def git_status_snapshot(cdir: Path, subdirs: tuple[str, ...] = ("src", "cpp")) -> set[str]:
    targets = [str((cdir / s).relative_to(REPO_ROOT)) for s in subdirs if (cdir / s).exists()]
    if not targets:
        return set()
    proc = subprocess.run(
        ["git", "status", "--porcelain", "--", *targets],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    return {line for line in proc.stdout.splitlines() if line.strip()}


def revert_unauthorized_changes(before: set[str], after: set[str]) -> list[str]:
    added = sorted(after - before)
    reverted: list[str] = []
    for line in added:
        status = line[:2]
        rel = line[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1].strip()
        full = REPO_ROOT / rel
        if status == "??":
            if full.is_dir():
                shutil.rmtree(full, ignore_errors=True)
            elif full.exists():
                full.unlink()
            reverted.append(f"removed untracked {rel}")
        else:
            subprocess.run(["git", "checkout", "--", rel], cwd=str(REPO_ROOT), check=False)
            reverted.append(f"reverted {rel}")
    return reverted


def build_architect_prompt(
    cdir: Path,
    cfg: dict[str, Any],
    ledger: dict[str, Any],
    state_brief: str,
    max_specs: int,
    extra_error: str = "",
) -> str:
    slug = cfg["slug"]
    ctype = cfg["type"]
    directives = read_text_safe(cdir / "DIRECTIVES.md", 12000)
    hypotheses = read_text_safe(cdir / "HYPOTHESES.md", 16000)
    protocol = read_text_safe(REPO_ROOT / "insights" / "PROTOCOL.md", 4000)
    common_ins = read_text_safe(REPO_ROOT / "insights" / "common.md", 8000)
    playbook_ins = read_text_safe(REPO_ROOT / "insights" / "playbooks" / f"{ctype}.md", 8000)

    locked = {
        fid: info for fid, info in ledger.get("families", {}).items()
        if isinstance(info, dict) and info.get("status") == "LOCKED"
    }
    pending_refines = ledger.get("pending_refines", {})

    err_block = f"\n## PREVIOUS VALIDATION ERROR (MUST FIX)\n{extra_error}\n" if extra_error else ""

    return f"""You are **Stage 1: Architect** (Gemini Carbon High) for Kaggle competition `{slug}` (type: `{ctype}`).
Working directory: `{cdir}`. Current time (KST): {now_kst().strftime('%Y-%m-%d %H:%M')}.

## STRICT ROLE RULES
1. **DO NOT edit, create, or delete any file under `src/`, `cpp/`, `bin/`, or `data/`.** (You may inspect files read-only and run quick read-only checks if needed.)
1b. **STRICT TOOL/TIME BUDGET (CRITICAL):** You have a hard `{cfg['timeouts_sec']['architect']}s` timeout. Do **AT MOST 6 fast read-only tool calls** (<= 3 minutes total) to inspect files or check summary counts, then **IMMEDIATELY output the final JSON**. NEVER write or debug solver prototypes in `python3 -c` during Stage 1 — leave all prototyping and benchmarking to Stage 2 Neon Builder!
2. **NO minor parameter tuning.** Every spec must test a structurally distinct algorithm, representation, move operator, model architecture, or feature family.
3. **Autonomous Pivot Authority:** You do NOT need to wait for human approval to kill stalled tracks or open new paradigms. Check `locked_families` below — NEVER emit a spec whose `family_id` is already `LOCKED`.
4. **Pending Refines:** If `pending_refines` is non-empty, you may schedule at most ONE spec addressing a pending refine (marked clearly with the same `hypothesis_id`), and use any remaining spec slot (up to `max_specs={max_specs}`) for an orthogonal new paradigm.
5. **Pre-Mortem Required:** Every spec MUST explicitly contrast its mechanism against previously rejected/locked families and explain why it avoids their failure mode.
6. Emit between 1 and {max_specs} orthogonal specs. Target measurable, fast-verifiable M0/A-B checks wrapped in `python3 ../../scripts/bench_lock.py ...` where CPU contention matters.
7. Return output strictly matching the JSON schema.
{err_block}
## COMPETITION DOMAIN GUIDANCE
{cfg.get('domain_guidance', '')}

## LOCKED (EXHAUSTED) FAMILIES — FORBIDDEN TO RETRY
```json
{json.dumps(locked, ensure_ascii=False, indent=2)}
```

## PENDING REFINES (MAX 1 REFINE PER HYPOTHESIS)
```json
{json.dumps(pending_refines, ensure_ascii=False, indent=2)}
```

## STAGE 0 STATE BRIEF (FRESH DATA)
{state_brief or '(no state_brief.md generated yet)'}

## DIRECTIVES.md
{directives}

## HYPOTHESES.md
{hypotheses}

## INSIGHTS (PROTOCOL + COMMON + PLAYBOOK:{ctype})
{protocol}
---
{common_ins}
---
{playbook_ins}
"""


def build_builder_prompt(
    cdir: Path,
    cfg: dict[str, Any],
    spec: dict[str, Any],
    run_ts: str,
) -> str:
    slug = cfg["slug"]
    return f"""You are **Stage 2: Builder & Fast Bench Runner** (Gemini Neon High) for Kaggle competition `{slug}`.
Working directory: `{cdir}`. Run timestamp: `{run_ts}`.

## STRICT ROLE RULES
1. Implement **ONLY** the assigned spec below. Do NOT change the hypothesis, do NOT perform unrequested parameter sweeps, and do NOT touch unrelated files or `dashboard/`.
2. Follow monorepo conventions: Python only via `uv run`, C/C++ sources in `cpp/` (compile optimized `-O3` binaries into `bin/`). Never commit or delete `data/` or `outputs/` history.
3. Wrap heavy CPU benchmarks with `{BENCH_LOCK}` so the background compute farm pauses cleanly:
   `python3 {BENCH_LOCK} <ab_bench_cmd>`
4. **Hard Smoke Gate:** Run `verify_cmd` and `smoke_cmd` first.
   - If build fails, verify fails, or `smoke_cmd` does NOT satisfy `smoke_pass_condition`, **STOP IMMEDIATELY** — do NOT run `ab_bench_cmd` — and return `smoke_passed: false, ab_ran: false` with concise failure diagnostics.
5. Only if smoke passes, run `ab_bench_cmd` (wrapped in `bench_lock.py` when CPU-heavy) and record exact control vs candidate numbers.
6. Whenever you generate any candidate program/submission CSV that might beat the floor/baseline, immediately verify and harvest any per-puzzle improvements into `outputs/own/` using the competition's harvester tool (if specified in Builder Notes).
7. Do NOT edit `HYPOTHESES.md`, `EXPERIMENTS.md`, `DIRECTIVES.md`, or `automation/track_ledger.json` — Stage 3 Judge owns all record updates.
8. **TIME BUDGET:** You have a hard `{cfg['timeouts_sec']['builder']}s` limit. Keep compilation + smoke + A/B bench well within budget (target <= 15 min total) and always leave >= 2 min to return the final JSON.
9. Return output strictly matching the JSON schema.

## BUILDER NOTES FOR `{slug}`
{cfg.get('builder_notes', '')}

## ASSIGNED SPEC
```json
{json.dumps(spec, ensure_ascii=False, indent=2)}
```
"""


def build_judge_prompt(
    cdir: Path,
    cfg: dict[str, Any],
    ledger: dict[str, Any],
    state_brief: str,
    specs: list[dict[str, Any]],
    results: list[dict[str, Any]],
    run_ts: str,
) -> str:
    slug = cfg["slug"]
    now = now_kst()
    is_evening = now.hour >= 18
    is_sunday_evening = is_evening and now.weekday() == 6
    max_fail = cfg["max_consecutive_failures_per_family"]
    max_ref = cfg["max_refines_per_hypothesis"]

    retro_task = (
        f"- **EVENING RETRO REQUIRED**: Append a concise 5-line block (`## {now.strftime('%Y-%m-%d')}`) to `research/RETRO.md`."
        if is_evening
        else "- Evening RETRO not required for this morning run."
    )
    weekly_task = (
        f"- **SUNDAY WEEKLY SUMMARY REQUIRED**: Write `outputs/weekly/summary-{now.strftime('%Y-%m-%d')}.md` summarizing the past 7 days of gap, own gain, track locks, and compute harvest."
        if is_sunday_evening
        else "- Weekly summary not required today."
    )

    return f"""You are **Stage 3: Judge & Gatekeeper** (Gemini Carbon High) for Kaggle competition `{slug}`.
Working directory: `{cdir}`. Run timestamp: `{run_ts}` (KST {now.strftime('%Y-%m-%d %H:%M')}).

## STRICT GATE RULES
1. Judge each spec strictly against its `kill_threshold` and `promote_threshold` using raw measured numbers from Stage 2. Be ruthless — no wishful thinking.
2. Verdicts:
   - `KILL`: Failed smoke test, missed promote bar, zero gain, or refuted hypothesis.
   - `REFINE_ONCE`: Allowed **ONLY** for a clearly identified single implementation bug or trivial bottleneck where 1 concrete fix resolves it (code enforces cap={max_ref}; a 2nd refine is auto-converted to `KILL`).
   - `PROMOTE`: Beat control baseline meaningfully on the fixed budget OR produced verified `own_gain_delta > 0` vs floor. If it should run continuously in the background farm, set `farm_enabled: true` and supply `farm_name`, `farm_cmd_template`, `farm_segment`, `farm_secs_per_puzzle`.
3. Code automatically locks any `family_id` reaching `{max_fail}` consecutive failures in `automation/track_ledger.json` — do NOT edit `track_ledger.json` or `farm_portfolio.json` directly (the orchestrator updates them deterministically from your JSON).
4. **Update Documentation** (all prose in Korean):
   - Append one row per evaluated spec to `EXPERIMENTS.md` (`| date | exp | change | CV/local | LB | note |`).
   - Update `HYPOTHESES.md` with exact verdict and falsified assumption / promoted status.
   - If a reusable cross-competition insight was verified with numbers (per `insights/PROTOCOL.md`), append ONE line to `{REPO_ROOT}/insights/inbox/{slug}.md`. Otherwise leave it untouched.
   {retro_task}
   {weekly_task}
5. **Do NOT modify `src/`, `cpp/`, `bin/`, or `dashboard/`.**
6. **TIME BUDGET:** Hard `{cfg['timeouts_sec']['judge']}s` limit. Update docs directly in <= 4 tool calls and return the final JSON promptly.
7. Return `summary_ko_5lines` in Korean (<= 5 lines): score/rank/cuts/gaps, own gain, spec verdicts, submit/farm status, next direction.

## STAGE 0 STATE BRIEF
{state_brief or '(none)'}

## CURRENT TRACK LEDGER
```json
{json.dumps(ledger, ensure_ascii=False, indent=2)}
```

## STAGE 1 SPECS
```json
{json.dumps(specs, ensure_ascii=False, indent=2)}
```

## STAGE 2 BUILDER RESULTS
```json
{json.dumps(results, ensure_ascii=False, indent=2)}
```
"""


def apply_judge_gate(
    cdir: Path,
    cfg: dict[str, Any],
    ledger: dict[str, Any],
    decisions: list[dict[str, Any]],
    builder_by_id: dict[str, dict[str, Any]],
    run_ts: str,
) -> tuple[list[dict[str, Any]], bool]:
    max_fail = int(cfg["max_consecutive_failures_per_family"])
    max_ref = int(cfg["max_refines_per_hypothesis"])
    promoted_or_gained = False
    applied: list[dict[str, Any]] = []

    families = ledger.setdefault("families", {})
    refines = ledger.setdefault("refines", {})
    pending = ledger.setdefault("pending_refines", {})
    history = ledger.setdefault("history", [])

    portfolio_path = cdir / "automation" / "farm_portfolio.json"

    for d in decisions:
        d = dict(d)
        sid = d["spec_id"]
        hid = d["hypothesis_id"]
        fid = d["family_id"]
        verdict = d["verdict"]
        b_res = builder_by_id.get(sid, {})
        gain = float(b_res.get("own_gain_delta") or 0.0)

        override_note = ""
        if verdict == "REFINE_ONCE":
            used = int(refines.get(hid, 0))
            if used >= max_ref:
                verdict = "KILL"
                d["verdict"] = "KILL"
                override_note = f" [AUTO-OVERRIDE: refine cap {used}/{max_ref} exhausted -> KILL]"
            else:
                refines[hid] = used + 1
                pending[hid] = {
                    "spec_id": sid,
                    "family_id": fid,
                    "note": d.get("next_refine_note", ""),
                    "at": run_ts,
                }

        fam = families.setdefault(fid, {
            "status": "ACTIVE",
            "consecutive_failures": 0,
            "wins": 0,
            "reason": "",
            "updated_at": run_ts,
        })

        if verdict == "PROMOTE" or gain > 0:
            promoted_or_gained = True
            fam["consecutive_failures"] = 0
            fam["wins"] = int(fam.get("wins", 0)) + 1
            fam["status"] = "ACTIVE"
            fam["updated_at"] = run_ts
            pending.pop(hid, None)

            if d.get("farm_enabled") and d.get("farm_name") and d.get("farm_cmd_template") and portfolio_path.exists():
                pf = load_json(portfolio_path, {"solvers": []}) or {"solvers": []}
                solvers = pf.setdefault("solvers", [])
                entry = {
                    "name": d["farm_name"],
                    "enabled": True,
                    "cmd_template": d["farm_cmd_template"],
                    "segment": d.get("farm_segment") or "fresh_and_top_prio",
                    "secs_per_puzzle": float(d.get("farm_secs_per_puzzle") or 60),
                    "weight": 1.0,
                    "added_at": run_ts,
                    "spec_id": sid,
                }
                replaced = False
                for i, s in enumerate(solvers):
                    if s.get("name") == entry["name"]:
                        solvers[i] = entry
                        replaced = True
                        break
                if not replaced:
                    solvers.append(entry)
                save_json(portfolio_path, pf)

        elif verdict == "KILL":
            pending.pop(hid, None)
            fam["consecutive_failures"] = int(fam.get("consecutive_failures", 0)) + 1
            fam["updated_at"] = run_ts
            if d.get("falsified_assumption"):
                fam["reason"] = d["falsified_assumption"]
            if fam["consecutive_failures"] >= max_fail:
                fam["status"] = "LOCKED"
                fam["locked_at"] = run_ts
                override_note += f" [AUTO-LOCKED family {fid}: {fam['consecutive_failures']} consecutive failures]"

        d["override_note"] = override_note
        history.append({
            "at": run_ts,
            "spec_id": sid,
            "hypothesis_id": hid,
            "family_id": fid,
            "verdict": verdict,
            "own_gain_delta": gain,
            "override_note": override_note.strip(),
        })
        applied.append(d)

    # Keep history bounded
    ledger["history"] = history[-100:]
    save_ledger(cdir, ledger)
    return applied, promoted_or_gained


def write_daily_report(
    cdir: Path,
    run_ts: str,
    cfg: dict[str, Any],
    state_brief: str,
    arch_out: dict[str, Any] | None,
    specs: list[dict[str, Any]],
    builder_results: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    judge_summary: str,
    stage_stats: list[dict[str, Any]],
) -> Path:
    report_path = cdir / "outputs" / "daily" / f"report-{run_ts}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {cfg['slug']} AGY Pipeline Report — {run_ts} KST",
        "",
        "## 5줄 요약",
        judge_summary.strip(),
        "",
        "## Stage 3 판정",
        "| spec_id | hyp | family | verdict | assumption | note |",
        "|---|---|---|---|---|---|",
    ]
    for d in decisions:
        lines.append(
            f"| {d['spec_id']} | {d['hypothesis_id']} | {d['family_id']} | {d['verdict']} "
            f"| {d.get('falsified_assumption', '')} | {d.get('override_note', '')} {d.get('next_refine_note', '')} |"
        )
    lines += [
        "",
        "## Stage 2 측정 결과",
        "| spec_id | build | verify | smoke | A/B | control | candidate | own_gain | artifact |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in builder_results:
        lines.append(
            f"| {r['spec_id']} | {r['build_ok']} | {r['verify_ok']} | {r['smoke_passed']} | {r['ab_ran']} "
            f"| {r.get('control_value', '')} | {r.get('candidate_value', '')} | {r.get('own_gain_delta', 0)} | {r.get('own_artifact_path', '')} |"
        )
    lines += [
        "",
        "## Stage 1 진단 & 스펙",
        (arch_out or {}).get("diagnosis", "(none)"),
        "",
    ]
    for s in specs:
        lines.append(f"- **{s['spec_id']}** (`{s['family_id']}` / `{s['hypothesis_id']}`): {s['title']} — target: {s['target_segment']}")
    lines += [
        "",
        "## Stage 0 스냅숏",
        state_brief.strip() or "(none)",
        "",
        "## 비용 / 시간 감사",
        "| stage | model | seconds | total_tokens | thinking_tokens | conv_id |",
        "|---|---|---|---|---|---|",
    ]
    for st in stage_stats:
        u = st.get("usage", {})
        lines.append(
            f"| {st['stage']} | {st['model']} | {st.get('duration_seconds', 0):.1f} "
            f"| {u.get('total_tokens', 0)} | {u.get('thinking_tokens', 0)} | `{st.get('conversation_id', '')}` |"
        )
    report_path.write_text("\n".join(lines) + "\n")
    return report_path


def selective_git_commit_push(cfg: dict[str, Any], run_ts: str, summary_line: str) -> None:
    paths = [p for p in cfg.get("git_paths", []) if (REPO_ROOT / p).exists()]
    if not paths:
        return
    subprocess.run(["git", "add", "--", *paths], cwd=str(REPO_ROOT), check=False)
    diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=str(REPO_ROOT))
    if diff.returncode == 0:
        print("[git] nothing staged to commit", flush=True)
        return
    msg = f"{cfg['slug']}: agy pipeline {run_ts} — {summary_line[:72]}"
    subprocess.run(["git", "commit", "-m", msg], cwd=str(REPO_ROOT), check=True)
    push = subprocess.run(["git", "push"], cwd=str(REPO_ROOT), capture_output=True, text=True)
    if push.returncode == 0:
        print(f"[git] committed & pushed: {msg}", flush=True)
    else:
        print(f"[git] WARN push failed: {push.stderr.strip()}", file=sys.stderr, flush=True)


def cmd_ops(args: argparse.Namespace) -> int:
    cdir = comp_dir(args.comp)
    cfg = load_config(cdir)
    pre_ops = cfg["hooks"].get("pre_ops_cmd", "")
    if not pre_ops:
        print("No hooks.pre_ops_cmd configured.")
        return 0
    proc = run_shell_hook(pre_ops, cdir, "stage0-ops", timeout=900)
    return proc.returncode


def cmd_status(args: argparse.Namespace) -> int:
    cdir = comp_dir(args.comp)
    cfg = load_config(cdir)
    ledger = load_ledger(cdir)
    print(f"Competition: {cfg['slug']} (type={cfg['type']})")
    print(f"Models: {cfg['models']}")
    print(f"Locked families ({len(locked_family_ids(ledger))}): {', '.join(locked_family_ids(ledger)) or 'none'}")
    print(f"Pending refines: {list(ledger.get('pending_refines', {}).keys()) or 'none'}")
    brief = cdir / "outputs" / "pipeline" / "state_brief.md"
    if brief.exists():
        print("\n--- state_brief.md ---")
        print(brief.read_text()[:4000])
    return 0


def cmd_dry_run(args: argparse.Namespace) -> int:
    cdir = comp_dir(args.comp)
    cfg = load_config(cdir)
    ledger = load_ledger(cdir)
    state_brief = read_text_safe(cdir / "outputs" / "pipeline" / "state_brief.md", 12000)
    prompt = build_architect_prompt(cdir, cfg, ledger, state_brief, int(cfg["max_parallel_specs"]))
    print(f"=== DRY RUN: {cfg['slug']} ===")
    print(f"models: {cfg['models']}")
    print(f"locked_families: {locked_family_ids(ledger)}")
    print(f"prompt_chars: {len(prompt)}")
    print("\n--- Prompt Head (first 2500 chars) ---")
    print(prompt[:2500])
    return 0


def cmd_smoke_schemas(_: argparse.Namespace) -> int:
    model = "gemini-helium-low"
    tests = [
        (
            "architect_output.schema.json",
            "Return a minimal valid dummy architect response matching the schema (1 dummy spec, 0 tracks_to_retire). Do not run tools or edit files.",
        ),
        (
            "builder_output.schema.json",
            "Return a minimal valid dummy builder response matching the schema (smoke_passed=false, ab_ran=false, own_gain_delta=0). Do not run tools or edit files.",
        ),
        (
            "judge_output.schema.json",
            "Return a minimal valid dummy judge response matching the schema (1 KILL decision, farm_enabled=false, docs_updated=false). Do not run tools or edit files.",
        ),
    ]
    with tempfile.TemporaryDirectory() as td:
        for fname, prompt in tests:
            sp = SCHEMA_DIR / fname
            res = run_agy_headless(
                prompt=prompt,
                model=model,
                schema_path=sp,
                cwd=Path(td),
                timeout_sec=60,
                stage_name=f"smoke:{fname}",
            )
            st = res["structured"]
            if not isinstance(st, dict):
                raise RuntimeError(f"Schema {fname} did not return JSON object: {st}")
            print(f"  OK {fname}: keys={sorted(st.keys())}", flush=True)
    print("All schemas passed headless agy validation.")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cdir = comp_dir(args.comp)
    cfg = load_config(cdir)
    lock_file = Path(f"/tmp/agy-pipeline-{cfg['slug']}.lock")
    with lock_file.open("a+") as lf:
        try:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Pipeline already running for {cfg['slug']} ({lock_file}); skipping.")
            return 0

        run_ts = ts_kst()
        run_dir = cdir / "outputs" / "pipeline" / "runs" / run_ts
        run_dir.mkdir(parents=True, exist_ok=True)
        stage_stats: list[dict[str, Any]] = []

        # Stage 0: Ops (0 LLM tokens)
        if not args.skip_ops and cfg["hooks"].get("pre_ops_cmd"):
            run_shell_hook(cfg["hooks"]["pre_ops_cmd"], cdir, "stage0-ops", timeout=900)

        ledger = load_ledger(cdir)
        state_brief = read_text_safe(cdir / "outputs" / "pipeline" / "state_brief.md", 16000)
        max_specs = int(args.max_specs or cfg["max_parallel_specs"])

        # Stage 1: Architect (Carbon High)
        arch_schema = SCHEMA_DIR / "architect_output.schema.json"
        arch_model = cfg["models"]["architect"]
        arch_timeout = int(cfg["timeouts_sec"]["architect"])
        arch_out: dict[str, Any] = {}
        valid_specs: list[dict[str, Any]] = []
        extra_err = ""

        for attempt in range(2):
            before_git = git_status_snapshot(cdir)
            arch_prompt = build_architect_prompt(cdir, cfg, ledger, state_brief, max_specs, extra_err)
            arch_res = run_agy_headless(
                prompt=arch_prompt,
                model=arch_model,
                schema_path=arch_schema,
                cwd=cdir,
                timeout_sec=arch_timeout,
                stage_name=f"stage1-architect#{attempt + 1}",
                save_path=run_dir / f"stage1_architect_{attempt + 1}.json",
            )
            stage_stats.append({
                "stage": f"stage1-architect#{attempt + 1}",
                "model": arch_model,
                "duration_seconds": arch_res["duration_seconds"],
                "usage": arch_res["usage"],
                "conversation_id": arch_res["conversation_id"],
            })
            after_git = git_status_snapshot(cdir)
            reverted = revert_unauthorized_changes(before_git, after_git)
            if reverted:
                print(f"[stage1-architect] WARN unauthorized code edits reverted: {reverted}", file=sys.stderr, flush=True)

            arch_out = arch_res["structured"]
            # Apply tracks_to_retire immediately
            for tr in arch_out.get("tracks_to_retire", []):
                fid = tr["family_id"]
                fam = ledger["families"].setdefault(fid, {"consecutive_failures": 0, "wins": 0})
                fam["status"] = "LOCKED"
                fam["reason"] = tr["reason"]
                fam["locked_at"] = run_ts
                fam["updated_at"] = run_ts
            save_ledger(cdir, ledger)

            locked_set = set(locked_family_ids(ledger))
            dropped = []
            valid_specs = []
            for sp in arch_out.get("specs", [])[:max_specs]:
                if sp["family_id"] in locked_set:
                    dropped.append(sp["family_id"])
                else:
                    valid_specs.append(sp)

            if valid_specs:
                if dropped:
                    print(f"[stage1-architect] dropped specs targeting locked families: {dropped}", flush=True)
                break
            extra_err = f"All proposed specs targeted LOCKED families: {dropped}. Choose completely different family_ids NOT in {sorted(locked_set)}."
            print(f"[stage1-architect] retrying: {extra_err}", file=sys.stderr, flush=True)

        if not valid_specs:
            raise RuntimeError("Stage 1 Architect failed to emit any non-locked spec after retry.")

        save_json(run_dir / "stage1_specs.json", valid_specs)

        # Stage 2: Builder & Fast Bench (Neon High)
        builder_schema = SCHEMA_DIR / "builder_output.schema.json"
        builder_model = cfg["models"]["builder"]
        builder_timeout = int(cfg["timeouts_sec"]["builder"])
        builder_results: list[dict[str, Any]] = []

        for idx, spec in enumerate(valid_specs, start=1):
            b_prompt = build_builder_prompt(cdir, cfg, spec, run_ts)
            try:
                b_res = run_agy_headless(
                    prompt=b_prompt,
                    model=builder_model,
                    schema_path=builder_schema,
                    cwd=cdir,
                    timeout_sec=builder_timeout,
                    stage_name=f"stage2-builder-{idx}:{spec['spec_id']}",
                    save_path=run_dir / f"stage2_builder_{idx}_{spec['spec_id']}.json",
                )
                stage_stats.append({
                    "stage": f"stage2-builder-{idx}:{spec['spec_id']}",
                    "model": builder_model,
                    "duration_seconds": b_res["duration_seconds"],
                    "usage": b_res["usage"],
                    "conversation_id": b_res["conversation_id"],
                })
                builder_results.append(b_res["structured"])
            except Exception as exc:
                print(f"[stage2-builder-{idx}:{spec['spec_id']}] WARN failed/timeout: {exc}", file=sys.stderr, flush=True)
                builder_results.append({
                    "spec_id": spec["spec_id"],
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

        save_json(run_dir / "stage2_results.json", builder_results)

        # Stage 3: Judge & Gate (Carbon High)
        judge_schema = SCHEMA_DIR / "judge_output.schema.json"
        judge_model = cfg["models"]["judge"]
        judge_timeout = int(cfg["timeouts_sec"]["judge"])
        j_prompt = build_judge_prompt(cdir, cfg, ledger, state_brief, valid_specs, builder_results, run_ts)
        j_res = run_agy_headless(
            prompt=j_prompt,
            model=judge_model,
            schema_path=judge_schema,
            cwd=cdir,
            timeout_sec=judge_timeout,
            stage_name="stage3-judge",
            save_path=run_dir / "stage3_judge.json",
        )
        stage_stats.append({
            "stage": "stage3-judge",
            "model": judge_model,
            "duration_seconds": j_res["duration_seconds"],
            "usage": j_res["usage"],
            "conversation_id": j_res["conversation_id"],
        })
        j_out = j_res["structured"]

        builder_by_id = {r["spec_id"]: r for r in builder_results}
        applied_decisions, promoted_or_gained = apply_judge_gate(
            cdir, cfg, ledger, j_out.get("decisions", []), builder_by_id, run_ts
        )

        # Post-promote & post-run hooks
        if promoted_or_gained and cfg["hooks"].get("post_promote_cmd"):
            run_shell_hook(cfg["hooks"]["post_promote_cmd"], cdir, "post-promote", timeout=900)
        if cfg["hooks"].get("post_run_cmd"):
            run_shell_hook(cfg["hooks"]["post_run_cmd"], cdir, "post-run", timeout=600)

        summary_ko = j_out.get("summary_ko_5lines", "").strip()
        report_path = write_daily_report(
            cdir, run_ts, cfg, state_brief, arch_out, valid_specs,
            builder_results, applied_decisions, summary_ko, stage_stats,
        )
        print(f"\n[report] {report_path}", flush=True)

        if args.commit:
            first_line = summary_ko.splitlines()[0] if summary_ko else "done"
            selective_git_commit_push(cfg, run_ts, first_line)

        print("\n=== SUMMARY ===")
        print(summary_ko)
        print(f"REPORT: {report_path}")
        return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Antigravity 4-stage Kaggle pipeline orchestrator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run full 4-stage pipeline")
    p_run.add_argument("--comp", required=True)
    p_run.add_argument("--commit", action="store_true")
    p_run.add_argument("--skip-ops", action="store_true")
    p_run.add_argument("--max-specs", type=int, default=0)
    p_run.set_defaults(func=cmd_run)

    p_ops = sub.add_parser("ops", help="Run Stage 0 ops only (0 LLM tokens)")
    p_ops.add_argument("--comp", required=True)
    p_ops.set_defaults(func=cmd_ops)

    p_st = sub.add_parser("status", help="Show competition ledger and state brief")
    p_st.add_argument("--comp", required=True)
    p_st.set_defaults(func=cmd_status)

    p_dr = sub.add_parser("dry-run", help="Render Stage 1 Architect prompt without invoking LLMs")
    p_dr.add_argument("--comp", required=True)
    p_dr.set_defaults(func=cmd_dry_run)

    p_sm = sub.add_parser("smoke-schemas", help="Validate all JSON schemas against headless agy -p")
    p_sm.set_defaults(func=cmd_smoke_schemas)
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
