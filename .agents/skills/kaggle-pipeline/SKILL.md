---
name: kaggle-pipeline
description: >-
  Operate and inspect the monorepo's Antigravity 4-stage multi-model Kaggle
  pipeline (Stage 0 Ops, Stage 1 Carbon Architect, Stage 2 Neon Builder/Bench,
  Stage 3 Carbon Judge/Gate), track_ledger.json circuit breakers, bench_lock.py,
  and background compute farms.
---

# Kaggle Antigravity 4-Stage Pipeline

## Architecture
- **Stage 0 (Ops, 0 LLM tokens)**: runs `hooks.pre_ops_cmd` in `competitions/<slug>/automation/pipeline.json`, producing `outputs/pipeline/state_brief.md` (and ensuring any background farm is alive).
- **Stage 1 (Architect, `gemini-4-carbon-high`)**: read-only diagnosis, retires exhausted families, emits 1..`max_parallel_specs` orthogonal specs matching `scripts/schemas/architect_output.schema.json`. Any accidental edits under `src/` or `cpp/` are automatically reverted.
- **Stage 2 (Builder & Bench, `gemini-4-neon-high`)**: implements each spec, enforces `verify_cmd` + fast `smoke_cmd` gate before running `ab_bench_cmd` wrapped in `scripts/bench_lock.py`, and harvests per-puzzle wins immediately.
- **Stage 3 (Judge & Gate, `gemini-4-carbon-high`)**: updates `EXPERIMENTS.md`, `HYPOTHESES.md`, evening `research/RETRO.md`, Sunday `outputs/weekly/summary-*.md`, and `insights/inbox/<slug>.md`. The Python orchestrator deterministically updates `automation/track_ledger.json` (2 consecutive `KILL`s → `LOCKED`; `REFINE_ONCE` capped at 1 per hypothesis), upserts promoted solvers into `automation/farm_portfolio.json`, triggers `post_promote_cmd`, and performs selective git commit/push on `git_paths`.

## Commands
```bash
# Full run (with selective git commit & push)
python3 /Users/minseong/project/kaggle/scripts/agy_pipeline.py run --comp <slug> --commit

# Stage 0 ops only (0 LLM tokens)
python3 /Users/minseong/project/kaggle/scripts/agy_pipeline.py ops --comp <slug>

# Inspect ledger + state brief
python3 /Users/minseong/project/kaggle/scripts/agy_pipeline.py status --comp <slug>

# Preview Stage 1 Carbon Architect prompt without calling LLMs
python3 /Users/minseong/project/kaggle/scripts/agy_pipeline.py dry-run --comp <slug>

# Verify all 3 JSON schemas against headless agy -p
python3 /Users/minseong/project/kaggle/scripts/agy_pipeline.py smoke-schemas
```

## Circuit Breaker & Unlocking
- Locked families live in `competitions/<slug>/automation/track_ledger.json` under `families.<family_id>.status == "LOCKED"`.
- Do NOT manually unlock a family unless you are in a human-reviewed session and have a fundamentally new algorithmic reason.
- For `santa-2026`, `src/santa/farm.py` automatically pauses new batches when `/tmp/agy-bench.active` exists (created by `scripts/bench_lock.py`).
