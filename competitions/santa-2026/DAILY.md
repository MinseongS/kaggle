# santa-2026 자동 실행 절차 (Antigravity 3계층 문제별 공략 + 공용 지식, Orca 하루 2회)

## 핵심 철학
- **최적화는 문제별로, 축적은 공용 지식만**: 낭비 적음(`waste < 15`, 이미 압축된 ~490문제)은 건너뛰고 **낭비 `≥ 15` (또는 `fresh`) ~510문제**만 1회 50문제 × 하루 2회 = **하루 100문제**씩 **5일 회전** → Round 2부터는 최상위 200문제에 집중한다.
- 문제 전용 해법은 `outputs/own/`·`outputs/puzzles/<id>/` 에만 두고, **≥2문제에서 검증된 원리만 `research/SHARED_KNOWLEDGE.md` + `automation/toolbox.json` 에 승격**한다.

## 실행 명령 (Orca 자동화)
```bash
python3 /Users/minseong/project/kaggle/competitions/santa-2026/scripts/puzzle_pipeline.py run --batch-size 50 --triage-k 10 --deep-k 2 --commit
```
실행 단계:
- **Layer 0 Ops (0토큰)**: `scripts/daily.sh` + `scripts/santa_state.py` + `src/santa/farm.py ensure-running`
- **Layer 1 Microscope (0토큰, 50문제)**: `scripts/puzzle_microscope.py` — 수학·낭비 프로파일링 + `automation/toolbox.json` 공용 무기 일괄 실행
- **Layer 2 Batch Triage (`gemini-helium-high`, 2×5=10문제)**: 상위 10문제 프로파일 기반 맞춤 공략 → `outputs/own/` 즉시 수확
- **Layer 3 Deep Dissection (`Carbon High → Neon High → Carbon High`, 2문제)**: 최상위 대어 2문제 정밀 해부 → Neon 구현·검증 → Carbon 공용 지식 승격(`PROMOTE_SHARED`) / 문제 전용(`PUZZLE_ONLY_WIN`) / 기각(`KILL`, 2연속 실패 시 `LOCKED`) + 자체 이득 시 즉시 Kaggle 제출 + 대시보드 갱신 + 선택적 커밋

## 수동 운영 / 점검
- 진행 현황: `python3 scripts/puzzle_pipeline.py status`
- 드라이런 (0토큰): `python3 scripts/puzzle_pipeline.py dry-run --batch-size 50`
- 공용 범용 파이프라인(필요 시): `python3 ../../scripts/agy_pipeline.py run --comp santa-2026 --commit`
- 트랙 C 팜: `uv run python src/santa/farm.py status` / `bash scripts/farm.sh`
- 리포트: `outputs/daily/report-puz-<TS>.md`
