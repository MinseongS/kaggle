# santa-2026 자동 실행 절차 (Antigravity 4단계, Orca 하루 2회)

## 절대 규칙
- 사용자에게 쓰는 모든 글은 한국어.
- `DIRECTIVES.md` 와 `automation/track_ledger.json` 을 따른다. 무료 자원만, 솔로, 공개 프로그램은 Apache/CC0 출처만 바닥 머지.
- 점수는 로컬 `src/santa/verify.py` = LB. 무효 프로그램 1개면 파일 전체 거부 → `daily.sh`·`harvest_own.py` 검증 필수.
- **트랙 E(`vwalk` TR 미세 변형)는 잠금(`LOCKED`)됨.** `vwalk-v3` 는 상시 연산 팜(`src/santa/farm.py`) 베이스라인으로만 돌린다.
- `data/pub/santa-2026-frontier-history-pool/` 은 원격 403 이므로 절대 삭제하지 않는다.

## 실행 명령 (오케스트레이터)
```bash
python3 /Users/minseong/project/kaggle/scripts/agy_pipeline.py run --comp santa-2026 --commit
```
이 명령이 아래 4단계를 순서대로 자동 제어한다:
0. **Stage 0 Ops (0토큰)**: `scripts/daily.sh` + `scripts/santa_state.py` (`outputs/pipeline/state_brief.md` 생성) + `src/santa/farm.py ensure-running`
1. **Stage 1 Architect (`gemini-4-carbon-high`)**: `src/`·`cpp/` 편집 금지, `LOCKED` 계열 배제, 최대 2개 직교 스펙 JSON 발행.
2. **Stage 2 Builder (`gemini-4-neon-high`)**: 스펙 구현 → `verify.py` → 빠른 스모크 게이트 → `scripts/bench_lock.py` 아래 고정 CPU A/B 벤치 → `src/santa/harvest_own.py` 로 자체 이득 즉시 수확.
3. **Stage 3 Judge (`gemini-4-carbon-high`)**: `EXPERIMENTS.md`·`HYPOTHESES.md`·(저녁) `research/RETRO.md`·(일요일 저녁) `outputs/weekly/summary-*.md`·`insights/inbox/santa-2026.md` 기록. 코드 게이트가 `track_ledger.json` 자동 갱신(2연속 실패 시 `LOCKED`, `REFINE_ONCE` 가설당 1회 상한), `PROMOTE`/자체 이득 시 `farm_portfolio.json` 자동 등록 + `daily.sh` 즉시 제출 + 선택적 `git commit & push`.

## 수동 운영 / 점검
- 상태 확인: `python3 ../../scripts/agy_pipeline.py status --comp santa-2026`
- 프롬프트 드라이런: `python3 ../../scripts/agy_pipeline.py dry-run --comp santa-2026`
- 트랙 C 팜 상태: `uv run python src/santa/farm.py status` / 시작: `bash scripts/farm.sh` / 중지: `uv run python src/santa/farm.py stop`
- 리포트 위치: `outputs/daily/report-<TS>.md`
