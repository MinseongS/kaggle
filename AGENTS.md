# Kaggle monorepo (Antigravity Rules)

목표: Kaggle Competitions Master (금 1 + 은 2). **솔로 참가만** 한다 (팀 병합 제안 금지).

## 구조
- `competitions/<slug>/` — 대회별 **독립 uv 프로젝트** (`pyproject.toml` / `uv.lock`). uv workspace로 묶지 않는다.
- `libs/kkit/` — 공용 유틸 (editable 의존성). 두 대회 이상에서 반복된 코드만 승격.
- `scripts/agy_pipeline.py` — **Antigravity 4단계 자동 파이프라인 오케스트레이터** (Stage 0 Ops [0토큰] → Stage 1 Architect [`gemini-4-carbon-high`] → Stage 2 Builder/Bench [`gemini-4-neon-high`] → Stage 3 Judge/Gate [`gemini-4-carbon-high`]).
- `scripts/bench_lock.py` — CPU 벤치마크 상호 배제 락 (`/tmp/agy-bench.active` 생성해 백그라운드 팜 자동 일시정지).
- `scripts/schemas/` — Stage 1/2/3 Gemini 호환 JSON 스키마.
- `insights/` — 대회를 넘어서는 지식. 대회 세션은 `PROTOCOL.md` 를 따르고, 정제는 주간 큐레이터(`CURATOR.md`, Carbon)가 수행한다.
- `templates/competition/` — 새 대회 템플릿. `scripts/new-comp.sh <slug>` 로 생성.

## 파이프라인 원칙 (필수)
1. **설계(Carbon)와 실행(Neon)의 엄격한 분리**: Stage 1(Architect)·Stage 3(Judge)는 `src/`·`cpp/`를 고치지 않고, Stage 2(Builder)는 `spec` 외의 파라미터 튜닝이나 문서 수정을 하지 않는다.
2. **자율 서킷 브레이커**: 동일 `family_id` 2회 연속 실패 시 `automation/track_ledger.json` 에서 자동 `LOCKED`. `REFINE_ONCE` 는 가설당 최대 1회(2회차는 코드가 자동 `KILL`).
3. **데이터·산출물 보안**: `data/`, `outputs/`, `models/` 는 git 에 넣지 않는다. 커밋 시 `git add -A` 대신 `pipeline.json` 의 `git_paths` 만 선택적으로 스테이징한다.
4. **도구 규칙**: Python 은 `uv run` / `uv add` 만 사용. C/C++ 는 대회 폴더의 `cpp/` (`bin/` 바이너리). Kaggle CLI 로 안 되는 탐색은 `ego-browser`.
5. **모든 사용자 응답·리포트·가설 기록은 한국어**로 작성한다.
6. 상세 운영 가이드는 `.agents/skills/kaggle-pipeline/SKILL.md` 를 참고한다.
