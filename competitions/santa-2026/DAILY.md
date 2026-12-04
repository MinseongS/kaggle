# santa-2026 자동 실행 절차 (Orca, 하루 2회)

## 절대 규칙
- 사용자에게 쓰는 모든 글은 한국어.
- `DIRECTIVES.md` 를 먼저 읽고 따른다. 무료 자원만, 솔로, 공개 해 위 국소 다듬기 금지(자체 엔진·자체 기법이 몸체).
- 점수는 로컬 `src/santa/verify.py` = LB (11-30 제출로 일치 확인). 무효 프로그램 하나면 파일 전체 거부 → 제출 전 verify 필수 (daily.sh 가 함).
- 공개 프로그램은 Apache/CC0 출처만 머지 (수상 라이선스 조건).
- 오늘 기준 컷이 아니라 **마감(2027-01-28) 예상 컷**을 목표선으로 쓴다 (`lbtrack.py` 투영).

## 절차
0. `date` 로 시각 확인. `DIRECTIVES.md`, `HYPOTHESES.md`, `EXPERIMENTS.md` 끝 20줄, `automation/daily_log.md` 끝 3블록 읽기.
1. `bash scripts/daily.sh` — 공개 바닥 갱신 → 자체 결과(`outputs/own/*.csv`)와 머지 → 이전 제출보다 좋으면 제출 → LB 기록·투영.
2. 공개 동향 점검 (I-21): 바닥이 전 실행 대비 크게(≥300) 줄었으면 `kaggle kernels list --competition santa-2026 --sort-by dateRun` 로 새 기법을 확인해 `research/02-...md` 끝에 3줄 이내 추가 (기법 베끼기 목적 아님, 우리 가설 재점검용).
3. 기반·가설 작업 (`HYPOTHESES.md` '활성 트랙' 우선순위 E > A > C > D): 먼저 `research/engine/PLAN.md` 의 "다음 단계"를 읽고 이어서 한다. 이번 실행이 끝나기 전에 PLAN.md 에 진행 상황과 다음 단계를 다시 적는다. 체크포인트 날짜(E1 12-08, E2 12-12)를 넘겼는데 기준에 못 미치면 리포트 맨 위에 적고 사용자 판단을 요청한다. 한 실행에 끝나는 작은 일만 고르지 않는다.
4. 연산: 트랙 C 상주 러너(`scripts/farm.sh`)가 있으면 살아 있는지, CPU 를 쓰고 있는지, `outputs/own/farm-*.csv` 가 갱신되는지 확인하고, 죽어 있으면 다시 띄운다. 러너가 아직 없으면(E1 이전) 이 단계는 생략한다. 이어서 `bash scripts/daily.sh` 를 다시 돌린다 (개선 시 즉시 제출).
5. `EXPERIMENTS.md` 한 줄 기록 (날짜 | exp | 변경점 | 로컬 점수/자체 이득 | LB | 메모), `HYPOTHESES.md` 판정 갱신.
6. 리포트 `outputs/daily/report-<TS>.md`: 현재 LB·순위, #1/금/은/동 컷과 마감 투영, **컷−바닥 갭(동/은/금/#1)**, 자체 이득(바닥 대비), 트랙별 진행(E 회수율, A 산출물, C 러너 상태·CPU-h), 다음 할 일.
6b. 21:00 실행에서만 `research/RETRO.md` 에 오늘 블록(5줄)을 추가한다. 전략은 바꾸지 않는다. 일요일 21:00 실행은 `outputs/weekly/summary-<날짜>.md` 도 만든다: 7일간 자체 이득·컷−바닥 갭 표, 트랙별 진행, CPU-h, 실행 누락·실패 목록. 리포트 맨 위에는 "주간 점검 필요 (REVIEW.md)"라고 적는다. 체크포인트 날(12-08, 12-12)에도 같은 문구를 적는다.
7. git commit (data/outputs 제외) & push.
