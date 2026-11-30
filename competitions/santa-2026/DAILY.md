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
3. 엔진 작업: `HYPOTHESES.md` 최우선 활성 가설의 다음 마일스톤을 진행 (I-18: 큰 가설은 승인 다음 실행에 M0 착수). 실험 하나에 변경점 하나.
4. 남는 시간은 연산: 최신 자체 엔진을 `outputs/best.csv` 출발로 우선순위 퍼즐(최근 개선 신선도 높은 것, 큰 퍼즐)에 돌려 결과를 `outputs/own/<exp>.csv` 로 저장 → 다시 `bash scripts/daily.sh` (개선 시 즉시 제출).
5. `EXPERIMENTS.md` 한 줄 기록 (날짜 | exp | 변경점 | 로컬 점수/자체 이득 | LB | 메모), `HYPOTHESES.md` 판정 갱신.
6. 리포트 `outputs/daily/report-<TS>.md`: 현재 LB·순위, #1/금/은/동 컷과 마감 투영, 자체 이득(바닥 대비), 오늘 실험, 다음 할 일.
7. git commit (data/outputs 제외) & push.
