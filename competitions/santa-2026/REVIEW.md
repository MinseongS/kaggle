# 주간 점검 (사용자와 함께하는 Antigravity Carbon 대화 세션에서)

시점: 매주 일요일 21:00 자동 실행 뒤 (필요 시 수시). 사용자가 "santa 주간 점검"이라고 하면 아래 순서로 진행한다.
원칙: 파이프라인이 2회 연속 실패 트랙을 자율 잠금(`LOCKED`)하고 새 패러다임으로 넘어가도록 두고, 주간 점검에서는 큰 방향·잠금 해제·자원 배분을 교정한다.

## 1. 재료 읽기
`DIRECTIVES.md`, `automation/track_ledger.json`, `automation/farm_portfolio.json`, `HYPOTHESES.md`, `EXPERIMENTS.md`(지난 점검 이후), `research/RETRO.md`(지난 점검 이후), `outputs/weekly/summary-*.md` 최신, `outputs/pipeline/state_brief.md`.

## 2. 점검 질문
1. **결과**: 자체 이득(바닥 대비) 추이, 컷−바닥 갭(동/은/금/#1) 추이, `farm.py` CPU-h 당 수율.
2. **1등과의 격차 분해**: 격차가 어느 퍼즐 세그먼트(`regwall_peak47`, `planted_maze_L94_b1`, `fresh`, `high_target_limit_85pct`)에 집중되어 있고, 현재 `ACTIVE` 트랙이 그 세그먼트를 치는가?
3. **잠금 적정성**: `track_ledger.json` 의 `LOCKED` 계열 중 잘못 닫힌 것이 있나, 반대로 변형만 바꿔 잠금을 우회한 시도가 있나?
4. **파이프라인 건강**: Stage 1/2/3 토큰·소요시간 감사(`outputs/daily/report-*.md`), `farm.py` 생존·`bench_lock.py` 정상 일시정지, 제출 실패, 문서 불일치.
5. **규칙 준수**: 공개 해 국소 다듬기/파라미터 놀음 금지, 라이선스 안전(Apache/CC0).

## 3. 산출
- 사용자에게 한국어로 결론을 먼저 보고하고, 근거를 이어서 적는다. 바꿀 점은 승인 후 `DIRECTIVES.md` / `automation/pipeline.json` / `automation/track_ledger.json` 에 반영한다.
- `research/REVIEWS.md` 끝에 한 블록을 남긴다: 날짜 | 판정 | 가장 큰 격차 축 | 바꾼 것.