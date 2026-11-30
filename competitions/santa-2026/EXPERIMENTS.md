# Experiments

| date | exp | change | CV | LB | note |
|---|---|---|---|---|---|
| 2026-12-01 | e000 | 공개 머지 바닥 (Apache/CC0 출처만) | 125,288 | — | `outputs/floor_apache.csv`. 자체 기여 0, 바닥 |
| 2026-12-01 | e001 | 자체 greedy constructor v0 (practice) | 282,160 (practice) | — | 타깃당 25–75. 대부분 fallback. 구성기 단독 노선 부적합 |
| 2026-12-01 | e002 | 자체 walk v1 (cone rebuild c≤3, helper, 평탄 이동) on 11/20 프론티어 48퍼즐×10s | 이득 0 | — | 샘플에서는 2,341→1,504 정상. 프론티어류 국소최적 탈출 못 함 → H1 |
| 2026-12-01 | e003 | constructor v0 + 혼합진법 재귀 fallback (`t=a·q±r`), practice | 76,786 (practice) | — | multiplicative 4.49 / shared 6.41 / mixed 8.70 / independent 38.7 per target. independent 는 큰 시작값에서 fallback 실패 → H2/H5 재료 |
| 2026-12-01 | s001 | e000 바닥 제출 (공개 머지 Apache/CC0) | 125,288 | 125,288 (392위/3,766) | 로컬=LB 일치 확인. 자체 기여 0 |
