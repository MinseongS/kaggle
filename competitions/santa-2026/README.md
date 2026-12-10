# santa-2026

https://www.kaggle.com/competitions/santa-2026

| 항목 | 값 |
|---|---|
| 유형 | agent-sim (조합 최적화: 다중 타깃 산술 직선 프로그램 최소화) |
| 평가지표 | 1,000 퍼즐 프로그램 명령 수 합계 (낮을수록 좋음). **public/private 분리 없음** → 로컬 `src/santa/verify.py` 점수 = LB |
| 마감 | 2027-01-28 23:59 UTC (Featured, $50k, 메달 지급) |
| 제출 형식 | 파일 제출 CSV (`id`, `program` JSON). 48 레지, ≤4096 instr, 셀 ≤128 KiB, 하나라도 무효면 전체 거부 |
| 라이선스 | 수상 시 제출물·생성 코드 CC BY 4.0 / Apache 2.0. 바닥 머지는 Apache/CC0 출처만 사용 |
| 팀 수 / 메달 컷 (11-30) | 3,759팀 / #1 123,400, 금(~#17) 124,521, 은(~#187) 125,282, 동(~#375) 125,289 |
| 바닥 (공개 머지, Apache/CC0) | **125,288** (`outputs/floor_apache.csv`, `src/santa/merge.py`) |
| Best 자체 / LB | 자체 이득 0 / LB 125,145 (1,753위/5,333, 12-10 15:44 UTC 기준) — 124,816 제출 반영 대기 (12-11) |

## 목표
1위. 리더 123,400 (실제 최고는 숨김, padding 제출) → 바닥 대비 −3.1% 이상 필요.

## 운영 문서
`DIRECTIVES.md` (사용자 지시) → `HYPOTHESES.md` (가설·판정) → `EXPERIMENTS.md` (기록). 조사: `research/01-history-and-prior-art.md`, `research/02-public-notebooks-and-discussions.md`.

## 공개 쪽 요약 (몸체로 쓰지 않음, 바닥·벤치마크용)
- 125,28x 플래토 = 공개 프로그램 퍼즐별 최소 머지. 엔진 계보: Tony Li 역방향 beam → 값-DAG LNS → 값-집합 annealing (triwalk/setwalk) + 대량 CPU.
- 프론티어 구조: 퍼즐당 첫 타깃 전 toolkit ~27 instr, 이후 타깃당 ~4. 212 퍼즐이 48 레지 꽉 참.
- 공개적으로 0 이었던 것: peephole, ≤5 MITM 단일 타깃 재구성, CP-SAT 재결합, e-graph, GPU walk, 새 constructor 를 짧게 walk.
