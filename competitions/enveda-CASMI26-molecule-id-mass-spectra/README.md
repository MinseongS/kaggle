# enveda-CASMI26-molecule-id-mass-spectra

https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra

| 항목 | 값 |
|---|---|
| 유형 | science (MS/MS → 분자 식별, 후보 검색 + ranking) |
| 평가지표 | MRR@25, 정답 기준은 tautomer 정규화 InChIKey14 |
| 마감 | 2026-12-14 (엔트리·병합 12/07) |
| 제출 형식 | 코드 대회, 9h, 인터넷 X. 5회/일, 최종 2개 |
| Public/Private | 33% (약 124~130 분자) / 67% |
| 메달 지급 | 예 |
| 팀 수 / 메달 컷 (11/14 public) | 5269팀 / 금 0.500, **은 0.488** (263위), 동 0.487 (1등 0.549) |
| Best CV / LB | LB **0.479** (공개 0.480 fork, exp014·exp019), 1460위 / 5269 (11/14). 은 컷까지 +0.009. 자체 가설 H1~H5 는 LB 이득 0, H6(이성질체 판별 모델) 진행 중. 9월 자체 파이프라인 CV 0.427 / LB 0.322 |

상태: 2026-11-30 포기 (회고: insights/postmortems/enveda-CASMI26-molecule-id-mass-spectra.md)

## 운영 문서
- `DIRECTIVES.md` (현행 규칙) → `DAILY.md` (자동 실행 절차) → `HYPOTHESES.md` (기각표 + 활성 가설) → `QUEUE.md` (실행 목록), 실험 기록은 `EXPERIMENTS.md`.
- 2026-11-14 지시: 가설은 공개본에 없는 새 기반이어야 한다 (공개 스택 위 국소 조정 금지).

## 공개 스택 요약 (인사이트 참고용, 몸체로 쓰지 않음)
- 공개 0.480 (`alexchilton/casmi26-lb-0-480-neural-ensemble`): 0.465 파이프라인(엔진 2개 + PubChem 1.06억 구조 채널 `S = z(FP) + 0.15·pop` + 게이트 승격 + RRF + ICEBERG/GLACIER 재정렬)을 base64 로 내장하고 public LB 로 튜닝한 후처리 층을 얹은 것. 최대 레버는 "얼마나 알려진 분자인가" prior.
- 공개 0.487: 0.480 위에 외부 측정 라이브러리 1위 승격 overlay (cos≥0.80, 피크≥4, 10ppm) 하나가 실질 레버. 질량 prior·학습형 isomer reranker 는 0 또는 음.
- 내장 노트북 해독본: `research/ref-notebooks/sota0480_decoded/`, `research/ref-notebooks/alex0487/`.
