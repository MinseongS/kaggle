# 자체 엔진 vwalk 계획 (트랙 E) — 세션 사이 인계 문서

체크포인트: E0 하네스 ~12-05 | E1 회수율 ≥30% ~12-08 | E2 ≥60% ~12-12 (미달 시 사용자 보고)

## 설계 출처 (읽기만, 실행 안 함)
- goodpjw2008 triwalk (Apache-2.0): 값집합 상태, swap/rebuild/anneal, 후보별 순서 annealer. 요약: `research/02-...md` 2절.
- Ross Wade setwalk (CC0): Thm5 bit-parallel knockout, slack annealing.
- 재사용 자산: `cpp/core.h`(replay/검증), `cpp/walk.cpp`(walk v1, 단일 cone rebuild — 회수율 0% 기준선), `cpp/backbone*.cpp`.

## 우리 쪽 설계 원칙 (기각 가설에서)
- 순서·레지스터는 값과 함께 유지한다 (H4: 사후 스케줄 복구 불가). 후보 평가에서 증분 live 검사를 한다.
- 이득은 공유 뼈대에서 나온다 (구조 측정: 전용 cone 최적, 뼈대 54.7%) → 이동 단위는 여러 값을 묶어 교체하는 것.

## 진행
- (아직 없음)

## 다음 단계
1. E0: `src/santa/bench.py` — 회수율(11/20 프론티어 48퍼즐, 퍼즐당 60s × 시드 2)과 재발견률(history_changes 개선 쌍) 하네스. walk v1 로 0% 기준선을 재확인한다.
2. A1 을 병행해 개선 쌍에서 이동 유형을 뽑는다 → E1 이동 목록에 반영한다.
