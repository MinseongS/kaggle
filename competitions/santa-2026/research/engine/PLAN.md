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
- 12-05 09시 E0 완료: `src/santa/bench.py` (setup/run). 고정 세트 `research/engine/bench_set.json` (recov 48퍼즐 갭 566 = 11/20 프론티어→12-05 바닥, redisc 48쌍 갭 62 = 풀 best+1..3→best, 라이선스 안전 출처만). 시작 프로그램은 `data/bench/` (git 제외, `bench.py setup` 으로 재생성 — 단 floor/pool 이 바뀌면 다른 세트가 나오므로 json 의 ref 를 기준으로 삼는다). 기록은 `research/engine/BENCH.md`.
- 12-05 A1 1차 (`research/engine/a1_pairs.py`): 공개 개선 쌍은 **국소 이동이 아니다**. near 쌍(825, 평균 −1.3)도 값 ~113개 중 제거 47.7/추가 46.4, 새 값의 피연산자 62%가 다른 새 값(사슬), 제거 역할 shared 65%/private 35% (기저 분포와 동일, 특정 위치 없음). ≤10값 변화 쌍은 6%(168/2664)이고 그중 다수가 **순수 knockout**(제거 k, 추가 0) 또는 7–10값 교체. → 함의: (1) 평탄(Δ0)/+1 이동을 싸게 많이 받아 표류해야 한다, (2) 집합 의미론의 정확 knockout 이 필수 (고정 유도 DAG 의 users==0 만으론 순수 knockout 쌍을 못 찾음).
- 12-05 walk v1 진단: 10s 에 반복 1–6만, 상태가 best+2~3 에서 맴돌고 개선 0.
- 12-05 vwalk v0 (`cpp/vwalk.cpp`): 집합 상태 + 값마다 집합 내 **모든** 유도 테이블(증분), Horn 폐포 knockout, 이동 ADD(helper z: z∘w=y, z 는 1-op 유도 가능, 추가값은 knockout 에서 보호)/DROP+수리(≤4 helper)/KICK, Metropolis(T 0.6→0.18, cap best+4), 새 best 마다 폐포 순서로 유도 선택 + list scheduler. 버그: 처음엔 추가한 z 가 knockout 에서 곧바로 지워져 항상 Δ0 → 보호로 수정. 첫 3퍼즐 10s: 0086 107→106, 0003 은 202 도달했으나 레지 스케줄 실패 69회.

- 12-05 벤치 기준선 (60s×2): walk v1 recov 2.7% (15/566), redisc 1.6% (1/62, 도달 1/48). vwalk v0 개발 벤치 10s×1: recov 1.1%, redisc 8.1% (도달 5/48). near-miss(`A·B±R`) 30% 혼합·threshold 모드는 10s 에서 더 나쁨 (인자로 남김, 기본 off). 공식 v0 60s×2: recov 1.6% (9/566, walk v1 2.7% 보다 낮음), redisc 8.9% (도달 6/48).
- 개발 루프: `bench.py run --bin bin/vwalk --secs 10 --seeds 1 --nolog` (80s wall). 공식 기록은 60s×2 (16분).

## 다음 단계 (E1 ≥30% by 12-08 — 현재 한 자릿수, 큰 격차)
1. 처리량: 지금 반복마다 `Set` 전체 복사(노드별 ders 벡터 할당) + knockout 이 비보호 값 전부에 폐포 1회씩. → (a) undo 로그로 복사 제거, (b) knockout 후보를 '이동으로 대안 유도가 생긴 값과 그 조상'으로 한정, (c) Thm5 비트셋 knockout. 목표 10배.
2. 상승 표류 제어: v0 는 cur 가 best+2~4 에 머문다. 온도 스케줄을 best 갱신 기준 재가열(restart from best)로 바꾸고, ADD 의 helper 선택을 "z 로 대안 유도가 생기는 값 수"가 큰 쪽으로 편향 (triwalk swap 의 '≥2 triple 참여' 조건을 점수화).
3. 레지스터: 0003 처럼 새 best 의 list scheduling 실패(69회). 스케줄 실패 상태를 계속 표류 출발점으로 쓰되, 후보 평가에 live 추정치(H4 교훈: 순서를 값과 함께)를 넣는 설계를 12-06 에 시작.
4. A1 다음: 순수 knockout 쌍(최소 34쌍)에서 v0 knockout 이 같은 값을 지우는지 확인 → 집합 knockout 정확성 테스트로 쓴다.
