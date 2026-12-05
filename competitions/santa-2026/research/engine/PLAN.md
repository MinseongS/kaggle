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

- 12-05 21시 vwalk v1 (`cpp/vwalk.cpp`, `bin/vwalk-v1`): **처리량 6–7배** — knockout 을 64후보 비트 병렬 배제 폐포(GM[i] bit j = "j 제거 시 i 생성 가능", 직전 폐포 ORD 위 최소 고정점; Thm5 아이디어)로, 매 이동 `Set` 전체 복사를 undo 저널(alive 플래그/ders 길이/ders 교체 기록)로 교체. 200값 퍼즐 4k→~25k 반복/s. 공식 60s×2: **recov 4.3% (24.5/566, v0 1.6%, walk v1 2.7%) / redisc 9.7% (도달 6/48)**. **그러나 개발 벤치 10s 결과는 v0 와 동일**(recov 1.1%, redisc 8.1%) → 병목은 처리량이 아니라 이웃 구조.
- 12-05 21시 진단 (recov 48, 10s 개발 루프, 수치는 시드 1 합계/566):
  - 시간 스케일: 10s 13 → 60s 22 (로그형). 집합 수준 이득(minCur)도 14/24 → 레지 스케줄 손실은 작음(1–2).
  - **갇힘**: 시작 집합 값의 85–87% 가 끝까지 그대로 (5s 와 60s 거의 같음). 수락 8.6만 회인데 교체 12–15%. 공개 near 쌍은 ~40% 교체.
  - 시도(전부 대조군 13 이하, 인자로 남기고 기본 off): Rebuild(정확 1-new + 가법 2-new, rb 20%/40%) 12/5 · tabu(재추가 금지 20/200/2000 수락) 9/10/8, 교체율 불변 · 온도 0.3/1.2/2.0 9/14/10 · KICK 값 보호 3/10/30 10/12/11 · 모든 추가값 slack 보호 + cap 도달 시 best 재시작: 교체율 70–76% 로 오르나 이득 0–1.
  - 해석: 공유 뼈대 값(사용처 여러 개)을 바꾸려면 여러 사용처의 대안 유도가 동시에 있어야 하는데, 매 이동 전체 knockout 이 아직 쓸모없는 보조값을 즉시 지운다. 그렇다고 보조값을 무차별 보호하면 집합이 cap 에 붙어 압축이 안 된다 → **'어떤 보조값을 쌓을지'를 고르는 구조(특정 뼈대 값 v 를 겨냥해 v 의 모든 사용처에 대안을 만드는 묶음 이동)** 가 필요.
- 벤치 보정 의문: recov 갭 566 은 공개가 11/20→12/05 동안 대규모 팜(수백 코어·수일)으로 얻은 것이다. 퍼즐당 2 CPU-분으로 30% 회수는 공개 수율(수렴 프론티어 ~0.5 instr/CPU-h, 11/20 프론티어에서도 수 instr/CPU-h 추정)과 맞지 않을 수 있다. 12-08 체크포인트 판단 때 사용자에게 보고한다(기준 변경은 하지 않음).

## 다음 단계 (E1 ≥30% by 12-08 — 현재 4.3%, 큰 격차)
1. **겨냥 대체 이동 (TARGETED-REPLACE)**: 뼈대 값 v(사용처 k≥2)를 고르고, v 를 쓰는 각 사용처 y 에 대해 v 없이 유도하는 1-new helper 를 P1 표에서 정확 열거(Rebuild 의 `buildP1` 재사용) → 모든 사용처를 덮는 helper 집합 H 를 최소 커버로 고른 뒤 v 제거 + knockout. 순이득 = 1 + (v 와 함께 지워진 값) − |H|. 평탄(Δ0)도 수락 → 교체율 상승 기대. 갇힘 지표(kept)와 이득을 같이 본다.
2. 위가 교체율을 올리면서 이득을 못 내면: 사슬형 새 값(공개 A1: 새 값 피연산자 62% 가 다른 새 값) — helper 가 다른 helper 로부터 유도되는 2단 helper 를 허용.
3. 레지스터: best 갱신 시 schedule 실패는 아직 작음(수 개). 1·2 후 다시 본다.
4. A1 정확성 테스트(순수 knockout 쌍)는 보류.
- 개발 루프: 점수는 `bench.py run --nolog --secs 10 --seeds 1`. stderr 지표(kept 교체율, minCur, schedFail)는 `uv run python scripts/bench_input.py recov 48 > /tmp/x.txt; scripts/par.sh bin/vwalk 10 1 /tmp/x.txt OUT [args]` 후 `OUT.err` 집계.
