# santa-2026 공용 지식 (Shared Knowledge Base)

> **규칙**: 이 문서에는 **2개 이상 퍼즐에서 실측 검증된 원리·공용 무기·확정 함정**만 기록한다 (≤80줄 유지).
> 특정 1퍼즐에만 통하는 특수 조합은 `outputs/own/puzzle-<id>.csv` 와 `outputs/puzzles/<id>/note.md` 에만 남기고 여기 쓰지 않는다.

## 1. 검증된 공용 무기 (Toolbox — `automation/toolbox.json`, Layer 1 0토큰 자동 적용)
- **`vwalk-v3` (TRDEEP)**: `fresh` 퍼즐 대상 짧은 스윕 베이스라인(공식 60s×2 recov 14.2%). 단, 이미 수렴된 퍼즐에서는 추가 이득 극소.
- *(Layer 3 Carbon Judge 가 `PROMOTE_SHARED` 판정한 신규 무기만 여기에 자동 추가된다.)*

## 1b. 최우선 탐색 후보 아이디어 (사용자 지시 2026-12-20, 미검증 — Layer 1 신호 태그 기반 매칭)
- **`backward-anchor-pursuit`**: 빠른 거듭제곱/제곱 사다리(10~15줄)의 곱 조합을 앵커로 두고 27개 목표에서 거꾸로 `T = anchor ± r` 역추적하며 공통 앵커·잔차를 공유 (구성 중 `live <= 48`).
- **`joint-near-factorization`** (`smooth`, `shared_cluster`): 단순 소수 48개(H6) 대신, 여러 목표에 메모장 쉬운 수 `±c` 를 적용해 **≥2~4개 목표가 공유하는 중간 크기 합성수 인수 `D`** 를 찾아 공용 뼈대로 활용.
- **`lll-relation-exploit`** (`lll_hit`): LLL 격자 축소로 발견된 작은 계수 선형 관계(`Σ cᵢTᵢ ≈ 0`)를 이용해 앞선 목표들로 다음 목표를 2~3줄 만에 유도.
- **`shared-horner-base`** (`horner_prefix`): 공용 큰 진법 `B` 위에서 상위 접두사(`d_hi·B + d_mid`)가 겹치는 목표들을 묶어 계산 공유.
- **`target-chain-jump`** (`target_chain`): 이미 만든 목표 `Tᵢ` 를 18자리 발판 삼아 차분 `Tⱼ − Tᵢ` / `q·Tᵢ ± r` 로 징검다리 점프.
- **`div-overshoot-anchor`** (`div_room`): 상한 여유가 2배 이상인 문제에서 `k·T = A×B` 를 먼저 만든 뒤 `÷ k` 로 앵커 밀도 3~5배 확장.
- **`reg-cluster-lns`** (`long_lifespan`, `regwall`): 허브 수명(`last_read − def`)이 과도하게 긴 48칸 벽 문제에서 공유 목표를 인접 클러스터로 재배치해 메모장 해방.

## 2. 검증된 문제 구조 인사이트 (퍼즐 해부 시 기준)
- **비용 구조**: 타깃 자체 21.5%(고정) / 타깃 1개 전용 끝단(private cone) 23.8%(깊이 5까지 이미 최적, H3) / **2개 이상 타깃이 공유하는 뼈대 54.7%** → 이득은 반드시 공유 뼈대 또는 48레지스터 벽에서 나와야 한다.
- **잔차 신호 (`gap.csv`)**: 비용 모델 잔차(`L - L_hat`)가 큰 퍼즐일수록 이후 감소 폭이 큼(Spearman 0.53, 상위 10% −10.4% vs 하위 −4.1%).
- **신선 퍼즐 (`fresh == 1`)**: 공개 바닥에서 방금 내려간 퍼즐은 직후 추가 하강 수율이 높음.
- **메모장 48칸 벽 (`regwall`, 248퍼즐)**: `regpeak >= 47` 인 퍼즐은 값집합과 순서를 분리하면 복구 불가(H4). 반드시 순서·덮어쓰기·재계산을 함께 탐색해야 한다.
- **상한 턱걸이 (`high_ratio`, 209퍼즐)**: `max(target)/value_limit >= 0.85` 는 overshoot 곱셈 불가 → 나눗셈/차분 경로 필수.
- **Planted Maze (`maze`, 424퍼즐)**: `L >= 94` & 단일 basin 퍼즐은 기존 공개 계보가 지역 최솟값(1.4~2×)에 갇혀 있을 가능성 높음 → 다른 출발 기저 또는 대규모 다중값 재합성 필요.

## 3. 확정 함정 (반복 금지 — `automation/track_ledger.json` LOCKED)
- `vwalk` TR 미세 변형 (선택·P1캐시·깊이2 예산·TR연쇄: e027–e040 전부 0).
- 단일 타깃 전용 cone MITM (≤5 깊이, H3: 0/546).
- 사후 레지스터 스케줄러 (값집합과 순서 분리, H4: 0/10).
- 1-op 타깃 연결 상수 toolkit 최적화 (H2: 996/1000 퍼즐에 ≥3 타깃 연결 상수 0개).
- 소수 기저 생성기 역공학 (H6: 하한 35.7k > 프론티어 33.2k).
- 1-op 비순환 뼈대 커버 (H7: 층 재정렬 없이 축소 시 100% 순환).
- naive greedy v0 시드 (`bin/solver`, h5m0: 바닥 1.3–10× → 48레지 벽 정체).
