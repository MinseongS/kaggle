# santa-2026 공용 지식 (Shared Knowledge Base)

> **규칙**: 이 문서에는 **2개 이상 퍼즐에서 실측 검증된 원리·공용 무기·확정 함정**만 기록한다 (≤80줄 유지).
> **전면 전환(2026-12-20 20:20)**: 120+ CPU-h 동안 0점이었던 "공개 해 곱셈 뼈대 고정 + `Δ ≤ 0` 국소 다듬기" 노선은 전면 폐기(`LOCKED`)되었다. 모든 탐색은 **① 순수 백지 다중목표 생성 연쇄** 또는 **② 곱셈(`{*,/}`) 허브 대규모 파괴(25~50%) + 슬랙 어닐링(`+1~+6` 언덕 넘기) + Thm5 녹아웃 붕괴**로만 수행한다.

## 1. 신규 주력 엔진 아키텍처 (`bin/genesis_ruin` & `scripts/genesis_cascade.py`)
기존 조각 무기들을 부품으로 흡수한 4단계 전면 재구축 파이프라인:
1. **백지 다중목표 기저 생성 (`bin/hcub_construct --multi-out K`)**: 외부 해를 전혀 읽지 않고 `(starts, targets, limit)` 만으로 `live <= 48` 을 보장하는 독립 다중 스케일 곱셈 뼈대 생성.
2. **다출력 선형 숲 기호 상쇄 & LLL 타깃 수목 압축 (`bin/linear_arborescence_lns`)**: 백지/파괴 시드의 `{+, -}` 다출력 패치워크와 `T_j = q·T_i ± r`·LLL 상쇄식을 단번에 압축 (백지 시드 기준 3초 만에 `−21 ~ −49줄` 실측 단축, `sched_fail = 0`).
3. **배수 체이닝 & 쌍선형 허브 히팅셋 압축 (`bin/quotient_cluster_lns`, `nfree+freed==0` 수정본)**: 연관 타깃 묶음과 중간 곱셈 부품을 공동 히팅셋으로 2차 압축.
4. **대규모 곱셈 허브 파괴·다기저 교차·슬랙 어닐링 (`bin/genesis_ruin`)**:
   - 곱셈(`{*,/}`) 허브 포함 25~50% 노드를 연결 성분 단위로 파괴 후 Tabu 격리(원래 골짜기 복귀 차단).
   - 백지 생성 기저(`scratch`)와 파괴 기저 간 집합 교차(`basinCrossover`) + `A*B ± R` 근사 곱셈 재성장.
   - `+1 ~ +6` 언덕 넘기(Metropolis Slack) 허용 후 64-way 비트 병렬 Thm5 Horn 녹아웃으로 잉여 허브 일괄 붕괴 + 320-try `guide_prog`/최소-live `<=48` 구출 스케줄러.

## 2. 2유형(`CORR` vs `HUBS`) 다중 목표 설계 지침 (Layer 2 / Layer 3 필수)
- **`CORR` (`correlated_targets`: 배수·차분 GCD 은닉 기저·LLL·3타깃 선형식·Horner 접두사)**:
  - 백지 생성 단계(Stage 1)부터 **타깃 간 선형/배수 스패닝 트리(`T_j = q·T_i ± r`, 은닉 기저 `D`)의 루트 타깃들만 곱셈 사다리로 합성**하고 나머지 연관 타깃은 루트에서 연쇄 유도하도록 구성기 자체를 고도화하거나, 곱셈 허브(`{*,/}`)와 `{+,-}` 층을 함께 부수고 공용 기저로 재건축한다.
- **`HUBS` (`independent_hubs`: 타깃 간 직접 연관 0인 50~60b 난수)**:
  - 소인수분해 절대 금지. **역방향 거듭제곱/제곱 사다리(`2^k, 3^k` 곱 앵커) 추적** 또는 **Hcub 누적 다중 목표 거리 감소(`Δ Σ dist`) 생성기**의 초기 품질을 높이고(현재 바닥의 `1.15~1.3x` → `1.0x` 이하 진입), 다기저 교차 + 슬랙 어닐링 폭을 키워 단일 basin(Planted Maze)을 탈출한다.

## 3. 영구 폐기·잠금 함정 (`automation/track_ledger.json` LOCKED — 재시도 절대 금지)
- **공개 해 곱셈 뼈대 고정 + `Δ ≤ 0` 국소 다듬기 전 계열**:
  - `vwalk-tr-local-tweaks` (79h 0점), `bilinear-quotient-cluster-lns` 단독 (15.5h 0점), `joint-near-factor-modulus-injection` 단독 (15.3h 0점), `multi-output-linear-arborescence-lns` 바닥 단독 (`e043`: 곱셈 앵커 고정 시 `{+,-}` 층은 이미 최적).
- **단일 타깃/분리형 구식 함정**: 단일 타깃 cone MITM(H3), 사후 레지스터 스케줄러(H4), 1-op 상수 toolkit(H2), 48소수 기저(H6), 위상 무시 1-op 커버(H7), 단일 타깃 탐욕 시드 v0(`naive-greedy-seed-s0`).
