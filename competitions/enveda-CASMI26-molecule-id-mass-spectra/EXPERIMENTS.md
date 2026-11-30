# Experiments

| date | exp | change | CV | LB | note |
|---|---|---|---|---|---|
| 2026-09-28 | exp000 | prvsiyan 0.335 설정 포팅, 4채널 + HistGBM, fold 안 ranker 재학습 | np 가중 0.406 / e180 0.565 | — | 9월 자체 파이프라인 기준점. |
| 2026-09-28 | exp000-noFP | exp000 에서 FPNet 피처 0 | np 0.394 / e180 0.532 | — | FPNet 기여 np +0.028, e180 은 FP 없이도 쉬움(판단 기준 부적합). |
| 2026-09-28 | exp000-ref | 같은 피처에 rank_train.npz ranker | np 0.437 | — | rank_train 은 np-examples 로 학습된 누수, CV 에 쓰면 안 됨. |
| 2026-09-29 | exp000-sub | exp000 Kaggle 제출 (rank_train ranker) | 0.406 | **0.329** | 원본 0.328~0.335 재현. |
| 2026-09-29 | exp001-sub | ranker 를 누수 없는 CV rows 로 재학습 | — | **0.333** | 노이즈 수준 차이. |
| 2026-09-29 | exp002-fph1 | FPNet 누수 없이 재학습 (holdout_v1 1000 key 제거, T4 약 205분×2) | np 0.410 / e180 0.565 | — | exp000 대비 +0.004, ranker 노이즈 약 0.01. |
| 2026-09-29 | exp002-fph1-noFP | 같은 피처, FP 0 | np 0.391 | — | exp002 참고용. |
| 2026-09-29 | cvx-base | `casmi.cvx run --exp base` (exp000 feats 재사용) | 0.4058 | — | 이하 Δ 의 기준 (fold std 0.008). |
| 2026-09-29 | exp002 | + prior 30열 HGB | 0.4138 (+0.008, se 0.005) | — | is_coco 는 누수라 제외. |
| 2026-09-29 | exp009 | desc 15열만 HGB | +0.0038 (se 0.0045) | — | 창-상대·분자식 열이 이득의 원천. |
| 2026-09-29 | exp003 | + 창 내 gap/softmax | −0.0013 | — | 효과 없음 (기존 rank/z 와 중복). |
| 2026-09-29 | exp004 | + FPNet family 별 f·z 블록 | +0.0058 (se 0.0054) | — | family 분리만 새 정보. |
| 2026-09-29 | exp005 | + MetFrag-lite v2 | +0.0003 | — | 효과 없음 (기존 fr 과 상관 0.99). |
| 2026-09-29 | exp006 | prior + fpblock HGB | +0.0076 | — | 합쳐도 가산 안 됨. |
| 2026-09-29 | exp007 | LightGBM LambdaRank 31열 | +0.0056 | — | HGB 대비 10배 빠름, fold 분할 노이즈 ±0.002. |
| 2026-09-29 | exp008 | LambdaRank + prior + fpblock | +0.0090 | — | LambdaRank 기준 추가 피처 이득 ≈0. |
| 2026-09-29 | exp011 | HGB + LambdaRank blend, prior + fpblock | **0.4164 (+0.0107)** | — | 9월 CV 최고. |
| 2026-09-29 | exp003-sub | exp000 + FPNet h1 가중치 | 0.410 | **0.318** | exp000 대비 −0.011. |
| 2026-09-30 | rr-v2-eval | holdout_v1 1000분자 rows, ranker 비교 | np blend31 0.427 | — | 누수 없는 ranker 는 np 에서 rank_train 보다 약함. |
| 2026-10-01 | rr-v2-npw | np 행 가중 3/9 | −0.005 | — | 가설 기각: np 가중은 np 를 낮춤. |
| 2026-10-01 | exp013-sub | ranker v2 blend31 + h1 FPNet (누수 없음) | np 0.427 | **0.322** | 누수 없는 자체 최선, LB 는 exp000 보다 낮음. |
| 2026-10-01 | sim-iceberg | ICEBERG (MSG 가중치) top-60 재정렬, 중간 결과 | np +0.012, MSG 미학습 +0.001 | — | 이득은 ICEBERG 학습 분자에서만. |
| 2026-10-01 | sim-iceberg-full | 위 6 shard 전부 (413분자) | np +0.021, MSG 미학습 +0.001 | — | 결론 동일, 제출 보류. |
| 2026-10-01 | LB 패턴 | rank_train 을 버린 제출 3개 모두 exp000 보다 낮음 | — | — | 누수 없는 rows 로 학습한 ranker 가 test 에 덜 맞을 가능성. |
| 2026-11-04 | exp014-sota0480 | 공개 0.480 노트북 fork (`kernels/sota0480`, 공개 scorer 단독) | — | **0.479** | 현재 기준점. |
| 2026-11-04 | panel-stack | panel 250분자 PubChem 채널 replay, 손 규칙 vs LambdaRank | prior 만으로 0.97 | — | panel 은 유명 NP 편향이라 판별력 없음. |
| 2026-11-05 | prior-oof-ext | (외부 결과) fold0 hold-out `z + λ·pop` 그리드 | NP 정답 λ0.15 +0.075 | — | 공개 λ=0.15 는 NP 정답에 대체로 맞음. |
| 2026-11-05 | sim2-gen | 종류② 시뮬레이션 커널 `mins00/casmi26-sim2-gen` (2000분자) | — | — | sim2 데이터 생성. |
| 2026-11-06 | sim2-eval | sim2 1619분자 PubChem 채널 단독 MRR | λ0.2 +0.014~+0.027 | — | 채널 단독 지표, 최종 리스트 아님. |
| 2026-11-06 | exp015 | 공개 fork 에서 PubChem 채널 정렬 λ 0.20 (`kernels/poplam20`) | 채널 +0.014~+0.027 | **0.475** | 기각: 채널 지표가 LB 로 전이 안 됨. |
| 2026-11-06 | sim2-grid | sim2 (λ, 동의어, NP) 그리드 nested | +0.022~+0.042 | — | exp016 근거. |
| 2026-11-06 | exp016 | exp015 + 동의어·NP 보너스 (`kernels/poplam20b`) | 채널 +0.022~+0.039 | **0.473** | 기각: exp015 와 같은 이유. |
| 2026-11-06 | sim2-rank | sim2 LambdaRank 로 채널 대체 | 전체 +0.08, npx −0.025~−0.07 | — | npx 악화로 기각. |
| 2026-11-07 | sim2-testmass | test 질량 범위 서브셋 재측정 | λ0.2 +0.028 | — | 질량 분포는 LB 하락 원인 아님. |
| 2026-11-07 | h1-outdiff | exp014/015/016 commit 출력 비교 | — | — | smoke 12분자뿐이라 판정 불가. |
| 2026-11-07 | exp017 | exp014 재제출 | — | **0.479** | [info] 같은 커널 rerun 노이즈 ≈ 0 확인. |
| 2026-11-07 | h3-smoke | `casmi.adduct_profile` smoke (400 그룹) | e180 +0.106~+0.145 vs 무작위 | — | [H3] 유망, 전체 실행으로. |
| 2026-11-07 | h3-full | adduct 프로파일 전체 실행 | npx +0.115 vs 무작위 | — | [H3] (a) 통과. |
| 2026-11-08 | h3-b | FP 단독 기준선 + 프로파일 loglik | npx top-1 +2.85%p | — | [H3] (b) 경계. |
| 2026-11-08 | h3-pub | 공개 채널 규칙 기준선 + 프로파일 | npx top-1 +1.6%p (CI −0.8~+4.1) | — | [H3] 미달, prior 와 정보 중복. |
| 2026-11-08 | sim2v2 | 공개 V17 PubChem 채널 정확 재현 커널 `mins00/casmi26-sim2v2` (2000분자) | — | — | FL-replay 입력 데이터. |
| 2026-11-08 | exp018 | exp014 재제출 | — | **0.479** | [daily-min] rerun 노이즈 2번째 표본. |
| 2026-11-08 | flreplay-ab | `casmi.fl_replay_ab` 최종 리스트 단위 재생 1차 | exp015/016 예측 +0.000~+0.002 | — | [H1] 채널 정렬 변경은 최종 리스트에서 ≈0, 맞음. |
| 2026-11-08 | h2-gate-scan | 승격 게이트 S>τ & pop≥p 스캔 | G2 npx B-MRR +0.22 | — | [H2] 방향은 맞으나 근사. |
| 2026-11-09 | h2-panel-cost | `casmi.h2_panel_cost` panel 공개 z 재생 | G1/G2 오승격 증가 0 | — | [H1] aggressive −0.013 재현, z 스케일 이전 가능. |
| 2026-11-09 | flreplay-v2 | FL-replay A 시나리오 버그 수정, const 스케일 채택 | G2 all +0.002~+0.010 | — | [H1] 근사 도구로 채택. |
| 2026-11-09 | exp019 | H2 G2 게이트 (`kernels/h2g2`, S_TAU 6.0→5.0) | 예측 all +0.002~+0.010 | **0.479** | [hypothesis] Δ 0, 효과 없음. |
| 2026-11-13 | h4-arbiter-v1 | `casmi.h4_arbiter` 채널 top-3 교체 판정기 | spectral 정밀도 0.45~0.62 | — | [H4] 미달 (기준 0.65). |
| 2026-11-13 | h5-extlib | `casmi.h5_extlib` 외부 측정 라이브러리 1위 승격 재생 | 수록 시 정밀도 0.925, 오발화 11% | — | [H5] 이득은 test 수록률에 좌우. |
| 2026-11-13 | exp020 | exp019 재제출 (`mins00/casmi26-h2g2` v1) | — | **0.479** | [daily-min] 오늘(UTC) 0회 → 현재 best 1회. |
| 2026-11-13 | h5-panel-final | `casmi.h5_panel_final` G2 최종 리스트 위 overlay | f0.3 −0.006 / f0.7 +0.037 | — | [H5] f_in 의존, 제출 근거 아님. |
| 2026-11-14 | exp021 | exp014 재제출 (`mins00/casmi26-sota0480` v1) | — | 대기 | [daily-min] 오늘(UTC) 0회 → 현재 best 1회 (최종 후보 exp014 재채점 변동 확인 겸). |
| 2026-11-14 | h6-isodata | `casmi.h6_isodata` timsTOF 이성질체 학습셋 (sim2v2 분자식 1659개 차단, 분자식 단위 90/10) | sim2v2 oracle 분자식 내 MRR 0.723 (base 0.500) | — | [H6 M1] 학습 82.6만/val 9.1만 스펙트럼, 구조당 이성질체 중앙 29개, np-examples 는 전부 차단됨. |
