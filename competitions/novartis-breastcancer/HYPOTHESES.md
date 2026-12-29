# 가설 백로그 (novartis-breastcancer)

| ID | family_id | 가설 요약 | 기대 효과 | 상태 |
|---|---|---|---|---|
| H001 | `baseline_v1` | 9-테이블 임상·종단 피처(427개) + 4개 직교 생존모델(`cox_l2`, `xgb_cox`, `cat_cox`, `lgb_mart`) 등가중 순위 블렌드 | 검증 가능한 Day-1 기준선 확립 | **PROMOTED** (`CV_reg=0.62933`, `Comp=0.63078`, **LB 0.70**) |
| H002 | `feature_pruning_stability` | 263개 희소 MedDRA/ATC 코드(`sparse_cox` 단독 0.5236) 및 레지스트리 노이즈성 ECG/QS 집계 제거 | 노이즈 과적합 제거 및 도메인 전이력 개선 | **PROMOTED** (`CV_reg=0.63835`, `+0.00902`) |
| H003 | `clinical_oncology_fe` | `SURGERYRESIDIS` 98/99 결측 정제, DFI/TFI log1p 및 재발 속도, 전이 패턴(`bone_only`, `liver_plus_multi`), 컴팩트 ECOG(4)·VS(5) 요약 (`p=97`) | `cox_l2` 0.6080→0.6456, 시프트 드롭 0.0000 | **PROMOTED** (`CV_reg=0.64550`, `OOF=0.64754`) |
| H004 | `survival_objectives_alt` | 직접 Pairwise Harrell C-index Ranker (`pair_z`/`pair_rg`), RankGauss Cox (`cox_rg`), XGBoost `survival:aft`, Bagged `ExtraTreesMartingale` 추가 (5패러다임 7-모델 앙상블) | 비례위험 가정 완화 + 배깅/모수 생존 다양성 확대 | **PROMOTED** (**Champion v2**: `CV_reg=0.64852`, `CV_d56=0.64883`, `Comp=0.64862`, `OOF=0.65059`) |
| H005 | `domain_shift_invariance` | 학습 시 Day≤56 시간 절단 뷰 + ECOG/VS 모달리티 드롭아웃 증강으로 `STUDYTYPE=1` 제로샷 전이 강화 | `CV_day56` 및 `CV_nolong` 추가 상승 | QUEUED (P0) |
| H006 | `clinical_missing_imputation` | 선행치료 미시행(`PriorMED/RAD/SUR` 결측 37~51%)의 중앙값 대치 왜곡 해소 — 반복-선형/이진화 구간 인코딩, 결측 지시자 상호작용, 비선형 스플라인 Cox | 선형 Cox·Pairwise Ranker 추가 `+0.003~0.006` | **PROMOTED** (`s20261229-h006-r1-split-route`: `CV_reg=0.65011`, `CV_d56=0.65024`, `CV_nolong=0.64201`, `Comp=0.65015` [`+0.00153`, 11/15승], `OOF=0.65162`; 무힌지 관측군 영평균·`ObservedRankGauss` + 선형4종[`v3_clean` `p=112`]/트리3종[`v2` `p=97`] 분리 라우팅으로 `pair_rg +0.00905`·`cox_rg +0.00411`·`pair_z +0.00155`·`cox_z +0.00108`·`et_mart +0.00060` 달성 및 단일 뷰 `diag_A=0.64955`/`diag_B=0.64910` 모두 상회; r0 하위 가정 중 ReLU 스플라인 힌지 31열과 트리 `v3` 일괄 투입은 기각·제거 완료, `train_champion.py` 통합 대기) |
| H007 | `deep_survival_and_rsf` | 강정규화 소형 신경망(Cox-MLP / Discrete-Time Logistic-Hazard with Cosine/WeightDecay/Dropout) + RandomSurvivalForest / IPCW-Ridge 추가 | 선형/트리와 상관계수 < 0.80인 신규 패러다임 확보 | QUEUED (P1) |
| H008 | `ensemble_and_calibration` | 폴드 내부 OOF 기반 심플렉스/Dirichlet 제약 가중치 및 로짓(z-score) vs 순위 결합 비교 | 등가중 대비 안정적 `CV_composite` 향상 | QUEUED (P2) |
