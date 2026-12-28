# 실험 기록 (novartis-breastcancer)

> 고정 검증: 15-fold (5×3 Stratified by `PROGRESS` × `PROGRESSDAY` quartile). `CV_composite = 0.50*CV_reg + 0.30*CV_day56 + 0.20*CV_no_qsecg`.

| 날짜 | ID | family_id | 모델/변경 요약 | CV_reg | CV_day56 | CV_no_qsecg | CV_composite | OOF_reg | 판정 | 비고 |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| 2026-12-28 | H001a | `baseline_v1` | `cox_l2` (Breslow L2=0.25, 427 feat) | 0.60800 | 0.60994 | 0.61062 | 0.60910 | 0.61260 | BASE | 0.21s, 트리와 상관계수 0.65~0.69 |
| 2026-12-28 | H001b | `baseline_v1` | `xgb_cox` (depth=2, mcw=20, 427 feat) | 0.61829 | 0.62034 | 0.62899 | 0.62104 | 0.62260 | BASE | ECG/QS 마스킹 시 +0.01070 상승 발견! |
| 2026-12-28 | H001c | `baseline_v1` | `cat_cox` (depth=3, l2=15, 427 feat) | 0.62578 | 0.62321 | 0.62872 | 0.62560 | 0.63016 | BASE | 단일 최고 모델 (2.72s) |
| 2026-12-28 | H001d | `baseline_v1` | `lgb_mart` (Huber on NA martingale) | 0.61821 | 0.61845 | 0.62753 | 0.62015 | 0.62174 | BASE | 마스킹 시 +0.00932 상승 |
| 2026-12-28 | H001 | `baseline_v1` | 4-모델 등가중 순위 블렌드 (`blend_eq`) | **0.62933** | **0.62987** | **0.63575** | **0.63078** | **0.63283** | **PROMOTED** | Day-1 기준선, **Public LB = 0.70** (`ref: 60618428`) |
| 2026-12-29 | H002 | `feature_pruning_stability` | 263개 희소 코드 + ECG/QS 노이즈 제거 (`p=116` / `p=68`) | 0.63835 | 0.63835 | 0.63835 | 0.63835 | — | **PROMOTED** | `sparse_cox` 단독 0.5236 확인; 희소/ECG/QS 제거로 `+0.0090` 상승 |
| 2026-12-29 | H003 | `clinical_oncology_fe` | 종양학 타임라인(log1p DFI/TFI/재발속도, `SURGERYRESIDIS` 98/99 정제) + 컴팩트 ECOG(4)·VS(5) (`p=97`) | 0.64550 | 0.64551 | 0.64550 | 0.64550 | 0.64754 | **PROMOTED** | 단일 `cox_l2` 0.6080→0.6456 (`+0.0376` 급등), 시프트 드롭 0.0000 |
| 2026-12-29 | H004 | `survival_objectives_alt` | **Champion v2**: `features_v2(p=97)` + 5패러다임 7-모델 (`cox_z`, `cox_rg`, `pair_z`, `pair_rg`, `xgb_cox`, `xgb_aft`, `et_mart`) | **0.64852** | **0.64883** | **0.64852** | **0.64862** | **0.65059** | **PROMOTED** | `CV_reg +0.01919`, `Comp +0.01784`, `CV_nolong=0.64091`; Kaggle 커널 v2 배포 |
