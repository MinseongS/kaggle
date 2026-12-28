# 일일 진행 로그 (novartis-breastcancer)

## 2026-12-28 (Day 1 — 피벗 및 파이프라인 구축)
- `santa-2026` 완전 정리 및 Orca 스케줄 제거 완료.
- `novartis-breastcancer` 데이터 다운로드(9개 테이블) 및 심층 EDA 완료:
  - `train.csv` (`n=1,146`, 100% `STUDYTYPE=2`), `test.csv` (`STUDYTYPE=1 & 2`) 제로샷 시프트 구조 확인.
  - 최상위 단변량 종양학 신호 확인: `pmed_first_start_day` (C=0.6026), `pmed_last_end_day` (0.5900), `prad_last_end_day` (0.5894), `METALOC4` (0.5666), `vs_pp_mean` (0.4410), `AGEGROUP` (0.4464), `psur_last_day` (0.5530), `ecog_late_mean` (0.5428).
- 핵심 패키지(`metrics.py`, `cv.py`, `features.py`, `models.py`, `train_baseline.py`) 구축 및 `lifelines` 대비 Harrell C-index `<1e-12` 일치 검증.
- Day-1 4-모델 직교 베이스라인 (`H001`) 실행 (6.6초): `CV_reg=0.62933`, `CV_day56=0.62987`, `CV_no_qsecg=0.63575`, `CV_composite=0.63078`, `OOF=0.63283`.
- **핵심 발견**: 검증 시 ECG/QS 피처를 마스킹하면 트리 CV가 `+0.010` 급등 → 427개 피처 내 희소 코드/노이즈 과적합이 명확. 첫 자동화 사이클 P0 타깃은 `feature_pruning_stability` + `clinical_oncology_fe`.
- Kaggle 오프라인 코드 제출 커널 (`mins00/novartis-breast-cancer-baseline-v1`) 푸시 및 AGY 4단계 파이프라인 전환 완료.

## 2026-12-29 (Champion v2 돌파 — `CV_reg 0.6293 → 0.6485`, `OOF 0.6506`)
- Baseline v1 Public LB 채점 완료: **`0.70`** (`ref: 60618428`). 레지스트리 `CV_reg=0.6293` → Public LB `0.70`으로 `STUDYTYPE=1` 제로샷 전이가 약 `0.77` 수준임을 확인.
- **H002 (`feature_pruning_stability`)**: 263개 희소 코드 단독 `sparse_cox=0.5236` 확인, 희소 코드 및 노이즈성 ECG/QS 제거만으로 `CV_reg=0.63835` (`+0.00902`).
- **H003 (`clinical_oncology_fe`)**: `SURGERYRESIDIS` 98/99 결측 정제, DFI/TFI `log1p` 및 1년 이내 재발·치료간격 비율, 전이 패턴(`bone_only`, `liver_plus_multi`), 컴팩트 ECOG(4)·VS(5) 요약 (`p=97`)으로 `CV_reg=0.64550`, `OOF=0.64754` (단일 `cox_l2` 0.6080→0.6456).
- **H004 (`survival_objectives_alt`)**: 직접 Pairwise Harrell C-index Ranker (`pair_z=0.64627`), RankGauss Cox, XGBoost `survival:aft`, Bagged `ExtraTreesMartingale` 5-패러다임 7-모델 앙상블로 **Champion v2** 달성: `CV_reg=0.64852`, `CV_day56=0.64883`, `CV_nolong=0.64091`, `CV_composite=0.64862`, `OOF=0.65059`.
- 오프라인 Kaggle 커널 `mins00/novartis-breast-cancer-champion-v2` 푸시 및 제출 진행.
