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
