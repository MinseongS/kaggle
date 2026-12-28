# novartis-breastcancer

https://www.kaggle.com/competitions/novartis-breastcancer

| 항목 | 값 |
|---|---|
| 유형 | Tabular Survival Analysis (9-table Longitudinal Clinical Data) |
| 평가지표 | Domain-Stratified Harrell's C-index = `0.5 * C(STUDYTYPE=1) + 0.5 * C(STUDYTYPE=2)` (높은 값 = 고위험/조기진행) |
| 마감 | 2027-03-18 23:59 UTC |
| 제출 형식 | Code Competition (오프라인 노트북, `enable_internet: false`, `/kaggle/working/submission.csv`) |
| 메달 지급 | 예 ($50,000 Featured, 솔로 참가) |
| 팀 수 (2026-12-28) | 4,562팀 (Public LB 0.74 = ~15위, 0.78 = ~10위, 0.84 = 1위; 소수점 2자리 반올림) |
| Best CV / LB | **Champion v2**: `CV_reg=0.64852±0.0231` / `CV_day56=0.64883` / `CV_composite=0.64862` (`OOF=0.65059`) / Baseline v1 LB `0.70` (v2 채점 중) |

## 핵심 구조 & 도메인 시프트
- `train.csv` (`n=1,146`, 606 진행 / 540 중도절단, Day ≥ 100 랜드마크)는 **100% `STUDYTYPE == 2` (관찰 레지스트리)**.
- 숨겨진 `test.csv`에는 **`STUDYTYPE == 1` (중재 임상시험)** 과 **`STUDYTYPE == 2` (관찰 레지스트리)** 가 모두 포함 → **최종 점수의 50%가 제로샷 도메인 전이(Zero-shot transfer)**.
- 로컬 검증은 고정 15-fold (5-fold × 3-repeat, `(PROGRESS, PROGRESSDAY 분위수)` 층화) + **시프트 스트레스 스위트** (`CV_day56`: Day≤56 절단, `CV_no_qsecg`: ECG/QS 마스킹)를 필수 게이트로 사용.
- Public LB는 소수점 2자리로 반올림되어 노이즈가 크므로 LB 추종 과적합을 엄격히 금지.

## 핵심 모듈
- `src/novartis/metrics.py` — 벡터화 Harrell's C-index (`lifelines`와 `<1e-12` 일치 검증 완료), Domain-Stratified C-index, `STUDYTYPE`별 순위 정규화, Nelson-Aalen 마팅게일 잔차.
- `src/novartis/cv.py` — 고정 15-fold 층화 생존 CV.
- `src/novartis/features.py` — 9개 테이블(메인 + ECOG, VS, ECG, QS1, QS2, PriorMED/RAD/SUR) 도메인 피처 빌더 (`max_day` 시프트 절단 지원).
- `src/novartis/models.py` — `PenalizedCoxPH` (정확한 Breslow L2 + 해석적 그래디언트), `XGBCoxModel`, `CatBoostCoxModel`, `LGBMartingaleModel`.
- `src/novartis/train_baseline.py` — 4-모델 직교 베이스라인 + 시프트 스트레스 벤치마크 (M4 Pro 6.6초).
- `kernels/baseline_v1/` — 오프라인 Kaggle 코드 제출 커널 (`mins00/novartis-breast-cancer-baseline-v1`).

## 현재 계획
1. **피처 노이즈 제거 & 안정성 선택 (`feature_pruning_stability`)**: Day-1 진단에서 ECG/QS 마스킹 시 트리 CV가 `+0.010` 급등함 → 427개 고차원 희소 노이즈를 정제해 신호 대 잡음비 극대화.
2. **종양학 임상 피처 엔지니어링 (`clinical_oncology_fe`)**: 무병생존기간(DFI), 선행치료 간격·진행사유, 내장/간 전이 상호작용, 악액질(체중감소)·ECOG 악화 속도.
3. **직교 생존 목적함수 확장 (`survival_objectives_alt`)**: XGBoost AFT, Pairwise Concordance Ranker, IPCW/Martingale ExtraTrees·RSF, 강정규화 Cox/Discrete-Hazard MLP.
4. **도메인 불변 학습 (`domain_shift_invariance`)**: 학습 시 Day-56 절단·모달리티 드롭아웃 증강으로 `STUDYTYPE=1` 제로샷 전이 강화.
