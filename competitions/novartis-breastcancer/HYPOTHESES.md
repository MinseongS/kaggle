# 가설 백로그 (novartis-breastcancer)

| ID | family_id | 가설 요약 | 기대 효과 | 상태 |
|---|---|---|---|---|
| H001 | `baseline_v1` | 9-테이블 임상·종단 피처(427개) + 4개 직교 생존모델(`cox_l2`, `xgb_cox`, `cat_cox`, `lgb_mart`) 등가중 순위 블렌드 + `STUDYTYPE`별 순위 정규화 | 검증 가능한 Day-1 기준선 및 시프트 스트레스 게이트 확립 | **PROMOTED** (`CV_reg=0.62933`, `Comp=0.63078`, `OOF=0.63283`) |
| H002 | `feature_pruning_stability` | Day-1 진단에서 ECG/QS 마스킹 시 트리 CV가 +0.010 급등(427개 피처 중 희소 코드/노이즈 과적합). 폴드 내부 분산·결측·안정성 선택 + 희소 코드(`MHHLG/CMATC/SAEHLG`) 압축·제거로 신호 대 잡음비 개선 | `CV_reg` +0.010~0.020, `CV_composite` 동반 상승 및 `cox_l2` 대폭 개선 | QUEUED (P0) |
| H003 | `clinical_oncology_fe` | 최상위 단변량 신호(`pmed_first_start_day` C=0.603, `prad_last_end_day` C=0.589, `METALOC4` C=0.567) 기반 종양학 피처: DFI·치료간격 비율, 내장/다발 전이 상호작용, 내분비 내성 지수, 체중/혈압/ECOG 속도 | 임상 도메인 전이력(`STUDYTYPE=1`)과 `CV_composite` 동시 개선 | QUEUED (P0) |
| H004 | `survival_objectives_alt` | Cox PH 외 직교 생존 목적함수 추가: XGBoost `survival:aft`, 직접 Pairwise C-index Ranker(부드러운 쌍대 로지스틱 손실), ExtraTrees/RSF 마팅게일 회귀, 강정규화 Cox-MLP | 앙상블 다양성 확대 (상관계수 < 0.80) 및 꼬리 위험 보정 | QUEUED (P1) |
| H005 | `domain_shift_invariance` | 학습 시 Day≤56 시간 절단 뷰 + 모달리티(ECG/QS) 랜덤 드롭아웃 증강으로 레지스트리 방문 패턴 의존성 제거 | `CV_day56`·`CV_no_qsecg` 및 실제 `STUDYTYPE=1` 제로샷 성능 강화 | QUEUED (P1) |
| H006 | `ensemble_and_calibration` | 폴드 내부 OOF 기반 비음수·심플렉스 제약 앙상블 가중치 및 순위 vs 로짓(z-score) 결합 비교 | 등가중 대비 안정적 `CV_composite` 향상 | QUEUED (P2) |
