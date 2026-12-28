# 사용자 지시 (novartis-breastcancer)

- **원칙**: 솔로 참가(팀 병합 제안 금지), M4 Pro 로컬 + Kaggle 무료 자원 중심, **CV + 시프트 스트레스 우선** (소수점 2자리 Public LB 과적합 절대 금지), 모든 보고·가설·실험 기록은 **한국어**.
- **승격 게이트**: 모든 후보는 고정 15-fold CV (`src/novartis/cv.py`)에서 `CV_reg`, `CV_day56`, `CV_no_qsecg`, `CV_composite (= 0.50*CV_reg + 0.30*CV_day56 + 0.20*CV_no_qsecg)` 4개 지표를 모두 산출해야 하며, `CV_composite` 개선 + `CV_reg` 비열화 시에만 승격.
- **소표본 누수 금지 (`n=1,146`)**: 결측 대치, 스케일러, 피처 선택, SVD, 마팅게일 잔차, 앙상블 가중치는 반드시 **훈련 폴드 내부에서만 fit**. 검증 폴드 early stopping 금지.
- **자동화**: Antigravity 4단계 파이프라인 (`scripts/agy_pipeline.py run --comp novartis-breastcancer --commit`, Orca 스케줄 09:00 / 21:00 KST).
  - Stage 1/3 (`gemini-4-carbon-high`): 자율 서킷 브레이커 — 동일 `family_id` 2회 연속 실패 시 자동 `LOCKED`, `REFINE_ONCE` 가설당 1회 상한.
  - Stage 2 (`gemini-4-neon-high`): 명세서 구현·검증·고정 예산 A/B 벤치 전용 (임의 튜닝·문서 수정 금지).
- **제출 규율**: 승격된 챔피언은 반드시 `kernels/` 오프라인 제출 스크립트로 패키징하고, 빈 서브테이블/결측 엣지케이스 테스트 후 Kaggle 제출.
