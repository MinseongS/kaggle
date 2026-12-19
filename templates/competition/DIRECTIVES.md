# 사용자 지시 (__SLUG__)

- 원칙: 무료 자원 중심, 솔로 참가, CV 우선 (LB 과적합 금지), 모든 보고는 한국어.
- 자동화: Antigravity 4단계 파이프라인 (`scripts/agy_pipeline.py run --comp __SLUG__ --commit`).
  - Stage 1/3 (`gemini-4-carbon-high`): 자율 서킷 브레이커 — 동일 `family_id` 2회 연속 실패 시 자동 `LOCKED`, `REFINE_ONCE` 가설당 1회 상한.
  - Stage 2 (`gemini-4-neon-high`): 명세서 구현·검증·고정 예산 A/B 벤치 전용 (임의 튜닝 금지).
