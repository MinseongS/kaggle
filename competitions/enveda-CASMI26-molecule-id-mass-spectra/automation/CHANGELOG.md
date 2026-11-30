# 메커니즘 변경 기록

날짜 | 무엇을 | 왜 (어떤 health 신호)
---|---|---
2026-11-05 | launchd → Orca 자동화 `ecee5fe1` (30 11,23 * * *), `casmi.daily health` 에 Orca 실행 기록 지표 | 사용자 지시: Orca 에서 모니터링 (이전 기록은 `~/kaggle-md-backup-20261114.tar.gz`)
2026-11-07 | DAILY 절대 규칙 "제출 정책" (최종 top-25 리스트 Δ, hypothesis/info/daily-min), `casmi.daily enqueue --purpose`, health CV↔LB·인증·실행 길이 지표 | 사용자 결정 A·B, health 🟥 CV↔LB
2026-11-13 | 도구 변경 없음. Orca 실행 기록 11-09~11-12 공백 = 맥 재부팅 추정, health '자동 실행' 🟥 가 정상 감지 | health 🟥 자동 실행
2026-11-14 | md 전면 정리: HYPOTHESES 재작성 (H1~H5 닫음), DIRECTIVES 현행 규칙 통합, DAILY·QUEUE 축소, research 00/02/05/06 삭제 (01 에 필수 사실 통합) | 사용자 지시 2026-11-14 (국소 조정은 가설 아님), 누적 노트 노이즈
2026-11-14 | 도구 변경 없음. health 🟨 자동 실행 = 11-14 11:30 실행 skipped_unavailable (맥 미가동 추정), 🟥 성과 = 자체 기반 가설 부재 → H6 등록 | health 🟥 성과
