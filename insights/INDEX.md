# 인사이트 인덱스 (큐레이터가 관리)

- 마지막 처리: 2026-11-09 (inbox 2026-11-09 줄까지 포함)
- 다음 ID: I-17
- 대회 → 유형: enveda-CASMI26-molecule-id-mass-spectra=science, name-that-llm=nlp-llm, google-verifiable-quantum-circuit-compilation=agent-sim, arc-prize-2026-arc-agi-2=agent-sim

## 공통화 후보 (운영 메커니즘 중복)
- healthcheck(자동화 루프 점검): name-that-llm `src/health.py`, VQCC `scripts/healthcheck.py`, CASMI `src/casmi/daily.py health` — 3개 대회 (2026-11-09)
- UTC 하루 제출 수 집계 + "그날 0회면 하루 끝 실행이 1회 제출" 규칙: 위 3개 대회 모두 각자 구현 (CASMI `daily-min`, VQCC `harvest.py`, name-that-llm health 플래그) (2026-11-09)
- 제출 LB 결과를 EXPERIMENTS.md 에 자동 기입: CASMI `update_experiments`, VQCC healthcheck '(대기)' 채우기 (2026-11-09)
- Claude 인증/토큰 만료 점검: 위 3개 대회 health 스크립트에 각각 있음 (2026-11-09)
- → `libs/kkit/` 로 올릴지 사람이 결정

## 사람 할 일
- arc-prize-2026-arc-agi-2 마감(2026-11-02) 경과: `postmortems/arc-prize-2026-arc-agi-2.md` 회고 작성, 상위 솔루션 `solutions/` 요약 (2026-11-09)

## 변경 기록
- 2026-11-09 (첫 정기 실행): inbox new 10줄 + ARC EXPERIMENTS 후보 2개를 입장 테스트. 추가: I-15(salt 확률 채점에서 LB 확인 요소 기본값), I-16(공개 최고해 교란-복원 보정 먼저) → agent-sim 후보. 탈락(기본 행동과 같음): 같은 커널 재제출로 노이즈 측정/재제출 불요(CASMI·NTL), 다단계 파이프라인 최종 지표 판정, 연속해 양자화 후 비교, UTC 하루 경계 확인, 스택 대조군 비교, 출처 크기 교란 분리, 약한 라벨 재가중 싸게 먼저, (ARC) TTT run 간 비교 금지·paired 비교, 누수된 검증셋 튜닝 규칙 보류. 승격·강등·삭제 없음 (등록 6주 미경과). I-01 최근 사용을 ARC 기록 기준 2026-10-11 로 갱신. used 줄 없음.
- 2026-11-07 (초기 세팅, 수동): 기존 common/playbook 23개 항목에 입장 테스트. DEFAULT 8개(split 설계, 베이스라인 선제출, 앙상블 다양성, tabular GBDT/시계열 CV/OOF 스태킹, CV backbone 비교, 의료영상 전처리) 삭제. 나머지를 I-01~I-14 로 재작성 (I-01 확정, 나머지 후보. 외부 통념은 확인 0 → 6주 미사용 시 퇴출).
