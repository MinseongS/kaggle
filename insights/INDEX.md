# 인사이트 인덱스 (큐레이터가 관리)

- 마지막 처리: 2026-11-30 (inbox 2026-11-15 줄까지 + postmortems 4개 포함, 수동 실행)
- 다음 ID: I-27
- 대회 → 유형: enveda-CASMI26-molecule-id-mass-spectra=science, name-that-llm=nlp-llm, google-verifiable-quantum-circuit-compilation=agent-sim, arc-prize-2026-arc-agi-2=agent-sim

## 공통화 후보 (운영 메커니즘 중복)
- healthcheck(자동화 루프 점검): name-that-llm `src/health.py`, VQCC `scripts/healthcheck.py`, CASMI `src/casmi/daily.py health` — 3개 대회 (2026-11-09)
- UTC 하루 제출 수 집계 + "그날 0회면 하루 끝 실행이 1회 제출" 규칙: 위 3개 대회 모두 각자 구현 (CASMI `daily-min`, VQCC `harvest.py`, name-that-llm health 플래그) (2026-11-09)
- 제출 LB 결과를 EXPERIMENTS.md 에 자동 기입: CASMI `update_experiments`, VQCC healthcheck '(대기)' 채우기 (2026-11-09)
- Claude 인증/토큰 만료 점검: 위 3개 대회 health 스크립트에 각각 있음 (2026-11-09)
- → `libs/kkit/` 로 올릴지 사람이 결정 (2026-11-30: 세 대회 자동화 모두 종료됨, 다음 자동화 대회에서 재사용 시 결정)

## 사람 할 일
- arc-prize-2026-arc-agi-2: 회고 작성됨. 남은 일: 상위 솔루션 `solutions/` 요약, private 점수·최종 순위 기록 (2026-11-30)
- CASMI(마감 12-14)·NTL(2027-01-13)·VQCC(2027-01-20)는 포기했지만 회고는 있음. 마감 뒤 상위 솔루션을 `solutions/` 에 요약 (2026-11-30)

## 변경 기록
- 2026-11-30 (수동, 사용자 요청 "회고 정리"): postmortems 4개의 일반화 교훈 ~50줄과 inbox 11-13~11-15 줄을 묶어 중복을 제거하고, 미리 읽지 않은 서브에이전트로 30+2개 상황을 입장 테스트.
  - 추가: I-17(첫 주에 자체 vs 공개 격차·부품 비율을 재고 공개본 역할 결정, 확인 4 → common 확정), I-18(자동화 루프에서 큰 가설 M0 우선, 확인 3 → 확정·운영), I-19(healthcheck 가 놓친 실행·산출물 0일을 띄움, 운영 예외 → 확정), I-20(OOF 랩 무작위 특징 null Δ) / I-21(공개 best 큰 변화 → 부정 결론 재점검) → common 후보, I-22(likelihood 는 실제 생성 모델로) / I-23(초반 층 임베딩) / I-24(외부 풀 1순위 + 중복률) → nlp-llm 후보, I-25(DSL solver 는 빈 칸 채우기만) / I-26(국소 최적 공개 해 → 설계 수준 비용 모형) → agent-sim 후보.
  - 승격·병합: I-02 → common 확정(확인 1→5, I-03 흡수), I-04 → 확정(확인 0→3, 누수 검증셋·외부 데이터 CV 편향 흡수), I-09 근거 갱신(확인 0→1, ARC 대기열·quota 5일 손실, 조건 2~3주 전으로 변경).
  - 삭제: I-03 (I-02 에 병합, ID 재사용 안 함).
  - used 반영: I-15 최근 사용 11-14 (r066), I-16 최근 사용 11-15 (r057·r073). 확인 수는 같은 대회라 그대로.
  - 탈락(기본 행동과 같음): 재제출로 LB 노이즈 재기/결정적 채점이면 재제출 불요·sd 계산(11-09에 이어 재탈락), 다단계 파이프라인 최종 지표·병목 분해, 혼합 가중은 등가중 기본, 그룹 후처리는 테스트 그룹 크기로 평가, 선택 기준 상관 속성 ablation, 외부 가중치는 미학습 subset 평가, 시뮬 hold-out 을 test 장비에 맞춤, 연속 완화 → 양자화 손실, 상태 부품 입출력 표, 표본 수 이상으로 활성 횟수, 정의역 안 입력·단위 확인, 디스크·메모리 동시 실행, 코드 대회 경로 glob, 같은 데이터 인코더 멤버·다양성은 다른 데이터, pass@k 대 선택 병목, 12h 런타임 시간 여유, MS/MS 이성질체 혼동.
  - 퇴출 없음 (I-05~I-14 등록 6주 경과일 2026-12-19). VQCC 교훈은 회고 태그가 [science] 이지만 대회→유형 매핑대로 agent-sim 에 둠.
- 2026-11-09 (첫 정기 실행): inbox new 10줄 + ARC EXPERIMENTS 후보 2개를 입장 테스트. 추가: I-15(salt 확률 채점에서 LB 확인 요소 기본값), I-16(공개 최고해 교란-복원 보정 먼저) → agent-sim 후보. 탈락(기본 행동과 같음): 같은 커널 재제출로 노이즈 측정/재제출 불요(CASMI·NTL), 다단계 파이프라인 최종 지표 판정, 연속해 양자화 후 비교, UTC 하루 경계 확인, 스택 대조군 비교, 출처 크기 교란 분리, 약한 라벨 재가중 싸게 먼저, (ARC) TTT run 간 비교 금지·paired 비교, 누수된 검증셋 튜닝 규칙 보류. 승격·강등·삭제 없음 (등록 6주 미경과). I-01 최근 사용을 ARC 기록 기준 2026-10-11 로 갱신. used 줄 없음.
- 2026-11-07 (초기 세팅, 수동): 기존 common/playbook 23개 항목에 입장 테스트. DEFAULT 8개(split 설계, 베이스라인 선제출, 앙상블 다양성, tabular GBDT/시계열 CV/OOF 스태킹, CV backbone 비교, 의료영상 전처리) 삭제. 나머지를 I-01~I-14 로 재작성 (I-01 확정, 나머지 후보. 외부 통념은 확인 0 → 6주 미사용 시 퇴출).
