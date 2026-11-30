# 운영 로그 (감독 세션과 대화 세션이 기록, 새 항목은 맨 아래)

2026-11-14 정리: 11-05~11-09 항목은 아래 요약으로 대체 (원문은 `~/kaggle-md-backup-20261114.tar.gz`).

## 누적 운영 교훈 (11-05~11-14 요약)
- 자동화: Orca 자동화 (수집·제출 07:00/19:00, 밤 연구 01:00, 아침 감독 08:30 KST). launchd 는 `.disabled`. Claude 로그인 만료 2026-12-05.
- Mac 이 잠들거나 Orca 앱이 꺼지면 예약 실행이 밀리거나 skipped_missed (11-10~12 3일 공백, 11-14 02:49~11:51). healthcheck 가 놓친 실행·늦은 실행·제출 0개 UTC 날을 표시한다.
- 같은 UTC 날 기준점 한도 때문에 07:00 harvest 의 개선이 막히는 경우 → harvest `base_cap` (UTC 20시 이후 +1) 와 감독 `--supervisor-baseline` 로 처리.
- dqi 숨은 salt 실패: LB 가 로컬보다 0.01 이상 낮으면 그 dqi 는 제외 대신 LB 역산 비용 (`outputs/harvest/lb_dqi_cost.json`) 으로 유지.
- 디스크: harvest 에 `DISK_MIN_GB=10` 검사, prune 이 과제별 상위 3 출처만 보존. 밤 연구는 대용량 dqi 시뮬레이션을 한 번에 하나만.

## 2026-11-13 감독
- 상태: 43/2939, best LB 27.00209 (공개 Q46 invsqrt 조합 기준점), 은 컷 +1.21
- 발견: 11-10~12 자동화 공백 (Mac 종료·잠자기), 한도에 막힌 기준점 재발, 밤 연구가 Q62 국소 감소에 7일 머무는 동안 공개는 Q62→Q46 설계 전환 (−14.3%)
- 조치: harvest LB 역산 dqi 비용·`base_cap`, healthcheck 놓친 실행 감지, research_prompt 1-1 "새 설계 감지"
- 사람 필요: Mac 이 잠들지 않게 유지

## 2026-11-14 감독 (11:51 KST 늦은 실행)
- 상태: 486/3009, best LB 27.11062, 은 컷 −0.18. 12:05 harvest 기준점 → LB 27.29699 (19:05 기준 255/3024, 은 컷 27.29739 와 −0.0004)
- 발견: 디스크·스왑 고갈이 연쇄 고장 원인 (밤 연구 1.8h 조기 종료, Orca 재시작으로 07:00·08:30 지연). harvest blobs 17GB
- 조치: harvest 디스크 검사·prune 강화 (18G → 6.5G), healthcheck 오탐 정리, research_prompt 자원 한도 규칙, H11 기각
- 사람 필요: 프로젝트 밖 디스크 확보 (`~/.cache/huggingface` 45GB 등), Orca 앱 상시 실행 확인

## 2026-11-14 대화 세션 (md 정리)
- 사용자 지시 11-14 ("국소 다듬기 금지, 기반을 새로 바꾸는 가설") 에 맞춰 DIRECTIVES 를 현재 규칙 + 원문으로 통합, HYPOTHESES 를 기각 목록 + 활성 F1 (invsqrt 자체 생성기, 마일스톤) 로 재작성, RESEARCH/OPS_LOG/EXPERIMENTS/README 축약. research_prompt·supervisor_prompt 에 11-14 기준 반영
- 사람 필요: 없음
