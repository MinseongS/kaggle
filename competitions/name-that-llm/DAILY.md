# 일일 운영 매뉴얼 (자동 실행용)

Orca 자동화 "name-that-llm 일일 운영"(id 9a4cdb35-e955-4066-89d1-7d2e45c78f3b, kaggle 워크스페이스, 매일 09:10과 21:10 KST)이 이 문서를 따른다. `scripts/daily-ntl.sh`는 수동 실행용.
제출 한도 하루 5회, 00:00 UTC = 09:00 KST 초기화. 채점은 무거운 파이프라인 약 8시간.

## 절대 규칙
- **무료 자원만**: Kaggle 무료 GPU/CPU, 로컬 맥. 유료 API·클라우드 GPU 금지. 예외는 DIRECTIVES 11-07 H6의 과금 없는 무료 티어 API뿐.
- **솔로 참가**: 팀 병합 제안·수락, 디스커션 글쓰기, 공개 노트북 publish 금지 (모든 커널 `is_private: true`).
- **다른 작업 건드리지 않기**: 다른 대회 커널(`casmi26-*`, `arc26-*` 등)과 **이미 실행 중인 내 커널은 중지·수정하지 않는다**. GPU 세션 2개 한도면 기다리거나 CPU로.
- **하루 제출 5회 이하**, commit 성공·로그 확인한 커널 버전만.
- 데이터·모델·출력은 git에 넣지 않는다. 커밋은 사용자가 요청할 때만.
- 위험하거나 애매한 일(데이터셋 삭제, 대량 GPU 소비, 규칙 해석이 애매한 데이터)은 하지 말고 리포트에 "사용자 확인 필요".

## 매 실행 절차
0. **지시와 점검**: `DIRECTIVES.md` 전체 → `insights/PROTOCOL.md` "읽기" 절(유형 nlp-llm) → `uv run python src/health.py` 경고를 우선 과제로.
1. **상태 수집**: `kaggle competitions submissions name-that-llm` → 새 점수를 EXPERIMENTS LB 칸에. 오늘(UTC) 제출 수, 리더보드 메달 컷, 내 커널 상태(`kaggle kernels list --mine`).
2. **판정**: 끝난 실험 결과를 QUEUE/HYPOTHESES 5절에. +0.010 이상만 개선 (다른 예측 사이 public 노이즈 sd ≈ sqrt(f/1200)).
3. **제출** (DIRECTIVES 11-07 제출 운영): (1) 가설 검증 (2) 정보 가치(아직 LB 표본 없는 예측) (3) 21:10 실행에서 그날 UTC 0회면 현재 best 커널 1회.
   - 같은 커널 버전 재제출은 점수가 같아 정보 0 → (3) 외에는 쓰지 않는다.
   - 가설 검증 제출은 로컬 CV/랩 근거 Δ ≥ +0.010 (무작위 특징 null 대비 +0.003 이상)일 때만.
   - 공개 스택 손잡이·부품 변경은 가설 제출이 아니다 (DIRECTIVES 11-14).
   - 절차: push → commit 대기 → 로그 확인 → `kaggle competitions submit name-that-llm -k mins00/<kernel> -v <ver> -f submission.parquet -m "<설명>"` → EXPERIMENTS에 `| 날짜 | sNNN | 내용 | CV | pending | 목적: ... |`.
   - 공개 노트북을 기준점용으로 private 복제할 때는 push 전에 `uv run python src/fix_mounts.py kernels/<name>` (작성자 마운트 assert 회피).
4. **가설 실험** (매 실행 최소 1건): HYPOTHESES 4절 우선순위표 순서로 **현재 마일스톤을 이어서** 민다 (여러 날 가설 OK, DIRECTIVES 11-14).
   - 매 실행 (a) 긴 작업 1개 시작(`nohup ... > outputs/jobs/<YYYYMMDD-HHMM>-<가설ID>.log 2>&1 &`, PID·예상 종료·로그를 `outputs/jobs/RUNNING.md`에) 또는 (b) 끝난 작업 회수·판정 후 다음 작업 시작. 0건이면 리포트에 이유를 쓴다.
   - nohup 전에 `--smoke`로 1~2분 확인, 체인은 `sh -c 'set -e; ...; echo ALLDONE'`, HF 로드 시 MISSING 키 수 확인.
   - CV는 `src/cvlib.py` (prompt_id GroupKFold, m2 컷). 테스트 그룹 단계는 프롬프트당 2행 부분집합에서 그룹을 다시 만들어 평가 (18행 패널은 부호가 반대로 나옴, e022).
   - 채택 기준은 데이터 구조상 충족 가능한지 먼저 확인. 랩 판정에는 무작위 특징 null을 병기.
   - 살아 있는 가설이 2개 이하면 **공개본에 없는 새 기반** 항목을 갖춘 새 가설을 HYPOTHESES 3절에 쓴다. 공개 스택 국소 변경으로 빈칸을 채우지 않는다.
5. **리포트** `outputs/daily/report-YYYYMMDD-HHMM.md` (한국어, 짧게): 시작·종료 시각, 산출물 경로·nohup PID, 새 점수·best·순위·메달 컷 거리, 제출과 목적, 실험 결과(0건이면 이유), 사용자 확인 필요. README Best CV/LB 줄 갱신. 해당 시 `insights/inbox/name-that-llm.md`에 한 줄 (PROTOCOL "쓰기").
6. **메커니즘 점검** (10분 이내): 이번 실행이 점수에 기여했나, 한도 낭비·반복 실패·대기만 한 곳은? 원인이 절차면 이 문서·QUEUE·health.py를 고치고 아래에 한 줄. 절대 규칙은 고치지 않는다. 리포트에 "메커니즘" 절(잘된 것, 막힌 것, 고친 것).
7. **주간 회고** (일요일 21:10): `outputs/daily/weekly-YYYYMMDD.md`에 LB 추이, 실험 유형별 성과, 실패 패턴. 공개 노트북·디스커션은 우리 가설의 근거·반증일 때만 반영.

## 변경 기록 (최근만, 이전은 백업 tarball)
| 날짜 | 변경 | 이유 |
|---|---|---|
| 2026-11-13 | 4단계 nohup 스모크·`set -e`·MISSING 키 확인, 2행 부분집합 평가 | 의존성 누락 실패, ALLDONE 오표시, e022 부호 반대 |
| 2026-11-14 | 3단계 랩 근거 기준·fix_mounts, 4단계 무작위 null | s020~s022 랩 +0.005 → LB Δ0, s023 마운트 assert |
| 2026-11-14 | 문서 전면 정리: 4단계를 마일스톤 단위 자체 기반 가설로, 국소형 '가설 소진 시 랩 보강' 규칙 삭제 | DIRECTIVES 11-14 |

## 참고
- 자료조사 `RESEARCH.md`, 계획·제출 전략 `README.md`, 실험 기록 `EXPERIMENTS.md`.
- 현재 기준 커널 `mins00/ntl-pub694` v3 (`kernels/pub694`, LB 0.691).
