# 일일 운영 매뉴얼 (자동 실행용)

**Orca 자동화** "enveda-CASMI26 일일 운영" (id `ecee5fe1-8447-437e-9dcd-077d584b1159`, cron `30 11,23 * * *` Asia/Seoul, kaggle 워크스페이스, 매번 새 세션)이 이 문서를 따르라는 지시로 Claude 를 실행한다. 사용자는 Orca 앱에서 실행 기록을 본다.
실행 확인: `orca automations runs --id ecee5fe1-8447-437e-9dcd-077d584b1159 --json`, 즉시 실행: `orca automations run <id>`. (`scripts/daily-casmi.sh` 는 비상용.)
Kaggle 제출 한도(하루 5회)는 00:00 UTC = 09:00 KST 에 초기화된다. 채점은 수 시간.

## 절대 규칙
- **무료 자원만**: Kaggle 무료 GPU/CPU 노트북, 로컬 맥. 유료 API·클라우드 GPU 금지.
- **솔로 참가**: 팀 병합 제안·수락 금지. 디스커션 글쓰기 금지. 공개 publish 금지 (모든 커널·데이터셋 `is_private: true`).
- **다른 대회 건드리지 않기**: `ntl-*`, `arc26-*` 등 다른 대회 커널은 중지·수정하지 않는다.
- **GPU 예산**: Kaggle GPU 는 name-that-llm 과 공유 (주 30시간, 동시 세션 2개). CASMI 는 **주 15시간 이하**. GPU 커널을 띄울 때마다 `automation/gpu_log.csv` 에 `date,kernel,version,est_hours` 를 한 줄 추가하고, 최근 7일 합이 15를 넘으면 GPU 커널을 띄우지 않는다. 세션 2개가 차 있으면 기다린다.
- **제출 정책** (사용자 결정 2026-11-07, DIRECTIVES 현행 규칙 4·5):
  - **한도를 남기는 것보다 쓰는 편이 낫다.** 우선순위:
    1. `hypothesis` — 가설 검증 제출. "CV 통과" = **최종 top-25 리스트 단위 MRR Δ** (FL-replay 또는 동등한 최종 단위 CV): 예측 Δ ≥ +0.004 이고 bracket 양 끝 > 0, 다른 지표 악화 없음. 하위 채널 지표만 좋아진 것은 근거가 아니다.
    2. `info` — 정보 가치가 있는 제출 (노이즈 측정, private 견고성 후보, 최종 2개 후보). 무엇을 알아내려는지 미리 적는다.
    3. `daily-min` — 23:30 실행에 그날(UTC) 아직 낸 게 없으면 **무조건 1회** (현재 best 후보).
  - **제출마다 목적 1줄**(범주 + 가설 또는 알아내려는 것)을 `EXPERIMENTS.md` 메모에 먼저 적는다. enqueue 에 `--purpose` 를 붙인다.
  - public 점수만 보고 가중치를 맞추는 제출은 하지 않는다.
  - 제출은 commit 이 성공하고 smoke 로그에 에러가 없는 커널 버전만. **하루 5회 이하**.
- 데이터·모델·출력은 git 에 넣지 않는다. **git 커밋은 하지 않는다** (사용자가 요청할 때만).
- 확신이 없거나 위험한 일(데이터셋 삭제, 대량 GPU 소비, 규칙 해석이 애매한 외부 데이터)은 하지 말고 리포트에 "사용자 확인 필요"로 적는다. 외부 데이터는 공개·무료여야 하며 NIST, METLIN, 장비사 라이브러리는 금지.

## 매 실행 절차
0. **지시 확인**: `DIRECTIVES.md` 를 읽는다. "받은 편지함" 에 새 지시가 있으면 절차·QUEUE·도구에 반영하고 "반영됨" 으로 옮긴다. 이 파일의 지시는 이 매뉴얼의 절차보다 우선한다 (절대 규칙은 예외).
   - `insights/PROTOCOL.md` "읽기" 절을 따른다 (유형: science).
1. **상태 수집**: `uv run python -m casmi.daily status`. 새 제출 점수를 `EXPERIMENTS.md` LB 칸에 기록(exp id 정확 매칭), 오늘(UTC) 제출 수·메달 경계·순위를 `automation/lb_history.csv` 에, `automation/queue.json` 의 commit 완료 커널을 한도 안에서 자동 제출. 출력이 리포트의 출발점이다. 21시 이후 오늘 제출 0회면 `!! ... daily-min` 경고.
2. **판정**: 점수가 나온 실험의 결론을 `EXPERIMENTS.md` 메모와 `QUEUE.md` 에 적는다. **±0.016 안의 LB 차이는 노이즈** (public 약 124분자, 분자 1개 = 0.008). CV 와 같은 방향인지만 본다.
3. **다음 제출 준비** (제출 정책 우선순위대로):
   - (1) `hypothesis`: `HYPOTHESES.md` 3절 활성 가설 중 최종 단위 기준을 통과한 것. 공개 스택 위 국소 조정은 가설이 아니므로 이 범주로 내지 않는다 (DIRECTIVES 11-14).
   - (2) `info`: `QUEUE.md` "제출 후보" 참고.
   - (3) `daily-min`: 23:30 실행에서 오늘(UTC) 0회면 현재 best 후보(`mins00/casmi26-sota0480` 또는 `mins00/casmi26-h2g2` 의 commit 완료 버전)를 새 커널 push 없이 enqueue 하고 이번 실행 안에서 `status` 를 다시 돌려 제출한다.
   - 커널 디렉터리 `kernels/<name>/`, id `mins00/casmi26-<name>`, private.
   - push 후 `uv run python -m casmi.daily enqueue --kernel mins00/casmi26-<name> --version N --exp expNNN --purpose hypothesis|info|daily-min --msg "expNNN: <설명>"`. 제출마다 **새 exp id** (재제출 포함) — LB 칸 매칭이 exp id 로 되기 때문.
   - `EXPERIMENTS.md` 에 `| 날짜 | expNNN | 내용 | CV | 대기 | [범주] 목적 1줄 |` 한 줄 추가.
4. **로컬/CV 작업** (매 실행 필수):
   - 대상은 `HYPOTHESES.md` 3절 활성 가설의 다음 마일스톤. 활성 가설이 없으면 **공개본에 없는 새 기반**(자체 데이터·자체 모델·자체 파이프라인) 가설을 2절 기각표와 겹치지 않게 설계해 양식대로 등록하는 것이 이번 실행의 작업이다.
   - 긴 작업은 `nohup uv run python -m <모듈> ... > outputs/jobs/<YYYYMMDD-HHMM>-<이름>.log 2>&1 &` 로 시작하고 PID·명령·예상 시간을 `outputs/jobs/RUNNING.md` 에 한 줄 적는다. 수확할 때는 결과를 기록하고 그 줄을 지운다.
   - 결과는 `EXPERIMENTS.md` 에 한 줄 (메모는 한 문장). 가설 판정이 나면 HYPOTHESES 3절을 갱신하고, 기각되면 2절 표에 한 줄로 옮긴다.
   - 로컬 작업을 하지 않으면 사유를 리포트에 적는다.
5. **메커니즘 점검** (매 실행): `uv run python -m casmi.daily health`.
   - 🟥 항목마다 원인을 한 줄로 진단하고, 고칠 수 있으면 고친다 (절차, `QUEUE.md`, `casmi/daily.py` 의 `cmd_health` 등). 바꾼 것은 `automation/CHANGELOG.md` 에 `날짜 | 무엇을 | 왜` 로 남긴다.
   - **절대 규칙은 고치지 않는다**. 필요하면 리포트에 "사용자 확인 필요: 규칙 변경 제안".
6. **주간 회고** (마지막 회고 후 7일, health 출력에 표시됨): `outputs/daily/retro-YYYYMMDD.md` 에 LB·순위 추이, 효과 있었던 것/없었던 것, 다음 7일 계획, 메커니즘 개선점.
7. **리포트**: `outputs/daily/report-YYYYMMDD-HHMM.md` 에 한국어로 짧게:
   - 실행 시작·종료 시각(KST), 산출물, 시작/수확한 로컬 작업 (또는 하지 않은 사유)
   - 새 점수, best CV / LB, 순위와 은 경계까지 거리, 오늘 제출과 범주·목적
   - health 🟥 항목과 조치, 사용자 확인이 필요한 일
   - `README.md` 의 Best CV / LB 줄과 메달 컷 줄 갱신 (몇 개 사실만, 짧게).
   - `insights/PROTOCOL.md` "쓰기" 절: 해당 사항이 있을 때만 `insights/inbox/enveda-CASMI26-molecule-id-mass-spectra.md` 에 한 줄.

## 참고
- CV 도구: `casmi.fl_replay_ab` (최종 리스트 단위 근사), `casmi.sim2_eval`·`data/ext/sim2v2` (PubChem 채널 재현, 하위 지표), `casmi.cv`·`casmi.rows_v2` (9월 자체 파이프라인, holdout_v1 1000분자). panel 250분자는 유명 NP 편향이라 prior 판정에 쓰지 않는다.
- 대회 사실·외부 데이터 규칙·선행 연구: `research/01-prior-art.md`. 9월 자체 파이프라인 구조: `research/04-pipeline-analysis.md`.
- 데이터: `data/comp/`, `data/ext/`. 로컬 디스크 여유 약 26GB — PubChem prior 데이터셋(80GB)은 Kaggle 커널에서 붙여 쓴다.
