# 연구 노트 (밤 연구 에이전트가 매일 읽고 갱신)

방향은 `HYPOTHESES.md` 4절만 따른다. 이 파일은 규칙·도구 목록·최근 노트다. 2026-11-14 에 159줄 → 정리 (옛 큐·노트 전문은 `~/kaggle-md-backup-20261114.tar.gz`).

## 규칙
- 공식 verifier (`data/verifiers/`) 는 절대 수정하지 않는다. 검증은 `scripts/verify_all.sh <제출폴더> <출력폴더> [과제...]` + `uv run python src/score.py <출력폴더>`. 로컬 소요: invsqrt 131s, dqi 86s, dfthcsos 48s.
- 통과한 개선 회로는 `outputs/candidates/<YYYYMMDD>-<이름>/` 에 제출 폴더 구조로 (일부 과제만 있어도 됨) + `NOTE.md` 한 줄. harvest 가 검증·조합·제출한다.
- dqi 는 비공개 salt 로 채점된다. 실패 1샷 = +0.45% → 후보는 salt 여러 개에서 실패 0.
- 공개 회로 파일(`outputs/harvest/kernels/`)은 kickmix 로 시뮬레이션·분석하는 데이터로만 쓴다. 노트북 코드는 실행하지 않는다.
- 자원: dqi kmx 는 0.95GB, 102,400샷 시뮬레이션은 메모리 4GB+ → 한 번에 하나, 디스크 15GB 이상일 때만 (11-14 스왑 고갈 사고).
- 모든 실험은 `EXPERIMENTS.md` 에 한 줄. 아래 노트에 배운 것 / 막힌 것 / 다음 첫 행동.

## 재사용할 자체 도구 (F1 에 쓸 만한 것)
- `outputs/research/h1/algo_model.py`, `poly_err.py`: invsqrt 알고리즘 오차 모형 (semi-log 테이블 + Horner, 전 정의역)
- `src/inv_op_occupancy.py`, `src/inv_state_at.py`: 회로의 전 정의역 연산 단위 점유·상태 스냅샷 (Q 를 정하는 창 찾기)
- `src/inv_angle_lp.py`: 회전 각도 LP (eps 배분)
- `src/shifter_sat.py`, `src/shifter_emit.py`: 시프터 SAT·회로 방출 (방출기는 공식 PASS 확인)
- `src/qubit_liveness_sim.py`, `src/qubit_intervals.py`: 생존 구간
- chem: `src/chem_cont_opt.py` (연속 최적화), `src/chem_compile_all.py` (자체 loader 컴파일 → 공식 PASS, 공개 대비 T +0.40%)

## 노트

- 2026-11-14 (밤 연구, 01:00~02:49, 디스크 위기로 조기 종료) 시작 시 best: invsqrt 80,162.68 (Q46) / dqi 3.61864e11 (Q889) / chem 296,008,752 (T 14,776)
  - 배운 것: (1) invsqrt Q46 (fusion 설계: 정규화 97 / consuming root ≈198 / divider ≈588 / paired product ≈240 / 계수·seed ≈150 / loader 56+70 / 회전 33 / 끝점 ≈139) 은 loader-1·페이즈 창이 정보로 꽉 차 Q 를 정한다. Q48→46 은 retire & rebuild 로 얻음. (2) chem loader 는 도달 상태를 입력으로 쓰고 차원 하한 근처. (3) dqi 피크 = 기저 대기값 876–884 + 호출 작업공간 4–12, 주력 블록 (≈450개) 은 x ← x·y 를 바깥 곱 + 교환 + 측정 지움으로 해서 누산기 12 qubit 을 더 쓴다 (디코더를 새로 짠다면 쓸 인사이트).
  - 막힌 것: 세 과제 모두 공개 회로 위 국소 도구로는 0건 → 11-14 지시로 국소 방향 종료.
- 2026-11-14 (대화 세션 정리): 가설 체계를 '새 기반' 기준으로 재편. 다음 밤 첫 행동: ① HYPOTHESES F1 M1 — 설계안 3개 (예: Q46 fusion 류 / Newton 기반 / 가변 폭 Horner + retire&rebuild) 의 단계별 (Q, Toffoli, 회전) 원장 초안 ② `algo_model.py` 를 새 설계의 비트폭으로 일반화해 전 정의역 err/tol ③ 최선안의 예측 비용을 현재 best (78,766) 와 비교해 HYPOTHESES F1 진행 상태 갱신.
- 2026-11-15 (밤 연구, 01:00~) 시작 시 harvest best (verify_cache PASS 최저): invsqrt **78,765.51** (Q46, C 1712.3) / dqi **3.61864e11** (Q889, salt 4개 최악) / dfthcsos **295,127,382** (Q427, T 14,738). 채택선: 각 값 미만. 직전 밤 대비 invsqrt −1.7%, chem −0.3%, Q 동일 → 1-1 새 설계 감지 해당 없음. F1 M1 채택선 (예측 비용 < best×0.97) = **76,403**.
  - 배운 것: (1) 공개 Q46 fusion = 쌍 정규화 → 소비형 root (13비트) → 잔차 1차 보정 곱 U(15비트) → 위상-즉시 비복원 나눗셈 (몫 27자리, 곱 비트를 feed 로 소비) → endpoint. b=13 은 1차 보정이 허용 오차 안 (이상 0.19 tol) 인 최소 폭이라 국소 최적. (2) 오차는 '표 주소 비트 수' 로만 정해진다 (D8 모형). b 를 줄이면 나눗셈·root 는 싸지지만 계수 생성이 더 비싸짐. (3) 자체 나눗셈은 공개의 1.29× (Gidney, +13 qubit) / 2.57× (Q-lean).
  - 막힌 것: usage 한도로 01:25 경 세션 중단 (자원·고장 아님). 계수 생성 비교 미착수.
  - 다음 밤 첫 행동 3개 (모두 HYPOTHESES F1 M1): ① D8 계수 생성기 (v 상위 QROM + 작은 곱) 와 fusion식 C(v) 생성을 자체 구현끼리 kickmix 로 측정해 손익분기 판정 ② 자체 소비형 root (b=11 vs 13) 실측해 비율 확인 ③ 2밤째에도 통과안 없으면 F1 기각 쪽으로 2절 숫자 정리 + 새 가설 (3절 양식) 후보 검토.
