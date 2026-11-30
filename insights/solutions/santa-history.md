# Kaggle Santa 2012–2025 요약 (순수 최적화 대회 메타 교훈)

출처: 각 대회 Kaggle 디스커션 상위 writeup과 최종 리더보드. 상세 내용과 URL은 `competitions/santa-2026/research/01-history-and-prior-art.md` Part A.

## 연도별 한 줄 요약 (1위 / 2위·10위 대비 격차 / 핵심 기법)
- 2012 TSP 2-경로: Farmers peeing further(팀). +0.15%/+0.48%. LKH + 충돌 페널티, ILP 하한과 부분 최적화.
- 2013 3D 패킹: Master Exploder(팀). 2위 대비 +1.8%. 층 분해 휴리스틱.
- 2014 엘프 스케줄링: Master Exploder(팀). +0.16%/+0.88%. 구조 분석 + 로컬서치.
- 2015 VRP: Potassium cyanide(팀). +0.005%/+0.17%. SA 3대 × 5일 → SA+beam → 해 병합.
- 2016 확률적 가방: 솔로. LB probing이 섞여 순수 최적화가 아님.
- 2017 매칭: Komaki(솔로). 10팀 이상 최적 동점. min-cost flow 완화 + B&B로 엄밀 최적, 제출 시각으로 1위.
- 2018 소수 페널티 TSP: Prime Mover(팀). +0.013%/+0.053%. LKH → 페널티 k-opt(비순차), 페널티 점진 증가, kick + IPT/EAX 병합, O(1) delta.
- 2019 배정: felixoneberlin(솔로). 상위 전원 최적 동점, 시작 다음 날 도달. MIP(Gurobi) + LP 하한.
- 2020 밴딧 에이전트: nagiss(솔로). 시뮬레이션 대회라 무관.
- 2021 superpermutation: Tim Riggins(솔로). 2428 최적 동점, 11일 차 도달. TSP/MILP 하한 + 구조 구성.
- 2022 로봇팔 경로: Newtonians(2인). 4팀 동점, 6일 먼저 도달. 제약 페널티 GA-EAX + beam lift, Concorde 하한으로 최적성 확인.
- 2023 순열 퍼즐(해 길이 합): KMCoders(팀). **2위 대비 +6.4%, 10위 대비 +64%.** commutator(3-rot) 매크로 열거 + 해의 임의 위치에 삽입해 상쇄.
- 2024 perplexity 순열: Hamiltonians(nagiss 팀). 전원 동점, 가장 먼저 도달. ILS(k-opt + kick) + 온라인 NN으로 후보 필터.
- 2025 트리 패킹: Jeroen Cottaar(솔로). +0.028%/+0.43%. 섬 GA + GPU relaxation, 대칭·격자로 자유도 축소(유료 GPU 사용).

## 메타 교훈
1. **두 가지 유형이 있다.**
   - 최적해 도달형(2017, 2019, 2021, 2022, 2024): 동점이 되고 제출 시각으로 순위가 갈린다. 승부는 "가장 먼저 최적에 도달하기"다.
   - 개방형: 1·2위 격차가 보통 0.01–0.2%이고 마지막 날 계산량이 순위를 가른다.
   - 예외적으로 2023처럼 **구조 통찰이 있는 정수 카운트 대회**에서는 1위가 크게 앞섰다.
2. **1위를 만든 요인**
   - (i) 남들이 못 본 문제 구조로 탐색 공간 자체를 바꿈
   - (ii) 강한 메타휴리스틱(EAX/LKH/k-opt + kick/beam)을 C++/Rust로 구현
   - (iii) 빠른 delta 평가
   - (iv) 해 병합(IPT, best-per-unit merge)
   - (v) 하한으로 남은 gap을 측정해 시간 배분
3. **하한(LP/MILP/Concorde/min-cost flow)은 거의 매년 상위권의 도구**였다. 최적임을 알면 즉시 다음 작업으로 넘어갔다.
4. **솔로 우승이 흔하다**(6/14회). 팀이 유리한 것은 계산량으로 승부가 나는 grind형 대회다.
5. **우승자 다수는 AtCoder Heuristic 상위권 선수**다(wata, nagiss, cnumber, kibuna). beam search, 매크로 사전 열거, 삽입형 이웃이 이들의 표준 무기다.
6. **개방형 대회의 상위 최종 제출은 마감 당일에 몰린다.** 후반 공개 솔루션 유출은 중위권만 압축하고 1–3위에는 영향이 없다.
7. **단위(퍼즐, N)별 점수 합 구조라면 best-per-unit 병합기와 자동 검증기가 첫날부터 필요**하다.

## 적용 체크리스트 (다음 Santa/최적화 대회)
- 첫 주: 정확 검증기, best-per-unit 병합기, 단위별 하한, gap 대시보드.
- 구조 탐색에 시간을 가장 많이 쓴다. 메타휴리스틱 튜닝은 그다음이다.
- 최적이 증명 가능한 단위는 즉시 확정하고 제출해 타임스탬프를 확보한다.
- 마지막 1–2주는 무료 자원으로 grind하고, 해는 공개하지 않는다.
