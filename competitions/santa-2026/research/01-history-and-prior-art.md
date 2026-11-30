# 01. Santa 역대 대회 분석 + 선행 연구 (Santa 2026 – The Elf Calculator)

작성: 2026-12-01 (대회 기간 2026-11-18 ~ 2027-01-28, 남은 기간 약 8주). LB 100% 공개(public/private 구분 없음), 팀 최대 5명.

문제 요약: 1000개 퍼즐. 퍼즐마다 starting_values(1–8개), 목표값 targets(보통 약 30개, 최대 60비트 정도), value_limit(≤1e18), 레지스터 48개가 주어진다. `+ - * /`(나눗셈은 나누어떨어질 때만, 모든 값은 양의 정수이고 value_limit 이하)로 이루어진 straight-line program이 각 target을 한 번 이상 만들어야 한다. 점수는 전체 명령 수의 합이다.
- `a/a = 1`이므로 1은 언제나 명령 1개로 얻는다. sample_submission은 `/`로 1을 만든 뒤 `+`만 길게 늘어놓는 형태다.
- puzzles.csv 기준 퍼즐당 target 수는 평균 26.9개, 합계 26,902개다. 시작값 개수는 2–5개가 대부분이다.
- practice_puzzles.csv(200개)에는 `family`(independent / shared / multiplicative / mixed / tiny), `design_tier`(easy / medium / hard), `lower_bound` 컬럼이 있다. **제공되는 lower_bound는 "시작값에 없는 target 수"와 200개 전부에서 정확히 일치하므로 사실상 하한 정보가 없다.** 실제 하한은 직접 만들어야 한다.

---

## Part A. Kaggle Santa 2012–2025 역사

### A.1 연도별 요약

리더보드 수치는 `kaggle competitions leaderboard -s`로 확인했다. gap은 1위 대비 비율이다.

| 연도 | 대회 / 문제 | 1위 (형태) | 1위 vs 2위 / 10위 | 1위를 만든 메타기법 |
|---|---|---|---|---|
| 2012 | [Traveling Santa Problem](https://www.kaggle.com/c/traveling-santa-problem): 15만 점 위에서 간선을 공유하지 않는 경로 2개, 긴 쪽 길이 최소화 | Farmers peeing further (usamec 등, 팀) | +0.15% / +0.48% | LKH/linkern 투어에 충돌 간선 페널티를 반복 적용, 섹터 분할 최적화, **ILP로 lower bound와 부분 최적화** ([블로그 시리즈](http://icanpeefurther.blogspot.sk/2013/01/traveling-santa-problem-our-solution.html), [LB 글](http://icanpeefurther.blogspot.sk/2013/01/traveling-santa-problem-biggest-lower.html)). Rudolph 상 수상자의 방법은 [linkern + 페널티 반복](https://www.kaggle.com/c/traveling-santa-problem/discussion/3763) |
| 2013 | [Packing Santa's Sleigh](https://www.kaggle.com/c/packing-santas-sleigh): 3D 박스 적재 | Master Exploder (팀, 폴란드 Warsaw 그룹) | 2위 대비 +1.8% | 층(layer) 단위 분해 + 휴리스틱 탐색. 2위와 격차가 큰 해 |
| 2014 | [Helping Santa's Helpers](https://www.kaggle.com/c/helping-santas-helpers): 엘프 작업 스케줄링 | Master Exploder (팀) | +0.16% / +0.88% | 문제 구조 분석(생산성 곡선) + 대규모 로컬서치. 같은 팀이 2연패 |
| 2015 | [Santa's Stolen Sleigh](https://www.kaggle.com/c/santas-stolen-sleigh): 무게 가중 VRP | Potassium cyanide (팀) | +0.005% / +0.17% | [SA 20스레드 × 3대 × 5일 → SA+beam 21시간 → 결과 병합](https://www.kaggle.com/c/santas-stolen-sleigh/discussion/18312). 1·2위 차이는 마지막 날의 계산량과 병합에서 났다 |
| 2016 | [Santa's Uncertain Bags](https://www.kaggle.com/c/santas-uncertain-bags): 확률적 가방 채우기 | Bogdan Ghenea (솔로) | 확률적 점수 | LB가 확률적이라 [제출로 정보를 캐내는 probing](https://www.kaggle.com/c/santas-uncertain-bags/discussion/28286)이 섞였다. 순수 최적화 대회가 아니다 |
| 2017 | [Santa Gift Matching](https://www.kaggle.com/c/santa-gift-matching): 쌍둥이 제약이 있는 매칭 | Komaki (솔로) | **10팀 이상이 최적해 0.93630으로 동점**, 제출 시각으로 순위 결정 | min-cost flow 완화 + DFS beam/B&B로 **엄밀 최적해**를 냈다(Rust). [1위](https://www.kaggle.com/c/santa-gift-matching/discussion/47376), [2위 wata B&B](https://www.kaggle.com/c/santa-gift-matching/discussion/47386), [3위 최적성 증명](https://www.kaggle.com/c/santa-gift-matching/discussion/47374). 1위는 12/25, 대회 시작 약 2주 만에 도달 |
| 2018 | [Traveling Santa 2018 – Prime Paths](https://www.kaggle.com/c/traveling-santa-2018-prime-paths): 소수 페널티 TSP | Prime Mover (팀) | +0.013% / +0.053% | LKH 초기해 → 페널티 반영 k-opt(비순차 4-opt 중요), **페널티 점진 증가 스케줄**, kick + IPT/GPX/EAX 병합, cumsum으로 O(1) delta 계산. [2위](https://www.kaggle.com/c/traveling-santa-2018-prime-paths/discussion/77250), [3위](https://www.kaggle.com/c/traveling-santa-2018-prime-paths/discussion/77324), [5위 EAX](https://www.kaggle.com/c/traveling-santa-2018-prime-paths/discussion/77547), [8위 cumsum](https://www.kaggle.com/c/traveling-santa-2018-prime-paths/discussion/77257) |
| 2019 | [Santa's Workshop Tour](https://www.kaggle.com/c/santa-workshop-tour-2019): 가족-날짜 배정 | felixoneberlin (솔로) | **상위 전원 68888.04 동점** → 가장 먼저 낸 사람이 1위 (11/28, 시작 다음 날) | MIP(Gurobi/CPLEX), [LP 완화 lower bound 67309](https://www.kaggle.com/c/santa-workshop-tour-2019/discussion/120764), [점유율을 고정한 MIP로 10분 만에 최적해](https://www.kaggle.com/c/santa-workshop-tour-2019/discussion/126374). **상용 MIP 솔버를 잘 다룬 사람이 바로 최적해에 도달** |
| 2020 | [Candy Cane Contest](https://www.kaggle.com/c/santa-2020): 다중 슬롯 밴딧 에이전트 대전 | nagiss (솔로) | 에이전트 레이팅 | 시뮬레이션 대회라 이번 문제와 무관 |
| 2021 | [Merry Movie Montage](https://www.kaggle.com/c/santa-2021): 와일드카드가 있는 superpermutation 3개 | Tim Riggins (솔로) | **상위권 전원 2428 동점**, 1위는 11/27(시작 11일 차) 제출 | [TSP 하한 2440](https://www.kaggle.com/c/santa-2021/discussion/294139) → 와일드카드 구조를 분석해 2428 구성. [1위](https://www.kaggle.com/c/santa-2021/discussion/301590)는 손으로 구성했고, [3위 nagiss팀](https://www.kaggle.com/c/santa-2021/discussion/300509)은 ATSP(LKH/Concorde), [MILP로 하한 증명](https://www.kaggle.com/c/santa-2021/discussion/300507) |
| 2022 | [Christmas Card Conundrum](https://www.kaggle.com/c/santa-2022): 로봇팔 설정 경로 (제약 TSP) | Newtonians (cnumber+kibuna, 2인) | **4팀 동점 74075.7065**, 1위가 6일 먼저 도달 | 제약을 페널티로 넣은 **GA-EAX** + beam search로 lift. [1위](https://www.kaggle.com/competitions/santa-2022/discussion/379167), [2위 vindar](https://www.kaggle.com/competitions/santa-2022/discussion/379086), [Concorde TSP 하한 74073.73](https://www.kaggle.com/competitions/santa-2022/discussion/378537)으로 상위권이 사실상 최적임을 확인 |
| 2023 | [Polytope Permutation Puzzle](https://www.kaggle.com/c/santa-2023): 큐브·글로브·리스 퍼즐 398개의 해 길이 합 | KMCoders (wata 등, 팀) | **2위 대비 +6.4%, 10위 대비 +64%** (53770 / 57222 / 88193) | **문제 특화 수학 구조**: 3개 조각만 회전시키는 commutator(3-rot)를 BFS로 열거하고, 해의 **임의 시점에 삽입**해 인접 move를 상쇄시켰다. [1위](https://www.kaggle.com/competitions/santa-2023/discussion/472405), [2위 PFN(conjugate 삽입 + beam)](https://www.kaggle.com/competitions/santa-2023/discussion/476997), [3위(DFS 매크로 + 180스레드 beam)](https://www.kaggle.com/competitions/santa-2023/discussion/476792), [MILP 하한](https://www.kaggle.com/competitions/santa-2023/discussion/473711) |
| 2024 | [Perplexity Permutation Puzzle](https://www.kaggle.com/c/santa-2024): 단어 순서로 Gemma perplexity 최소화 | Hamiltonians (nagiss 팀) | **상위 전원 246.81784 동점**, 1위가 12/14에 가장 먼저 도달 | ILS(제한 k-opt + kick) + **온라인 학습한 소형 NN으로 후보 필터링**(Gemma 9B 평가 횟수 1/10). [1위 repo](https://github.com/Lgeu/santa2024), [2위](https://www.kaggle.com/competitions/santa-2024/discussion/560533) |
| 2025 | [Christmas Tree Packing](https://www.kaggle.com/c/santa-2025): N=1..200 트리 폴리곤 정사각형 패킹 | Jeroen Cottaar (**솔로**) | +0.028% / +0.43% | 계층형 섬 GA + **GPU relaxation**, 180° 대칭과 결정 격자 seed로 자유도 축소. AI 보조를 적극 활용했다(유료 GPU 약 $250, 5090 1000시간). [1위](https://www.kaggle.com/competitions/santa-2025/discussion/672465), [2위 cnumber(SA+ILS+beam)](https://www.kaggle.com/competitions/santa-2025/discussion/672750), [3위 sparrow 개조](https://www.kaggle.com/competitions/santa-2025/discussion/671181) |

### A.2 대회를 관통하는 메타 교훈

1. **대회 유형은 두 가지다.**
   - **(a) 최적해 도달형** (2017, 2019, 2021, 2022, 2024): 상위권이 같은 점수로 동점이 되고 **제출 시각이 순위를 정한다.** 1위는 "가장 먼저 최적에 도달한 사람"이다. 2019년은 시작 다음 날, 2021년은 11일 차에 1위가 결정됐다. 상위 팀은 lower bound(LP/MILP/Concorde/TSP 하한)로 최적임을 확인하고 다음 작업으로 넘어갔다.
   - **(b) 개방형** (2012–2015, 2018, 2023, 2025): 1·2위 격차는 보통 0.01–0.2%이고, 마지막 날까지 계산을 갈아 넣는 팀이 이긴다(2015, 2018). **예외는 2023년**이다. 1위가 6.4%, 10위와는 64% 차이를 냈다. 문제 특화 구조(commutator 매크로 + 임의 위치 삽입)를 찾은 팀이 압도했다.
   - **Santa 2026은 2023형에 가장 가깝다.** 정수 카운트 점수이고, 퍼즐 수천 개의 합이며, 구성적·대수적 구조가 있다. 다만 tiny와 일부 medium 퍼즐은 (a)처럼 최적해 경쟁이 된다.
2. **1위와 금메달 컷을 가른 요인**
   - (i) 남들이 못 본 문제 구조를 찾아 **탐색 공간 자체를 바꾼 것**: 2023 3-rot, 2022 "lift 가능한 경로만" 제약, 2021 와일드카드 구조, 2025 대칭과 격자.
   - (ii) **강한 일반 메타휴리스틱을 C++/Rust로 구현**: EAX, LKH, k-opt with kick, beam search.
   - (iii) 개선 후보를 빠르게 평가하는 장치: 2018 cumsum O(1) delta, 2024 NN 필터.
   - (iv) 여러 해의 **조각 병합**: IPT, best-per-puzzle merge.
   - (v) lower bound로 남은 gap을 정량화해 시간을 배분.
3. **우승자 프로필**: AtCoder Heuristic Contest 상위 일본 선수들(wata, nagiss, cnumber, kibuna, zaburo)이 2017, 2020, 2022, 2023, 2024에 1위를 했거나 1위 팀에 있었다. 이들의 무기는 beam search, 매크로 사전 열거(BFS/DFS), 삽입형 이웃, 고속 C++/Rust다.
4. **솔로 우승은 흔하다**: 2016, 2017, 2019, 2020, 2021, 2025. 팀이 유리한 것은 계산 자원이 승부를 가르는 개방형 grind 대회(2015, 2018)다.
5. **후반 운영**: 개방형 대회는 상위 팀 최종 제출이 거의 모두 마감 당일 마지막 몇 시간에 몰렸다(2018, 2023, 2025 리더보드 타임스탬프). 최적해 도달형은 반대로 "빨리"가 핵심이다. 2024·2025에는 후반에 공개 솔루션이 대량으로 풀려 중위권이 압축됐다(["Please stop sharing public solutions"](https://www.kaggle.com/competitions/santa-2025/discussion/670298)). 하지만 상위 1–3위에는 영향이 없었다.
6. **Lower bound는 거의 매년 등장했다**: 2012 ILP, 2017 min-cost flow, 2019 LP 67309, 2021 TSP 2440, 2022 Concorde, 2023 MILP. 하한 덕분에 "어디가 아직 열려 있는지"를 알 수 있다.
7. **best-per-puzzle 병합 도구는 필수다**: 2023 solverworld의 ["compare your submission to the best"](https://www.kaggle.com/code/solverworld/compare-your-submission-to-the-best) 노트북처럼, 퍼즐 단위 점수 합산 구조에서는 실험 결과를 퍼즐별 최소값으로 계속 병합해야 한다.

---

## Part B. 선행 연구 (이 문제 클래스)

### B.0 문제 정식화와 기존 개념의 대응

- 연산이 `+`뿐이면 **addition sequence**다. 여러 목표를 하나의 체인에 모두 포함시키는 문제이고, 단일 목표면 addition chain이 된다.
- `−`를 더하면 addition-subtraction sequence가 된다.
- `×`를 더하면 integer straight-line program(SLP)이 된다. 이 경우 τ(n)과 integer complexity 이론이 적용된다.
- `÷`(정확한 나눗셈)가 추가되고, 레지스터 48개와 값 상한(≤1e18, 양수)이라는 제약이 붙는다.
- multiplicative 패밀리에서 곱셈은 지수 벡터의 덧셈에 대응한다. 따라서 **vectorial addition chain / multi-exponentiation** 문제로 바뀐다.

### B.1 Addition chain (단일 목표, `+`만)
- **정의와 상한·하한**: λ(n)=⌊log₂n⌋, ν(n)=n의 이진 표현 popcount라 하자. 이진법으로 l(n) ≤ λ(n)+ν(n)−1을 얻는다. **Schönhage 하한**은 l(n) ≥ log₂n + log₂ν(n) − 2.13이다. Stolarsky 추측 l(n) ≥ λ(n)+log₂ν(n)은 n ≤ 2⁶⁴ 및 ν(n) ≤ 128에서 검증됐다 ([Flammenkamp 페이지](https://wwwhomes.uni-bielefeld.de/achim/addition_chain.html)).
- **정확 탐색**:
  - Thurber 1999 (SIAM J. Comput., "Efficient generation of minimal length addition chains"): 역방향 DFS에 가지치기 하한을 적용한다.
  - Clift 2011 ([Calculating optimal addition chains, Computing](https://link.springer.com/article/10.1007/s00607-010-0118-8)): n ≤ 2³²의 l(n)을 전부 계산했다.
  - Thurber & Clift 2021 (Discrete Math., "Addition chains, vector chains, and efficient computation"): vector chain 관계를 이용한 새 pruning bound를 제시했다.
  - 현재 **모든 n ≤ 2³⁹의 l(n)이 계산·공개**되어 있다 ([Flammenkamp](https://wwwhomes.uni-bielefeld.de/achim/addition_chain.html)).
  - Knuth의 achain 프로그램도 있다 ([achain3.w](https://cs.stanford.edu/~knuth/programs/achain3.w)). TAOCP Vol.2 §4.6.3이 표준 참고서다.
  - **60비트 단일 목표의 최적 체인 탐색은 현실적으로 불가능**하다. 다만 수십 비트 이하 부분 문제에는 쓸 수 있다.
- **휴리스틱**: 2^k-ary(Brauer)는 λ + λ/k + 2^(k−1) 정도, 즉 λ(1 + 1/log λ + …)이다. 그 밖에 sliding window, continued-fraction/Euclid 체인([Bergeron–Berstel–Brlek 1994](https://jtnb.centre-mersenne.org/item/JTNB_1994__6_1_21_0), 평균 약 1.29 log₂n), 진화 알고리즘([Picek et al. 2018](https://link.springer.com/10.1007/s10732-017-9340-2))이 있다.
- **이 대회에서의 의미**: 순수 `+`로 60비트 수 하나에 약 60+α 단계가 필요하다. 반면 `×`가 있으면 Θ(log n / log log n)으로 줄어든다(B.5). 덧셈만 쓰는 이론은 부분 블록(작은 계수, 지수 벡터)에만 쓰인다.

### B.2 Addition sequence (다중 목표) — 핵심 선행 연구
- **NP-완전**: Downey–Leong–Sethi 1981 ([Computing sequences with addition chains, SIAM J. Comput.](https://scispace.com/papers/computing-sequences-with-addition-chains-4ohvmc12k2)). 단일 목표 addition chain의 NP-hard 여부는 아직 열린 문제다.
- **상한**:
  - Yao 1976 ("On the evaluation of powers"): l(n₁..n_k) ≤ log N + c·k·log N / log log N.
  - Pippenger 1980 ([On the Evaluation of Powers and Monomials, SIAM J. Comput.](https://core.ac.uk/download/70974097.pdf)): log N + (1+o(1))·k·log N / log(k log N)이며, **counting 하한과 점근적으로 일치**한다. 정리는 [Bernstein, "Pippenger's exponentiation algorithm"](https://cr.yp.to/papers/pippenger.pdf)에 있다.
  - 예: 50비트 목표 30개면 약 50 + 1500/10.5 ≈ **190 명령(목표당 약 6.4)**을 `+`만으로 얻을 수 있다. 반면 독립 이진법은 목표당 약 75다.
- **Bos–Coster 휴리스틱** (CRYPTO '89, [Coster CWI 보고서](https://ir.cwi.nl/pub/5726/5726D.pdf)): 목표 집합을 정렬해 두고, 가장 큰 값 t₁을 t₁ − t₂(또는 t₁ − q·t₂ / t₁ mod t₂)로 반복 치환하며 거꾸로 체인을 만든다.
  - 구현이 쉽고 다중 목표 공유에 매우 강하다. Monero/Bulletproofs의 multi-scalar mult에서 실제로 쓰인다.
  - **동시에 살아 있는 값 수 ≈ 목표 수**이므로 레지스터 48개 안에 들어간다(k≈30).
- **정확 해법**: [ILP 모델 (arXiv 2306.15002)](https://arxiv.org/abs/2306.15002)은 작은 크기의 최소 addition sequence를 구한다. tiny와 medium 퍼즐의 최적성 증명에 참고할 수 있다.
- **Olivos 쌍대성** (1981): 벡터 체인 [n₁..n_k]의 최소 길이와 addition sequence {n₁..n_k}의 최소 길이는 l([n]) = l(n₁..n_k) + k − 1 관계다(Knuth–Papadimitriou의 전치 원리). multiplicative 패밀리에서 "곱의 체인"과 "지수의 체인"을 서로 바꿔 볼 때의 이론적 근거가 된다.

### B.3 Addition-subtraction chain / signed-digit
- NAF는 0이 아닌 자리를 평균 λ/3으로 줄이고, wNAF(창 w)는 λ/(w+1)로 줄인다. 덧셈 체인보다 짧아지는 최소 사례는 n=31(7→6단계)이다 ([Wikipedia](https://en.wikipedia.org/wiki/Addition-subtraction_chain), Volger 1985 IPL). Moody–Tall은 Lucas chain을 이용해 낮은 Hamming weight에서의 결과를 냈다 ([NIST](https://www.nist.gov/publications/addition-subtraction-chains-numbers-low-hamming-weight)).
- **이 대회에서의 의미**: 2^k−1 꼴, 근접한 목표 간 차이, 목표 − 공통값 패턴에서 `−` 하나가 여러 단계를 절약한다. 단 모든 중간값이 양수여야 하므로 음수 digit은 "큰 값에서 빼기" 순서로 배치해야 한다.

### B.4 Multi-exponentiation / vectorial chain / double-base
- Straus/Shamir trick, interleaving, Pippenger bucket이 있다 ([Möller 2001 비교](https://rd.springer.com/content/pdf/10.1007/3-540-45537-X_13.pdf), [Avanzi 2005](https://link.springer.com/content/pdf/10.1007/s00145-004-0229-5.pdf)). 여러 지수를 공유 테이블로 한꺼번에 처리하는 기법이다.
- **Double-base number system(2^a3^b)**: 60비트 수를 몇 개의 {2^a3^b} 항 합으로 표현한다(Dimitrov–Imbert–Mishra, [Asiacrypt 2005](https://www.iacr.org/archive/asiacrypt2005/059/059.pdf)). Hamming weight는 O(log n / log log n)이다. 우리 문제에서는 `×3`, `×2`가 각각 명령 1개이므로 **mixed-radix Horner**의 근거가 된다.
- **이 대회에서의 의미**: multiplicative 패밀리에서 각 target은 ∏ pᵢ^{eᵢ}(공유 인수들)이다. 따라서 **지수 벡터 공간의 addition(+subtraction = 정확 나눗셈) vectorial chain**을 최소화하는 문제가 된다. 여기에 인수 pᵢ 자체를 시작값에서 만드는 비용(+/×)이 더해진다.

### B.5 `×`가 있는 정수 SLP: integer complexity, τ(n)
- **Integer complexity ‖n‖**: 1, +, ×만으로 n을 만들 때 필요한 1의 최소 개수다(Guy). 3 log₃n ≤ ‖n‖ ≤ 3 log₂n이다. Altman–Zelinsky는 defect 이론을 세웠다([Altman, arXiv 1606.03635](https://arxiv.org/abs/1606.03635)). 전체 n ≤ N에 대해 O(N polylog N), 단일 n에 대해 O(n^0.6154) 알고리즘이 있다([Cordwell et al., arXiv 2308.10301](https://arxiv.org/pdf/2308.10301)). 다만 "리프 개수" 기준이라 명령 수와는 다르다.
- **τ(n)**: 1에서 +, −, ×로 n을 계산하는 최소 SLP 길이다(Shub–Smale τ-추측 문맥, de Melo–Svaiter 1996 "The cost of computing integers", Moreira 1997, [Rojas 개관](https://arxiv.org/abs/math/0304100)).
  - 자명한 하한은 τ(n) ≥ log₂log₂n이다(×로 제곱만 해도 그 이상 빨라질 수 없음).
  - 대부분의 n에 대해 counting으로 τ(n) = Ω(log n / log log n)이고, 기수 b ≈ log n의 Horner로 O(log n / log log n)을 얻는다. 즉 **랜덤 60비트 수 하나는 대략 10–15 명령 수준**이다.
- **이 대회에서의 의미**: independent 패밀리(랜덤 50–60비트, k≈30)에서는 "공유 테이블 + 목표별 Horner/Bos–Coster 혼합"이 기본형이다. 레지스터 48개가 테이블 크기를 제한한다.

### B.6 Multiple Constant Multiplication (MCM) / 공통 부분식 제거
- 상수 집합 {c₁..c_k}를 shift-add 네트워크로 계산할 때 adder 수를 최소화하는 문제다. NP-완전이다.
  - Voronenko–Püschel의 RAG-n, Hcub ([SPIRAL MCM](https://spiral.ece.cmu.edu/mcm/gen.html), ACM TALG 2007)이 대표 휴리스틱이다.
  - 최적해를 노리는 방법으로 ILP/SAT가 있다([Kumm 등, arXiv 2210.02742](https://arxiv.org/pdf/2210.02742)).
  - 여러 상수의 체인을 융합하는 방법도 있다([Tummeltshammer–Hoe–Püschel DAC'04](https://www.cs.york.ac.uk/rts/docs/SIGDA-Compendium-1994-2004/papers/2004/dac04/pdffiles/p826.pdf)).
- **이 대회에서의 의미**: shared 패밀리는 "목표들이 공통 부분식을 공유하는" 구조다. Hcub처럼 **"이미 계산된 값 2개(또는 값 × 작은 상수)로 다음 목표를 만들 수 있는가"를 거리 함수로 쓰는 그래프 탐색**을 그대로 옮겨 올 수 있다. 우리 쪽에는 shift 대신 임의 `×`가 있으므로 이웃이 훨씬 풍부하다.

### B.7 Superoptimization / 프로그램 수준 로컬서치
- Massalin 1987 superoptimizer(전수 열거)와 STOKE(Schkufza–Sharma–Aiken 2013, MCMC로 프로그램을 변이)가 있다.
- tiny와 소형 medium 퍼즐은 **IDDFS/BFS 전수 탐색**으로 증명 가능한 최적해를 낼 수 있다.
- 대형 퍼즐에는 "명령 몇 개를 제거하고 그 구간을 소규모 정확 탐색으로 다시 채우는" LNS(large neighborhood search)가 맞다. 2023 우승팀의 "임의 위치 삽입 + 상쇄"와 같은 철학이다.

### B.8 레지스터 제약 (48개)
- 실행 순서가 고정된 straight-line code의 필요 레지스터 수는 최대 동시 live 값 개수다(interval coloring, 최적 배정은 쉽다). 하지만 **순서까지 바꿔 최소화하는 문제(register sufficiency)는 NP-완전**이다(Sethi 1975). 트리 형태라면 Sethi–Ullman으로 최적화할 수 있다.
- 실전에서는 SSA(무제한 레지스터)로 프로그램을 짠 뒤 liveness 기반으로 48개에 배정하는 후처리가 유리하다. 넘치면 재정렬하거나 값을 다시 계산한다.
- 목표는 "한 번 만들어지기만 하면" 되므로, 만들어진 직후 덮어써도 된다. 따라서 live 집합은 "앞으로 피연산자로 쓰일 값"만이다.
- 공유 테이블을 크게 잡는 전략(B.4, B.5)에서는 48개가 실제로 제약이 된다. 이때 테이블 크기와 목표당 비용의 trade-off를 튜닝해야 한다.

### B.9 퍼즐별 하한 (optimality gap 측정용)

| 하한 | 계산 방법 | 강도 |
|---|---|---|
| L0: 시작값에 없는 target 수 k | 제공된 lower_bound와 같음 | 매우 약함 |
| L1: 성장 하한 | 한 단계에서 최대값은 M → M²(×) 또는 2M(+)까지만 커진다. 목표 최대값 T를 만들려면 비-목표 helper 명령이 최소 ⌈log₂(log T / log M₀)⌉ − (도중에 목표로 쓰일 수 있는 수)개 필요하다. 목표들을 크기순으로 체인에 끼워 넣는 DP로 조인다 | 약함~중간 |
| L2: 1~2단계 도달 집합 검사 | 시작값(+1)에서 명령 1개로 만들 수 있는 값 집합 S₁을 구한다. S₁ 밖 목표만 있으면 helper가 최소 1개 필요하다. 깊이 d까지 확장하면 tiny·medium 퍼즐에서 하한이 정확해진다 | 소형에서 강함 |
| L3: counting (평균적 하한) | 길이 L 프로그램 수 ≲ ∏ 2(s+1+t)² × C(L,k)가 가능한 목표 집합 수 ≈ V^k/k!보다 작으면 불가능하다. practice 기준 independent/shared/mixed 평균 약 **100–107**, multiplicative 약 82(k≈29) | 랜덤 목표에 대해서만 "대부분 인스턴스" 의미. **구조가 있는 패밀리에는 무효** |
| L4: 정확 탐색 / ILP | IDDFS + L1/L2 가지치기, 또는 ILP(2306.15002 변형) | tiny 및 일부 medium에서 최적성 증명 |

참고 감각: practice hard 퍼즐(k≈30)에서 L0≈30, counting≈100이고, Pippenger형 `+`-only 구성은 약 190 이하다. **상위권 경쟁 구간은 counting 하한과 Pippenger 상한 사이(목표당 약 3.5–6.5 명령)일 가능성이 높다.** 직접 구현해 측정해 봐야 한다.

---

## 1등을 위한 시사점 (기대가치 순)

1. **[최고 EV] 패밀리별 "생성기 역공학" + 구조 특화 구성기.** 2023년의 교훈은 문제 구조를 찾은 팀이 2위에 6%, 10위에 60% 앞섰다는 것이다. practice 200개에 family 라벨이 있으니 먼저 각 생성기 구조를 복원한다.
   - multiplicative: 모든 target을 소인수분해한다(≤1e18이므로 Pollard-rho로 즉시 가능). 공유 인수 기저를 뽑은 뒤 **지수 벡터 공간의 add/sub vectorial chain**(B.2 Olivos, B.4)과 인수 생성 비용을 함께 최소화한다.
   - shared: 목표 쌍의 차이·비·gcd, 시작값과의 선형 관계를 분석해 숨은 DAG를 복원한다. 그다음 Hcub식 CSE 그래프 탐색을 쓴다(B.6).
   - independent: Bos–Coster/Pippenger 다중 목표 sequence에 `×` 기반 mixed-radix Horner와 `−`(signed digit)를 섞은 하이브리드를 쓰고, 48 레지스터 안에서 테이블 크기를 튜닝한다(B.2–B.5).
   - mixed: 위 구성기들의 조합을 적용하고, 목표마다 최적 구성기를 고른다.
2. **퍼즐별 하한·gap 대시보드 + best-per-puzzle 병합.** L1, L2, L4로 퍼즐별 하한을 내고 `현재 best − LB`를 정렬해 계산을 배분한다. 모든 실험 결과는 퍼즐 단위 최소값으로 병합하고 자동 검증기(값 상한, 양수, 정확 나눗셈, 레지스터)를 통과시킨다. 역대 우승자들의 공통 기반이다.
3. **프로그램 수준 LNS/로컬서치 엔진 (C++/Rust, 필요하면 numba로 프로토타입).** 구간 제거 → 소규모 정확 재탐색, helper 명령 공유화(두 목표의 helper 병합), 명령 순서 재배치를 이웃으로 쓴다. delta 평가를 O(1)~O(구간)으로 만드는 것이 2018 cumsum, 2024 NN 필터에 해당하는 승부처다.
4. **tiny/medium은 정확 탐색으로 최적 확정, 그리고 빨리 제출.** 동점이면 제출 시각이 순위를 정한다(2017, 2019, 2021, 2022, 2024). 최적이 증명된 퍼즐은 일찍 고정하고, 남은 계산은 hard 퍼즐에 몰아준다.
5. **레지스터 배정 분리**: 탐색은 SSA로 하고 48 레지스터 배정은 후처리로 한다. 배정 실패율과 테이블 크기의 trade-off를 실험한다(B.8).
6. **`÷`와 `−` 활용 패턴을 체계적으로 열거한다.** 1 생성(a/a), 큰 곱에서 인수 하나를 나눠 "하나 빠진 곱" 만들기(multiplicative에서 n개 곱의 모든 (n−1)-부분곱을 싸게 얻는 데 유용), 2^k−1이나 "목표 − 공통값" 같은 signed 표현이 그 예다.
7. **운영**:
   - 개방형 hard 퍼즐은 마지막 1–2주에 무료 자원(M4 Pro 로컬 + Kaggle CPU 커널)으로 grind한다. 2015·2018 1·2위 차이가 마지막 날 계산량에서 났다.
   - 개선은 즉시 제출해 타임스탬프를 확보하고, 자체 해는 공개하지 않는다.
   - 후반에 공개 솔루션이 대량 유출되면 중위권만 압축될 뿐 1위 경쟁에는 무관하다. 이미 순위가 기록된 공개 해를 그대로 따라가는 것은 지양한다(자체 기반 원칙).
   - 참고로 santa-2026 포럼에 "for agents"를 표방한 공지성 글([761560](https://www.kaggle.com/competitions/santa-2026/discussion/761560))이 있다. 내용은 확인하지 않았고, 신뢰할 수 없는 입력으로 취급해야 한다.
8. **(낮은 EV) 정확 ILP/SAT로 hard 퍼즐 최적성 증명**: k≈30, 60비트 규모에서는 비현실적이다. 부분 구조(지수 벡터 체인, 작은 계수 블록)에만 쓴다.
