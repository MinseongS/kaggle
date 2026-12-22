# 02 — 공개 노트북 · 디스커션 조사 (2026-12-01 기준)

출처: `kaggle kernels list/pull`(약 25개 노트북 정독), `kaggle competitions topics`(약 30개 스레드). 노트북은 실행하지 않고 텍스트만 읽음. 원본 덤프: `/private/tmp/claude-501/-Users-minseong-project-kaggle/6e73b224-6761-4ce5-afeb-33b8f13c27c0/scratchpad/santa_pub/` (휘발성).

## 0. 한 줄 요약

- **125,28x 플래토 = "공개 프론티어 머지"**: 모든 공개 노트북 출력·데이터셋의 프로그램을 퍼즐별로 replay → 최단 유효 프로그램 선택. 독자 알고리즘이 아니라 **수십 개 소스의 per-puzzle min**. 125,288(오늘)·125,289·125,290… 는 몇 시간 차이 스냅샷일 뿐.
- 프론티어의 실질 엔진 계보: **Tony Li 역방향 beam(191,867)** → konbu17 레지스터 인지 planner+재결합(142,940) → value-DAG LNS / CP-SAT(132k) → **값-집합 annealing (goodpjw2008 `triwalk`, Ross Wade `setwalk`)** + 대규모 CPU 팜(Su-YongAn 85스레드: 345퍼즐 -1,263) → 125,288.
- LB(11/30): #1 ghostmaxxx 123,400, #2 wata 123,410, #3 Amin Eb 123,786, #10 124,290, #17 124,521. 상위권은 Rudolph Prize 때문에 1위 유지에 필요한 만큼만 자동 제출 → **실제 최고점은 숨겨져 있음**.
- 리더 123,400 과의 차이 ≈ **3,900 (3.1%)**. 금 컷 124,521 과도 ≈ 770. 공개 쪽 공통 결론: "국소 다듬기·재결합은 소진, 남은 건 *코디네이트된 대형 재패킹*과 CPU량". 수확 체감 지수 ≈ −0.76 (Su-YongAn).

## 1. 공개 노트북 표

| ref | votes | 주장 점수 | 핵심 기법 | 재사용 |
|---|---:|---:|---|---|
| goodpjw2008/santa-2026-triwalk-live-annealing-lb-125-288 | 114 | 125,288 | **triwalk** (C++20): 상태=값 집합, swap/rebuild/anneal + 48레지 스케줄 annealer. 라이브 머지 | 공개 프론티어 전체(Hillside, ozertuu 등) |
| ozertuu/santa-2026-verified-frontier-lb-125-288 | 84 | 125,288 | 머지 + 자칭 "multi-engine"(helper LNS, cluster destroy, HiGHS free-order MILP, MITM). 실제 기여는 대부분 머지 | Su-YongAn(-1,263), Elias(-172), goodpjw(-168), Catalyst, Hillside, alexchilton … |
| asteriospanoras/santa-2026-lb-125-288-and-how-we-reached-here | 72 | 125,288 | **순수 머지 + 계보 분석**(frontier_events.csv). 자체 프로그램 0 | 데이터셋 `santa-2026-elf-programs-and-experiments` |
| ozertuu/santa-2026-multi-engine-frontier-lb-127-305 | 130 | 127,305 | 위와 동일 계열 이전 버전 | 머지 |
| asteriospanoras/santa-2026-best-public-score-dataset-fails | 107 | 134,185 | 가이드: 머지, graph rewrite, joint recipes, multiplier-frontier optimizer | 25개 소스 |
| konbu17/santa-2026-wider-dictionary-portfolio-163k | 84 | 142,940 | Tony Li beam의 leaf 확장(72/88) + 50세팅 포트폴리오, **레지스터 인지 cheapest-first planner(128 가상레지 계획→48로 압축)**, 1-step lookahead, tail 재해결, 다중 프로그램 재결합(ILP), exact MITM(≤7) | Tony Li, Mizero(cost-aware 할당) |
| tonylica/elf-calculator-with-register-reuse | 44 | 191,867 | **원조**: 타깃별 역방향 beam, `parent = child*factor ± atom` 축약, 0/1/2-step 사전, Belady류 레지 할당 | — |
| goodpjw2008/santa-2026-lns-cp-sat-recombine-lb-132-256 | 71 | 132,256 | value-DAG LNS: destroy(cone/그룹/shared helper) → repair(깊이≤3 hash 역연산, 깊이4 MITM, 깊이5 `X·Y±R` near-miss) → 스케줄. CP-SAT **free-order(레벨 변수)** 재결합 | 공개 프론티어 |
| viktorbarbarich/santa-2026-value-graph-lns-in-c-125-300 | 14 | 125,300 | C++ LNS: 랜덤 값+private cone 제거 → ≤2(가끔 3)개 새 값으로 MITM 수리, **동일 길이 수용(plateau walk)**, 확률적 +1~2 uphill, 재시작 시 새 머지 파일로. ~3 instr/32vCPU-h | 머지 |
| rosswade/santa-2026-value-set-walk-proved-127-984 | 18 | 127,984 | `setwalk`/`sa.cpp`: slack annealing(cap=best+0~2, 킥 ≤12), rotate(Thm4 cone 최단 재구성), **bit-parallel knockout(Thm5)**, 풀 재결합, GPU MITM. 하한·인증서(아래 3절) | triwalk 아이디어 |
| suyongan/santa-2026-elf-calculator-125303-programs-notes | – | 125,303 | **triwalk C++ 포트(2.2×)**를 85스레드×5머신에서 20–180s 짧은 잡으로, win-rate/CPU-h 스케줄러 + Thompson bandit, lineage(같은 길이/+1 대안) 재시작, GPU 윈도 재합성(Hcub식), CP-SAT 재결합. 345퍼즐 자체 개선. **실패 목록 상세** | triwalk, 공개 머지 |
| sefacicek46/santa-2026-hyperwalk-pollard-rho-lb-126-614 | – | 126,614 | HYPERWALK: 무제한 가열 annealing + 48레지 가드, Sethi-Ullman 스케줄+rematerialization, Pollard-rho `X±r=A·B` cone 재구성, 2-sink hub knockout. CO-BEAM 구성자(실패: frontier보다 15–20% 김) | triwalk |
| avazaku/elf-calc-backward-frontier-rewrite / live-range-compactor | 51/26 | 125,291 | 역방향 recipe 선택, 6~10 윈도 subset-DP 스케줄링(peak/누적 live 최소화), last-read 피연산자 치환, 공통 중간값 쌍 탐색 | ozertuu, Asterios 데이터셋 |
| nikhilkhetan/santa-2026-division-window-search | – | 125,301 | `T=A·B±C` 해시 조인, division window, cluster ruin&recreate, library annealing. 자체 기여 0 | 125,301 머지 |
| atakanaldemir/santa-2026-joint-recipes-for-large-puzzles | 32 | 135,492(자체만) | 자체 뱅크에 setwalk→triwalk cascade, scaffold exchange, multiplier-frontier optimizer | setwalk, triwalk |
| ishankarnick/santa-2026-frontier-programs-126-804 | 46 | 126,804 | 머지 + Wang Jakie value-graph search 20k 라운드 폴리시 | 머지 |
| alexchilton/rudolph-the-red-nosed-register-allocator | 37 | 126,677 | 자체 C++(2-step 사전 역방향 축약) + 머지, EDA, 과거 Santa 정리 | 머지 |
| georgymamarin/santa-2026-why-the-first-target-costs-8x-more | 19 | 프론티어 | 분석: 첫 타깃 ~31 instr(toolkit), 이후 ~4. **CP-SAT로 lineage 재결합 무익 증명(152/153)**. `bank.csv`(퍼즐당 ≤3개 +0~2 대안) | tracker 데이터셋 |
| b05204047elias/* (where-remaining-steps-hide, sub-127k-basin-autopsy 등) | 14–27 | 126,143 | 분석: backbone vs private cone, 50–60bit 퍼즐 88% 단일 basin("monoculture"), 가족 분류기 | 4 lineage |
| evgendvorkin/santa-2026-inside-the-elf-s-calculator | 63 | 125,291 | 교양형 아틀라스: 나눗셈 필수 174퍼즐, tiny 최적해, 관련 논문 | 머지 |
| yusuketogashi/santa-2026-lb-125-292-hourly-frontier-history | – | 125,292 | 시간당 머지 + `pool_programs.csv`(퍼즐당 ≤40 대안) + **`register_wall.csv`(1 짧은 값집합인데 48레지 스케줄 못 찾음)** | 머지 |
| hillsidecollective/hillside-open-frontier-verified | – | 125,289 | 머지 + crossover; LLM 에이전트 운영 | 머지 |
| 기타 pardheev/*, royalacecat/*, sacuscreed/public-merge, mizeroluckygall/* | – | 130–134k | 초기 머지/폴리시 (Mizero: 재계산 비용²/다음사용거리 eviction) | 머지 |

## 2. 플래토(125,28x)의 정체와 재현법

**알고리즘 = 공개 프로그램 퍼즐별 최소값 머지** (Asterios·ozertuu·triwalk·Hillside·Togashi·dennis6886 등 모두 동일, 1~3 instr 차이는 스냅샷 시점 차).

재현 절차:
1. 공개 데이터셋(`ozertuu/santa-2026-verified-programs`, `asteriospanoras/santa-2026-elf-programs-and-experiments`(`best_programs.csv`), `suyongan/santa-2026-elf-calculator-125303-programs`, `yusuketogashi/santa-2026-frontier-history-pool`, `georgymamarin/santa-2026-two-program-lineages`, `goodpjw2008/santa-2026-dag-lns-programs`, `alexchilton/santa-2026-rudolph-programs`, `hillsidecollective/santa-2026-elf-r27-frontier` …)와 노트북 output CSV(`id,program`) 수집.
2. 각 프로그램 strict replay: 48레지, 시작값은 r0..r(k-1), 미기록 레지 읽기 금지, 결과 ∈ [1, value_limit], `-`는 a>b, `/`는 정확, 모든 타깃이 어느 시점에 레지에 등장, ≤4096 instr, 셀 ≤128 KiB.
3. 퍼즐별 최단 유효 프로그램 채택 → 합계. (yusuketogashi 데이터셋 하나만으로도 ~125,29x.)

프론티어에 들어있는 프로그램을 만든 실제 엔진(현재 기준 영향도 순):
- **triwalk (goodpjw2008, Apache-2.0, 데이터셋에 `triwalk.cpp`)** — 현 프론티어 개선 대부분의 근원(Su-YongAn 포트 포함).
  - 상태 = 계산된 값들의 **집합**(순서·레지 무시). 집합 내 `a+b=c`, `a·b=c` 를 "triple"로 보고 둘이면 셋째 유도(차/몫 포함). 시작값으로부터 triple로 전체가 생성되면 유효.
  - **Swap**: ≥2개 triple에 참여할 값(하나는 자기 유도, 하나는 남 돕기)을 추가하고 불필요해진 값 제거. 집합의 모든 합/차/곱/몫 pair table 유지.
  - **Rebuild**: 한 값 + 그 값만을 위해 존재하는 것들 제거 → 남은 집합의 모든 pair 결과 + 곱 near-miss `A·B±R` 위에서 1~4개 새 값으로 재유도.
  - **Anneal**: 확률 2%→0.05% 로 유용한 값을 추가해 집합이 커지게 허용(프로그램이 일시적으로 길어졌다 새 구조로 붕괴). 옵션 예: `--rb 0.85 --deep 0.4 --pu0 0.02 --pu1 0.0005`.
  - **Schedule**: 후보마다 작은 순서 annealer로 48레지 적합성 확인.
- **setwalk/sa.cpp (Ross Wade, CC0)** — slack annealing + exact knockout(Thm5: 각 값 v에 대해 비트셋 ρ(v)의 최소 고정점; x 제거 가능 ⇔ 모든 타깃 ρ(t)의 비트 x=1) + 풀 재결합(값 합집합에서 greedy minimal closed subset).
- value-DAG LNS(goodpjw 구버전, Wang Jakie, viktorbarbarich), konbu17 planner, Tony Li beam(초기 골격).

운영 측면 공통 교훈(여러 팀 독립 보고):
- **"방금 바뀐 프로그램"을 즉시 재탐색**하는 것이 CPU당 수율 최고(신선 ≈ 10.7 vs 수렴 1.2 instr/h, ~9×). 첫 몇 번 walk만 값어치.
- 짧은 잡(20–180s) 다수 ≈ 긴 잡과 CPU-h 당 수율 동일. 동일 길이 대안(excess 0) 재시작 1.14%/run, excess≥2 는 0/359.
- triwalk annealing: 수렴 프로그램에서 ~9 instr/h(20코어 공유 머신, 11/25~11/27); viktor LNS ~3 instr/32vCPU-h; Ross Wade ~1 win / 수십 CPU-h.

## 3. 퍼즐 가족별 기법 · 하한

데이터(practice 200개 라벨): shared 51, mixed 48, independent 45, multiplicative 40, tiny 16. 레지는 모두 48. `lower_bound` 컬럼 = |T∖S| (자명 하한)일 뿐. scored 1000개의 가족은 숨김 → 공개 분류기(Ross Wade: 1000-smooth ±20 비율 / `T=qB+r` 숨은 베이스 / 시작값 크기; 다른 팀 KNN 92% LOO)로 추정: independent ≈ 180–242, tiny 16, medium ~107.

| 가족 | 생성 특징 | 프론티어 비용 | 통하는 기법 |
|---|---|---|---|
| independent | 시작값 수백~수천, ~30개 같은 크기(span ~3bit) 랜덤 타깃, 이웃 관계 없음 | 6.7–7.1 instr/target, 점수의 ~36%. 7.06 bit/step (counting floor 대비 1.86×, 추정 헤드룸 ~17k) | 큰 공유 "toolkit"(작은 상수, 2의 거듭제곱 사다리, 중간 크기 곱) + 타깃을 `A·B±C`(nudge)로 마감; 93% +/− 로 마감 |
| shared | 숨은 베이스 B에 대해 `T=qB+r`(작은 q, 작은 r), 근접 타깃 클러스터(차이 수백) | ~4 instr/target | 베이스 하나 만들면 이웃은 1–2 instr. toolkit이 오히려 큼, 이득은 첫 타깃 이후 |
| multiplicative | 1000-smooth 수 ±20 근처, ~38bit, 넓게 퍼짐 | 저렴 | 비슷한 크기 두 값의 곱/합으로 마감(피연산자 bit gap 중앙값 7.5) |
| mixed | 혼합 | 중간 | 이득 대부분이 첫 타깃 전 toolkit 축소(11/22 night lineage: toolkit −6) |
| tiny (L≤64) | 1–4 타깃 | 총 57 | **BFS로 최적 증명 완료**(Ross Wade Thm2; 샘플 166 대비) |

하한·최적성 논의:
- 자명 하한 Σ|T∖S| = **26,898**.
- Counting floor (Ross Wade Thm1, 랜덤 타깃 가정): instr i 전 ≤ s+i 값 → 가능한 instr 수 ≤ (s+i)(3(s+i)+1); `C(K+s,n)·Π ≥ C(L,n)` 최소 K. 합계 **≈ 91k**. 비트 기반 거친 버전(≤13.2 bit/instr) **≈ 89k**. 단, 구조 있는 가족은 이 바닥을 뚫을 수 있고 랜덤은 못 뚫음. 실제 효율: 리더 ~8.2 bit/instr, 공개 ~8.0.
- Su-YongAn 경험식: 성숙한 풀(N값)에서 새 랜덤 타깃 비용 ≈ `log2(t)/log2(0.5·N) − 1`. 어떤 recipe 클래스도 못 이김 → 남은 건 공유 패킹.
- 인증서: (a) 프론티어 모든 private cone(≤4 새 instr)은 이미 최적(Thm4 MITM 완전성); (b) dead code·재계산 0; (c) 공개 lineage 합집합 위 CP-SAT 재결합 → 152/153, 1000/1000 퍼즐에서 더 짧은 조합 없음. ⇒ **개선은 기존 어느 프로그램에도 없는 값이 필요**. 실제 개선 1회 = 중앙값 ~23–36개 값 교체해 1 instr 절약, 새 값의 87%가 처음 등장, 절약되는 건 주로 작은 상수(<4096, 78%).
- 일반화 문제는 48레지 고정에서도 NP-complete(해밀턴 경로 환원, 토픽 760326). 실질 의미는 없음.
- 레지스터 벽: 270–329개 퍼즐이 peak 48에서 점수의 ~42–50% 보유, 그곳 6.5–6.75 instr/target vs 그 외 3.6. `register_wall.csv`: 1 짧은 값집합이 있으나 51–55 live 필요 → 아직 아무도 스케줄 못 함. 펜스 제거 후 수리는 0 win(재계산이 절약분과 동일).
- "Planted maze" 실험(Vicius): 정답 아는 합성 퍼즐에서 triwalk가 큰 퍼즐(≥94 instr)의 1/3에서 최적의 1.42–2.02×에 70분 갇힘 → **시작점(basin) 의존성 큼**, 실제 퍼즐 평균 ~127 instr 구간이 정확히 그 영역. 즉 공개 프론티어가 전역 최적에서 멀 수 있다는 간접 증거.

## 4. 디스커션 발견

규칙/메트릭:
- 시작값은 r0..r(k−1), 나머지 r(k)..r47 은 비어 있음(읽으면 무효). 타깃은 덮어써져도 한번 등장하면 인정. 타깃 순서 무관.
- 프로그램 ≤4096 instr, 셀 ≤131,072 bytes, 하나라도 무효면 파일 전체 거부. **public/private 분리 없음, LB = 로컬 replay 합계** (여러 팀 확인).
- 상금 재현성(B.7.a.i): 장기·멀티머신 탐색의 재현성 기대 수준 질의(762586) — 호스트 답변 없음. 체크포인트 기반 재생성 허용 여부 질의(760426)도 미답.
- 라이선스(760527): 수상자는 제출물·생성코드에 CC BY 4.0/Apache 2.0 부여 필요. 라이선스 불명 공개 프로그램을 포함해도 되는지 질의 — 호스트 답변 없음. 공개 머지는 대부분 Apache-2.0/CC0 소스만 사용.
- 벤치마크 데이터셋: `yusuketogashi` "Real Improvement Benchmark" — 실제 공개 개선 248쌍(before/after; 201개가 1 instr 절약, 값 중앙값 37개 교체). 엔진 비교용으로 유용(공개 annealer 300s로 97개 중 0–3개 재발견).
- value_limit 이 최대 타깃 바로 위(헤드룸 ~1bit; 174퍼즐은 최대 타깃 > 90% limit) → overshoot 후 빼기 거의 불가, 고비율 타깃은 곱 마감 불가(+,−,÷만). 타깃/limit 비율 높을수록 비용 ×2.6.
- 나눗셈: 174 scored 퍼즐에서 최소 1회 필수(gcd/패리티 클래스 밖 타깃). 마감 연산으로는 거의 안 쓰임(1%), 81% 마감은 "곱 + 작은 보정"(단 Vicius는 이것이 엔진 유전 흔적일 수 있다고 반박).

리더/상위권 힌트:
- "기법보다 CPU" — 前 #1(Yashas) "1k CPU-h 썼다", Amin Eb "3,000 크레딧", ghostmaxxx/wata 등 상위는 침묵. wata(AHC 운영진) #2 123,410.
- "모든 에이전트(Claude/Codex/Gemini)가 다른 걸 찾는다" — 다중 엔진/다중 lineage 하베스트가 수준을 결정(Su-YongAn 결론과 일치).
- **상위권은 실제 최고점을 숨김**: "Rudolph Prize"(최장 1위 유지 상)를 위해 누가 움직이면 1위 유지에 필요한 만큼만 자동 제출하는 "padding submission" 운영(Amin Eb·Yashas·KaizaburoChubachi 확인, 762023). ⇒ 리더 123,400 은 상한일 뿐, 실제 최고는 더 낮을 수 있음.
- 가족 구조 힌트(Pardheev): 여러 가족에서 타깃이 `m·a_i·a_j + e` (숨은 "atom" 몇 개) 꼴 → atom 곱을 먼저 만들어 탐색 시드로 쓰면 크게 도움. (반면 Yusuf Pisan은 "atoms 모델" 무익 보고 — 프론티어 단계에선 이미 흡수된 듯.)
- 개선 속도: 공개 프론티어 절약량 11/19–23 9,848 → 11/24–29 1,845. 변화 직후 1시간 내 재개선 확률 11.7% vs 기본 0.71%/h(16×).
- 타깃 순서 무관 확인(760153): 데이터 페이지의 "increasing order"는 CSV 정렬일 뿐.
- 1·2위 제출 타이밍 협조 의혹 스레드(762023), 유출 2건(tkm2261 자진 공개 노트북, Amin Eb 127,539 파일 GitHub 노출) — 일부 머지는 leakage 출처 제외.
- 공개 측 거리 추정: 공개 프론티어는 리더보다 ~2.3–3.1% 뒤(Yusuf Pisan 126,610 시점 2,960). 리더가 최적에서 얼마나 먼지에 대한 정량 주장은 없음; counting floor 91k 는 비구조 랜덤 가정이라 실 하한 아님.

실패한 것(여러 팀 독립 측정 — 반복 금지 목록):
- 공개 프론티어 위 peephole/윈도 superopt(≤10 instr, +2 중간값): 0. 깊이≤5 MITM/Pollard-rho 단일 타깃 재구성: 0 (50–60bit에서 2-step 값이 너무 희소).
- CP-SAT/MILP 재결합(공개 lineage, 900개 아카이브, 1-step bridge 확장은 미해결 규모): 0.
- e-graph/equality saturation, SAT/SMT 정확 합성, GPU walk(1 GPU ≈ 0.5–2.3 코어), 더 깊은 GPU beam(10× 컴퓨트당 0.8): 무익.
- 새 constructor(fresh build)로 처음부터: 프론티어보다 5–20% 김; +4~+12에서 walk 하강 54 lineage 0 win.
- 타깃 일부 제거 후 재삽입, 상수 금지 kick, 동일 길이 재구성 기반 annealing, 한 퍼즐에 320 core-h 집중(scored_0051): 0.

## 5. 갭 — 아직 공개적으로 안 하는 것 (※ 본인 판단)

1. **[판단] 대형 퍼즐 전역 재구성(global rebuild) + 다양한 basin에서 시작**: planted-maze 결과상 ≥94 instr 퍼즐의 1/3이 1.4–2×에 갇힘. 공개 프론티어는 사실상 단일 계보(Tony Li beam → walk)이며 50–60bit의 88%가 단일 basin. 완전히 다른 구성자(예: 가족별 생성 구조를 역추정한 constructor, 다른 toolkit 설계: 2^k/3^k 사다리, 혼합 진법, 퍼즐별 최적 "기저 집합" 선택)로 만든 여러 시드 → triwalk류 장시간 annealing. 공개는 "fresh build가 5–20% 김"에서 멈췄고, 그 시드를 walk로 충분히 오래 내린 대규모 실험은 없음(54 lineage가 전부).
2. **[판단] toolkit(첫 타깃 전 ~22–31 instr, 점수의 ~23%) 전용 최적화**: 첫 타깃 이후 타깃당 ~4 instr인데 toolkit은 퍼즐마다 거의 일회성. "어떤 작은 상수 집합 C가 모든 타깃의 `A·B±c` 마감을 최소화하는가"를 집합 커버/ILP로 직접 풀고 toolkit만 교체 → walk. 공개에서 toolkit을 독립 결정변수로 최적화한 사례 없음.
3. **[판단] 레지스터 벽 정확 스케줄러**: 1 짧은 값집합이 존재하지만 51–55 live로 실패하는 사례가 공개 데이터셋에 있음(`register_wall.csv`: scored_0002, 0168, 0258, 0744, 0762, 0774 — 스케줄만 되면 즉시 신기록, 다만 Su-YongAn은 "재계산 비용 = 절약분"으로 0 win 보고). 프론티어 퍼즐 ~30%가 peak 48. 재계산(rematerialization)까지 포함한 **CP-SAT/DP 기반 "값집합→48레지 + 최소 재계산" 정확 스케줄러**와, walk 목적함수에 live 압력을 직접 넣은 버전(정확한 정수 비용)은 없음(HYPERWALK이 휴리스틱으로만).
4. **[판단] shared/multiplicative 숨은 생성 구조의 명시적 복원**: `T=qB+r`의 B, smooth 수의 소인수 기저를 퍼즐별로 정확히 복원해 해석적 최소 프로그램(베이스 1회 + q·B 사다리 공유)과 비교. 공개는 분류 특징으로만 사용.
5. **[판단] 다엔진·다계보 하베스트 자체**: 상위권 공통 패턴은 "엔진 다수 × lineage 다수 × 변경 직후 재탐색 × 대량 CPU". 무료 자원(M4 Pro + Kaggle CPU) 제약에서는 퍼즐 우선순위(신선도·win-rate/CPU-h 밴딧)를 공개보다 더 공격적으로 운영하는 것이 현실적 레버.
6. **[판단] MCM(Hcub, Voronenko & Püschel 2007) 식 "누적 이득" 구성자**: 다음 중간값을 남은 모든 타깃까지의 거리 감소 합으로 고르는 처음부터의 공동 구성. 토픽 760300이 소개했으나 공개 구현은 Su-YongAn의 GPU 윈도 재합성(초기 7–16 instr/GPU-h 후 ~1)뿐. 전체 퍼즐 구성자로 + 장시간 walk 조합은 미시도 → 1번(다른 basin 시드)의 구체적 후보.
7. **[판단] 1-step bridge 포함 재결합의 근사 해법**: 정확 CP-SAT는 3,300값 그래프에서 미수렴. LNS/heuristic(예: bridge 후보를 "≥2 기존 값에 1-op로 닿는 값"으로 제한 + 국소 ILP)은 미시도로 보임.

### 12-11 00:43 동향 (I-21, 바닥 125,145→124,816, −329 / 5일)
- 상위 공개: goodpjw2008 "Deep Rebuild Annealing" 124,816, 포트폴리오 머지 다수, "Cut & Regrow value-set search", register allocator 노트북. 깊은 rebuild + 값집합 절단·재성장 쪽으로 공개 엔진이 진화 중.
- 우리 가설 재점검: vwalk TR(뼈대 값 겨냥 교체)과 같은 방향이지만 공개는 다값 rebuild 깊이로 간다 → E 엔진 다음 이동은 "다값 동시 절단+재성장"이 맞는지 벤치로 확인.

### 12-17 21:00 동향 (I-21, 바닥 124,758→124,424, −334 / 5일)
- 공개 다수가 124,424 수렴(포트폴리오 머지, "Register Wall Atlas", register allocator, Deep Rebuild Annealing, Cut & Regrow). 반면 #1 122,044→119,579(−2,465), 금 123,563→122,754: **상위권이 공개와 다른 기법으로 크게 분리** — 공개 국소 엔진 계열 밖의 기반 차이가 있다는 신호.
- 우리 가설 재점검: 상위 분리는 H5(다른 basin 시드/구성기)·레지스터 벽 해소 계열 가능성. E 엔진 미세 변형보다 D 트랙 조기 착수 필요성↑ — 사용자 판단 요청 항목에 추가.

### 12-21 23:17 정밀 정찰 (바닥 124,161 / 공개 최신 124,151~124,159, #1 119,366)
- **omralinovtllama `20 Dead Ends, Measured` (12-21)**: 로컬 리라이트 11종 전부 0점(CP-SAT로 4,299개 구역·820개 hidden atom 지역 최적 증명, rematerialization도 74~88스텝 벽 유지로 0점). 실제 절약의 **51%**(≥5줄 절약의 **77%**)가 기존 해와 겹침 `<50%`인 **새 계보(new lineage)**에서 발생. 결론: 가장 유망한 열린 방향은 **공유 중간층을 설계하는 백지 생성기 + 폴리싱**(자기들은 바닥 +3%까지 도달).
- **goodpjw2008 `Deep Rebuild Annealing` (12-18) & `Gap-Guided GPU Rebuild` (12-21)**:
  - 12/05 이후 거의 모든 자체 이득이 **GPU 전수 탐색 Deep Rebuild 2종**에서 발생: ① **(2,2) split** `X = d1 ∘ d2` (각 ≤2스텝, Bloom filter 제안→CPU 검증), ② **Horner chain** `X = ((s ∘ c) ∘ b) ∘ a`.
  - **타깃 선별 돌파구(Published Lengths Map)**: 타 팀이 공개한 퍼즐별 길이(`liuzewen123` 124,053, `mfurkanyumsak` 124,138, `pawekonrad` 124,305, `yashashmathur01` 124,319)와 바닥을 비교해 **더 짧은 해 존재가 증명된 퍼즐**에만 집중 → GPU 성공률 **1.6×**.
  - **크기 벽**: `100~149줄`에서는 1,000회당 1건 발견되나 `200줄+`(88%가 peak 48)은 스케줄 실패율 86~100%로 **1,000회당 0건**.
- **로컬 바닥 스냅숏 `12-18 → 12-21` 해부(80퍼즐 −155점)**: 상위 개선 대부분이 `L=130~160, mb=40~49, rp=34~45` 비-벽 구간이며 `Jaccard 0.004~0.19`의 새 계보(`0194` −6, `0157` −5 `J=0.004`, `0934` −4, `0384` −3).
- **디스커션(766739, 765952)**: `Meow!` "하루 33,000 코어-시간 투입". 상위권은 알고리즘 돌파구 + 대규모 컴퓨트(GPU/멀티코어) 결합.
