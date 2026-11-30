# 01. 대회 사실 · 외부 데이터 규칙 · 선행 연구 (자체 기반 설계용)

2026-11-14 압축본 (원래 01 선행 연구 + 02 대회·디스커션 조사, 9/28 기준). 원문은 `~/kaggle-md-backup-20261114.tar.gz`.

## 1. 대회 사실 [호스트]
- 분자당 MS/MS 1~16개(중앙 3) → SMILES 최대 25개 순위. 분자 단위 집계. MRR@25, RDKit 2026.03.3 tautomer canonical → InChIKey14 일치 (입체·토토머 무시).
- 숨겨진 test 약 400분자 / 1,500 스펙트럼, **전부 Bruker timsTOF**, 질량 157~1,159 Da (중앙 348). adduct 10종. 분자식·후보 리스트 미제공, CCS 없음. 보이는 test.parquet 는 train 에서 뽑은 예시라 분포 근거가 아님.
- 클래스: ① 공개 라이브러리 수록 ② 스펙트럼 없음, PubChem/COCONUT 수록 ③ 어디에도 없음. 커뮤니티 LB probing 추정 16% / 45% / 39%.
- train 2.5M 스펙트럼 / 27.6만 구조. timsTOF 는 **enveda-180** (115만, 합성 drug-like) 과 **enveda-np-examples** (1,151 / 250 천연물, test 와 같은 장비·파이프라인) 뿐.
- 주의: train 의 `inchikey14` 는 tautomer canonical 이 아님 (NP 4.4% 불일치) → dedup·매칭은 metric 키로. 파싱 불가 SMILES 가 섞이면 제출 전체 0점 사례. Enveda adduct 라벨은 깨끗, 라이브러리 쪽은 formate 오라벨 다수.

## 2. 외부 데이터 · 모델 허용 [호스트 디스커션]
- 허용: MassSpecGym 및 그 학습 permissive 모델(ICEBERG MSG, MIST), train 으로 학습한 공개 가중치, PubChem 구조, COCONUT 2.0, CFM-ID 4 기본 가중치, Enveda-180 Zenodo 원본, 외부에서 학습 후 가중치 반입, GeMS/DreaMS.
- **불가**: NIST, METLIN, 장비사(Thermo/Bruker/SciEx) 라이브러리와 거기서 학습한 가중치. 상업 이용 금지 라이선스는 수상 불가.

## 3. 커뮤니티 교훈 (자체 기반 설계 시 고려)
- DB 경로 오답의 약 98% 는 **같은 분자식 이성질체** 혼동 (3위 팀) → 결합 연결을 보는 증거가 레버. ChEBI/LIPID MAPS/NPAtlas 는 PubChem∪COCONUT 위 커버리지 추가 없음.
- "정답을 DB 에서 지웠다 복원"식 novel 시뮬레이션은 도달률을 약 3배 과대평가. curated-DB 멤버십 플래그는 holdout 에서 좋고 LB 에서 해로움. 풀 출처 피처는 누수(가짜 0.94).
- PubChem 전체 이성질체로 풀 확장 → 악화 (decoy 희석). gated/꼬리 슬롯만 안전.
- de novo 후보는 MRR 구조상 상위 정답을 밀면 손해 → 하위 슬롯에만. "정답이 풀에 없음" 게이트 AUC 0.63 으로 약함.
- GBDT 시드만 바꿔도 holdout ±0.007, 같은 노트북 재제출 ±0.006.

## 4. 선행 연구 (2023~2026, MassSpecGym 기준)
- 검색 hit@1: MIST 14.6%, JESTR 15.6%, MARASON(구조→스펙트럼 시뮬 + 검색) 34.0% (분자식 후보), FraGNNet 31.9%. de novo 현실적 top-1 약 3~11%.
- **평가 함정** ("MassSpecGym in the Wild", 2026-06): MIST 배치 padding 버그로 약 20%p 부풀림 (MolForge 31.8% → 10.7%), non-canonical SMILES·PubChem 순위 편향만으로 높은 hit@1 가능 → 논문 수치는 절반 할인.
- 쓸 수 있는 가중치: DreaMS (116M, MIT, Zenodo 10997887, 스펙트럼 임베딩), ms-pred ICEBERG/MARASON (MIT, MSG 가중치), MIST/DiffMS (Zenodo), BUDDY·MIST-CF (분자식). CSI:FingerID 는 웹서비스라 오프라인 불가.
- 대부분 Orbitrap/QTOF·[M+H]+ 학습 → **timsTOF 10종 adduct 도메인 갭**. enveda-180 + np-examples 로 적응하는 것이 차별점 후보.
- 과거 CASMI: 방법 간 consensus 가 개별보다 강함, 유명도 prior 가 top-1 을 30% → 70% 로 올림 (CASMI 2016).

## 5. 우리 쪽에서 확인된 것
- 9월 자체 파이프라인 (prvsiyan 계열 포팅, 누수 없는 ranker + 자체 FPNet h1): CV 0.427 / LB 0.322. 구조는 `research/04-pipeline-analysis.md`.
- ICEBERG 재정렬은 MSG 학습 분자에서만 이득 (미학습 +0.001). panel 250분자는 유명 NP 편향 (prior 만으로 0.97).
- 공개 0.480 은 pop prior(유명도)가 최대 레버, 0.487 은 외부 측정 라이브러리 1위 승격 overlay. 요약은 `README.md`.
