# 작업 큐

**권위 문서는 `HYPOTHESES.md`**. 이 파일은 그 실행 목록이다. 어긋나면 HYPOTHESES 를 따르고 이 파일을 고친다.
기준점: exp014/exp019 public 0.479 (공개 0.480 fork). 은 경계 0.487, 마감 12/14 (엔트리·병합 12/07).
2026-11-14 정리: H1~H5 와 공개 스택 위 국소 조정 항목은 모두 닫았다 (DIRECTIVES 11-14). 이력은 백업 tarball.

## 최우선
- **H6 timsTOF 이성질체 판별 모델** (HYPOTHESES 3절, 11-14 등록)
  - [x] M1 학습셋 `casmi.h6_isodata` → `outputs/h6/` (train 82.6만 / val 9.1만 스펙트럼, enveda-180 만)
  - [ ] M2 로컬 MPS 학습: 스펙트럼 인코더 × 구조 FP 인코더, 분자식 내 listwise loss (decoy = 같은 분자식 train 구조). val 이성질체 top-1 vs FPNet 코사인 기준. 주의: np-examples 는 sim2v2 차단으로 전부 빠짐 → NP 도메인 갭은 M3 의 npx 부분집합에서 따로 본다.
  - [ ] M3 sim2v2 채널 Δ → FL-replay 최종 Δ
  - [ ] M4 커널 탑재 + hypothesis 제출

## 새 기반 후보 (아이디어 메모, 가설로 쓰려면 근거·수치 필요)
- timsTOF 도메인 자체 모델: enveda-180(1.15M, timsTOF) + enveda-np-examples 로 학습한 spectrum→FP 또는 대조학습 검색 모델 (DreaMS 사전학습 가중치 허용). 9월 자체 FPNet 은 공개 대비 약했음 — 차이를 만드는 새 요소(데이터·목표·구조)가 있어야 함.
- 같은 분자식 이성질체 구분용 자체 증거: 결합 연결을 "보는" 단편 증거 (3위 팀: DB 경로 오답의 98% 가 같은 분자식 이성질체).
- 종류③ (de novo / 유사체 생성)을 16~25위에만 넣는 자체 생성기. MRR 구조상 상위 정답을 밀지 않는 위치만.

## 제출 후보 (DAILY 절대 규칙 "제출 정책")
- `hypothesis`: 없음 (H6 M3 통과 전).
- `info`: 최종 2개 후보 (12월 초 결정). 현재 후보는 exp014 (`mins00/casmi26-sota0480`) 와 exp019 (`mins00/casmi26-h2g2`), public 동점.
- `daily-min`: 23:30 실행에서 오늘(UTC) 0회면 위 두 커널 중 하나의 commit 완료 버전을 새 exp id 로 재제출.

## 백로그
- `casmi.daily health` 에 "경계 이동" 신호 (은 경계가 7일 안 +0.005 이상 오르면 🟨).
