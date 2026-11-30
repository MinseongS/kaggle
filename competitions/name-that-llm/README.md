# name-that-llm

https://www.kaggle.com/competitions/name-that-llm

| 항목 | 값 |
|---|---|
| 유형 | nlp-llm (짧은 텍스트 18-클래스 저자 판별) |
| 평가지표 | Balanced accuracy (클래스별 recall 평균). public/private의 클래스 구성이 서로 다름 |
| 마감 | 2027-01-13 23:59 UTC (팀 병합 마감일은 미공개) |
| 제출 형식 | 코드 대회: CPU/GPU 노트북 9시간 이하, 인터넷 X, `submission.parquet` (`id`, `model`). 외부 공개 데이터·사전학습 모델 허용 |
| 메달 지급 | 예 (Featured, $50k) |
| Best CV / LB | 0.5583 (e011, 자체 lite) / **0.691** (s023 = 공개 0.694 재현), 232위 / 5,839팀 (2026-11-14 21:10). 금 컷 0.737, 은 컷 0.690, 동 컷 0.684. 우리 기법의 LB 기여 0. 진행: H12(e029 커널), 다음 H6 |

상태: 2026-11-30 포기 (회고: insights/postmortems/name-that-llm.md)

## 데이터
- `train.csv`: 2,699개 지문, 150개 프롬프트 (`id`, `prompt_id`, `text`, `model`)
- `test.csv`: 숨은 재실행에서 약 4,000개. 학습셋에 **없는** 프롬프트에 대한 답변
- 지문 길이 40~250단어 (무작위)
- 라벨 18개:
  - OpenAI: gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra
  - Google: gemini-3.1-pro-preview, gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash
  - Anthropic: claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5
  - 기타: qwen3.8-max, glm-5.3, glm-5.3-flash, kimi-k3

## 외부 데이터 규칙 (H6 착수 전 확인·갱신할 것)
- Code Requirements: "Freely & publicly available external data is allowed, including pre-trained models". 규칙 §6: 공개·무료이거나 Reasonableness(비용) 기준.
- 호스트 답변: 직접 생성 데이터는 $5k 이내 허용(10-28), 비공개 가능(10-29), Kaggle Benchmarks proxy 쿼터로 학습 데이터 생성 금지(proxy로 만든 공개 데이터셋은 사용 가능), 테스트 간 관계 활용 허용(11-03).
- 우리 제약(DIRECTIVES 2026-11-07 H6 승인): **무료 티어 API만, 과금 없는 것만**. H6 M0에서 규칙 페이지를 다시 확인해 이 절을 갱신한 뒤 진행.

## 검증
- `prompt_id` 기준 GroupKFold (`src/cvlib.py`, 테스트 프롬프트가 학습셋에 없으므로). 프롬프트 의존 단계는 프롬프트당 2행(m2)으로 평가.

## EDA 핵심 (2026-11-04)
- 150개 프롬프트 × 18개 모델이 **정확히 1개씩** (claude-fable-5만 149). 클래스 완전 균형
- 길이 분포는 모델 간 거의 같음 → 길이로 구분 불가
- 형식 단서: Claude·GLM은 곧은 따옴표만, em dash 많음 / Gemini는 em dash 거의 0 / GPT·Kimi는 둥근 따옴표(’ “)
- 헷갈리는 묶음: Claude ↔ GLM, gemini-3.6/3.7/3.8-flash, gpt-5.5/5.6-*, kimi·qwen ↔ GPT
- 같은 프롬프트 답변끼리 1:1 매칭하면 0.34 → 0.44 (오라클, 18행 패널). 테스트는 프롬프트당 약 2행이라 LB에서는 손해

## 현재 계획 (2026-11-14, DIRECTIVES 11-14)
- 공개 0.694 재현(s023)은 LB 바닥 유지용 기준점일 뿐이다. 점수 개선은 **자체 기반** 가설로만: 1순위 H6(무료 티어 API로 호스트 형식 데이터 생성 → 봉인 검증 세트 → 자체 모델). 상세는 `HYPOTHESES.md`.
- 자원: Kaggle 무료 GPU + 로컬 M4 Pro 48GB, 무료 티어 API(과금 없는 것만).

## 제출 전략 (하루 5회, 채점 약 8시간)
- 우선순위: (1) 가설 검증 (2) 정보 가치(아직 LB 표본 없는 예측) (3) 21:10 실행에서 그날 UTC 0회면 best 커널 1회. 제출마다 EXPERIMENTS 메모에 `목적:` 1줄, 한 번에 변경 1개.
- +0.010 이상만 개선. 두 예측 차이 sd ≈ sqrt(f/1200) (f = 한쪽만 맞힌 비율). 같은 커널 재제출은 같은 점수(정보 0).
- 최종 2개 선택: public 순위보다 CV + LB 일관성 기준.
