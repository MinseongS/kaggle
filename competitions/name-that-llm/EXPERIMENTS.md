# Experiments

| date | exp | change | CV | LB | note |
|---|---|---|---|---|---|
| 2026-11-04 | e000 | char_wb(1-5)+word(1-2) TF-IDF + LR(C=10), GroupKFold(5, prompt_id) | 0.3434 | - | 계열(family) 정확도 0.707 |
| 2026-11-04 | e000h | e000 + 프롬프트별 Hungarian 매칭 (정답 prompt_id 사용, 오라클) | 0.4438 | - | 오라클 그룹 매칭 +0.10, 테스트 그룹은 TF-IDF 군집 ARI 0.93로 복원 가능. |
| 2026-11-04 | e001 | TF-IDF char1-5+word1-2, LinearSVC(C=0.3, balanced), train only | 0.3426 | - | m2 0.340. +sinkhorn 0.346 |
| 2026-11-04 | e002 | e001 + Open Pool v12 2500/label (match_weight 샘플링, pool_w 0.5) | 0.4708 | - | m2 0.472, 풀 학습 모델은 CV가 LB보다 높게 나온다. |
| 2026-11-04 | e003 | Qwen3-1.7B-Base 고정, 레이어별 mean-pool + LR (train only) | 0.3952 | - | 레이어 2가 최고·마지막이 최저, 레이어 2,4,6,20 concat 0.4141. |
| 2026-11-04 | e004 | blend e001 + e003(2,4,6,20), log-prob 가중 2:1.75 (train only) | 0.4404 | - | m2 0.442. sinkhorn 효과 없음 |
| 2026-11-04 | s001 | 공개 0.667 노트북 (zbigniewkirchner) 그대로 재현 제출 (kernels/pub667, mins00/ntl-pub667 v1) | - | 0.663 | 기준점. 재실행 약 8시간. 원본 공개 0.667과 노이즈 범위 안 |
| 2026-11-04 | s002 | ntl-lite: e002 + 전체 sinkhorn (kernels/lite, CPU) | 0.4816 | 0.436 | CV-LB 차이 -0.046 (풀 학습 모델 보정치) |
| 2026-11-04 | e005 | Qwen3-1.7B 임베딩(레이어 2,4,6,20) + LR, train + 풀 2500/label | 0.4804 | - | m2 0.471, +sinkhorn 0.497. 풀 학습 |
| 2026-11-04 | e006 | blend e002 + e005 (log-prob 1:1) | 0.5356 | - | m2 0.537, +sinkhorn 0.538. 두 멤버가 잘 보완됨 |
| 2026-11-04 | s003 | ntl-lite2 v2: e006 + 전체 sinkhorn (kernels/lite2, T4) | 0.5382 | 0.504 | CV-LB 차이 -0.034. v1은 레이어 인덱스 버그(14 vs 20)로 폐기, 제출 안 함 |
| 2026-11-05 | e007 | e006 후처리 비교: 없음 / 전체 sinkhorn / 부분 sinkhorn, 균형·불균형 m2 컷 | 0.5379 (부분, 균형) | - | 전체 sinkhorn은 불균형 테스트에서 −0.035 위험, 부분 sinkhorn이 안전. |
| 2026-11-05 | s004 | ntl-lite3 v1: lite2와 같고 전체 sinkhorn → 부분 sinkhorn(0.3, prior 0.35) (kernels/lite3) | 0.5379 | 0.503 | s003과 같음, public에서 전체/부분 sinkhorn 차이 없음. |
| 2026-11-05 | e008 | e002 TF-IDF SVC, 풀 2500 → 6000/label | 0.4923 | - | m2 0.497 (+0.025 vs e002). +sinkhorn 0.503. 학습 약 12분 |
| 2026-11-05 | e009 | blend e008 + e005(풀 2500 임베딩) 1:1 | 0.5445 | - | m2 0.5425 (e006 대비 +0.009, 경계선). 임베딩도 6000으로 늘려야 판단 가능 |
| 2026-11-05 | s005 | pub667 + lite2 확률 log 가중 0.12 (kernels/main) | - | 0.655 | 기준 s001 0.663 대비 −0.008, 하락 방향. |
| 2026-11-05 | e010 | e005 임베딩 head, 풀 2500 → 6000/label (`src/embed_extend.py`로 새 59,107행만 임베딩) | 0.5197 | - | m2 0.514 (+0.039 vs e005). +sinkhorn 0.530 |
| 2026-11-05 | e011 | blend e008 + e010 (둘 다 풀 6000, 1:1) | 0.5583 | - | m2 0.556 (e006 대비 +0.023, 명확한 개선). +전체 sinkhorn 0.560 (m2 0.549) |
| 2026-11-05 | s006 | ntl-lite4: 두 멤버 모두 풀 6000/label (kernels/lite4) | 0.5583 | 0.510 | s004 대비 +0.007 (미달), CV-LB 차이 −0.048로 커짐. |
| 2026-11-05 | s007 | ntl-main v2: s005와 같고 mine 가중 0.12 → 0.25 (kernels/main build.py MINE_W) | - | 0.641 | mine 가중을 올릴수록 단조 하락 → lite 혼합 방향 종료. |
| 2026-11-05 | e012 | e011 blend 가중 스캔 (TF-IDF 0.3~0.7) + 길이/계열 분해 | 0.5605 (w0.4) | - | 가중 차이 무의미, 오류는 짧은 지문·계열 내부(58%)에 몰림. |
| 2026-11-05 | e013 | 계열 전용 LR head (Qwen3-1.7B 임베딩) 를 e011 계열 내 확률에 혼합 | 0.5583 (a=0) | - | 최대 +0.002, 같은 특징으로는 효과 없음 → 병목은 특징. |
| 2026-11-06 | s008 | 공개 0.672 ozertuu dual-svc v5 재현 (kernels/ozer672) | - | 0.668 | 기준점 갱신 (공개 0.672 재현 범위). |
| 2026-11-06 | s009 | ozer672 + sinkhorn_target_mix 0.35→0.50 | - | 0.669 | s008 대비 +0.001, 효과 없음. |
| 2026-11-06 | s010 | 공개 m4-apex 그대로 (ozer672 손잡이 4개 변경) | - | 0.669 | s008 대비 +0.001, 효과 없음. |
| 2026-11-06 | s011 | ozer672 + `--atlas_w` 0.22 → 0.30 한 가지 (kernels/ozer672-atl030 v1) | - | 0.668 | 기준 s008 0.668과 같음 (효과 없음). ATLAS 비중 증가 |
| 2026-11-06 | s012 | ozer672 + `--sinkhorn` 0.30 → 0.20 한 가지 (kernels/ozer672-sk020 v1) | - | 0.666 | −0.002, 손잡이 연속 4회 노이즈 → 손잡이 튜닝 방향 종료. |
| 2026-11-06 | e014 | 부분 sinkhorn 손잡이 스캔 (src/sk_scan.py) | 0.5636 (s0.6,ρ0.8 균형) | - | 전체 범위 차이 ≤0.006 → sinkhorn 손잡이는 점수 레버가 아님. |
| 2026-11-07 | s013 | 공개 areeb670 그대로 (ozer672 + DeBERTa 멤버 + 손잡이) | - | 0.670 | 기준 s008 대비 +0.002, 노이즈. |
| 2026-11-07 | s014 | ozer672 + DeBERTa-v3 분류기 멤버만 (w 2.2, 손잡이는 기준 그대로; kernels/ozer672-debcls v1) | - | 0.665 | 새 멤버 단독 −0.003, 효과 없음. |
| 2026-11-07 | s015 | ozer672 + ModernBERT 분류기 멤버만 (kernels/ozer672-mbert) | - | 0.664 | −0.004, 인코더 멤버 방향 종료. |
| 2026-11-07 | s016 | s013 `mins00/ntl-areeb670` v1 그대로 재제출 (push 없음) | - | 0.670 | 목적: 노이즈 측정. s013과 정확히 같음 → 같은 커널 재제출은 정보 0. |
| 2026-11-07 | s017 | s008 `mins00/ntl-ozer672` v1 그대로 재제출 (push 없음) | - | 0.668 | 목적: 노이즈 측정. s008과 정확히 같음 (s016과 같은 결론). |
| 2026-11-08 | e015 | H2 likelihood 지문: 채점기 4개 × 특징 11, train 2,699행 (src/likfeat.py, likeval.py) | 0.1823 (lik LR 단독) | - | 쌍 승률은 통과했으나 랩 +0.0019 → H2 기각. |
| 2026-11-08 | e016 | H2 후속: 계열 내 조건부 재정렬 (src/likcond.py) | 0.6576 (C0.1, blend0.5, lik) | - | 대조군 대비 +0.0008 → 공개 LoRA가 이미 같은 정보를 가짐. |
| 2026-11-08 | e017 | F2 fold별 출처 감사 + leave-one-source-out (src/f2_audit.py) | 0.4645 (base) | - | 부분 신호뿐이고 셀 크기 교란과 구분 불가 → 보류 후 11-14 닫음. |
| 2026-11-08 | s018 | s013 `mins00/ntl-areeb670` v1 그대로 재제출 (push 없음) | - | 0.670 | 목적: 하루 최소 1회, s013과 같음. |
| 2026-11-08 | e018 | H1 약한 5라벨 풀 가중 재조정 (src/h1_curate.py, 변형 a/cell/row/kg × seed 3) | - | - | bacc +0.003 이하, 약한5 +0.014 → H1 기각. |
| 2026-11-09 | e019 | H4 테스트 pseudo-label 재학습 시뮬레이션 (src/h4_pseudo.py, q0~q50 × seed 3) | - | - | bacc −0.020~−0.041, 오류가 약한 라벨에서 강화 → H4 기각. |
| 2026-11-13 | e020 | H7 길이 구간별 혼합 가중 (src/h7_lengate.py, seed 20) | 0.6550 (bin m2) | - | 전역 대비 m2 −0.0024, 등가중이 더 나음 → H7 기각. |
| 2026-11-13 | e021 | (점검) 0.684 공개 파이프라인의 외부 생성 데이터셋 5개가 우리 open pool에 있는지 | - | - | 86~98% 이미 포함 → 공개 생성 데이터 추가는 새 정보 없음. |
| 2026-11-13 | s019 | 공개 alexchilton 0.684 그대로 (kernels/pub684) | - | 0.684 | 목적: 기준점 갱신, 작성자 점수와 같음. |
| 2026-11-13 | e022 | H8: pub684 stylegram OOF 재현 (src/f1_stylegram.py) | 0.4264 (plain) | - | 18행 패널 centering +0.073 vs 테스트형 2행 −0.073, 부호 반대. |
| 2026-11-13 | s020 | pub684 + stylegram centering 대체 끄기 (kernels/pub684-h8) | 0.4264 (멤버) | 0.684 | 목적: H8. 기준과 같음 → H8 기각. |
| 2026-11-13 | e023 | H8 반론 점검: 테스트 밀도 흉내 (--dense 3700) | - | - | 밀도가 올라가도 2행 클러스터 유지 (−0.072). |
| 2026-11-13 | e024 | H9 pub684 family gate 4개 OOF 재현 + 랩 λ 스캔 (src/h9_gates.py) | 0.6539 (랩 m2, pub684 λ) | - | gemini gate 끄기 랩 +0.0046 → s021로 LB 판정. |
| 2026-11-13 | s021 | pub684 − gemini family gate (kernels/pub684-h9) | 랩 +0.0046 | 0.684 | 목적: H9. 기준과 같음 → H9 기각. |
| 2026-11-13 | s022 | pub684 − style family gate 4개 전부 (kernels/pub684-h9b) | 랩 +0.0069 | 0.684 | 목적: 정보 가치. 기준과 같음 → 부품 끄기 방향 종료. |
| 2026-11-13 | e025 | F1 랩 보강: pub684 ENC_HEADS 3개 OOF (src/f1_enc.py) | desk 0.433 / debv3l 0.461 / electl 0.440 (단독 bacc) | - | 랩 기여 −0.007~+0.003, 노이즈. |
| 2026-11-13 | e026 | F1 랩 보강: pub684 LM_HEADS 특징 Qwen3-4B/8B-Base (src/f1_lm.py) | - | - | twin/gauss 헤드 평가 재료였으나 11-14 국소형 방향으로 종료. |
| 2026-11-14 | e027 | H10 V1 likelihood 선택 블렌드를 프록시 채점기로 재현 (src/h10_lik.py) | - | - | 최고 Δm2 +0.0049, cover 1.0 전부 음수 → H10 기각, 프록시 likelihood 종료. |
| 2026-11-14 | s023 | 공개 0.694 (lightningv08 = alexchilton) 그대로 + 마운트 경로 치환 (kernels/pub694, mins00/ntl-pub694 v3) | - | 0.691 | 목적: 기준점 갱신. 작성자 대비 −0.003, 새 기준(best LB), 개선 작업 아님. |
| 2026-11-14 | e028 | H12 예비: native Qwen·close-call·kimi 선택 블렌드 프록시 점검 (src/h12_probe.py) | - | - | native Qwen 전부 음수, 무작위 특징 null +0.0018 → 랩 노이즈 바닥 약 ±0.002. |
| 2026-11-14 | e029 | H12 실모델 GLM likelihood train 2,699행 특징: Kaggle 커널 mins00/ntl-glmlik-train v1 → src/h12_lab.py | - | - | 진행 중 (감시 PID 46208), 결과 outputs/h12/lab_real.csv. |
