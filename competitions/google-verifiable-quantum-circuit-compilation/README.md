# google-verifiable-quantum-circuit-compilation

https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation

| 항목 | 값 |
|---|---|
| 유형 | science / 최적화 (kickmix 회로 압축, 검증기 루프) |
| 평가지표 | 3과제 (ref 비용/내 비용)의 기하평균. invsqrt: Q×(Toffoli+T/4), dqi: R(ε+)×Q²×T, dfthcsos: λ_eff×T×Q |
| 마감 | 2027-01-20 23:59 UTC (엔트리·병합 01-13) |
| 제출 형식 | 파일 제출 (zip: invsqrt.kmb, dqi.kmb, dfthcsos/angle_k_*.kmb + submission.npz). 채점 ~45분. 5회/일, 최종 2개 |
| 메달 지급 | 예 (Featured, $150k) |
| 팀 수 / 메달 컷 (11-14 19:05) | 3024팀 / 금 28.04, 은 27.297, 1위 29.91 |
| Best CV / LB | LB **27.29699** (11-14, 255위, 은 컷 −0.0004), 로컬 27.25534. 공개 조합만 (invsqrt alexchilton 77c42b9 / dqi orecord b95341b / dfthcsos heliosli 26615a2). 자체 회로 0. CV = 로컬 공식 verifier (dqi 는 salt 4개 최악, LB 확인 dqi 우선) |
| 제출 운영 | DIRECTIVES 현재 규칙 5: 자체 가설 회로 > 공개 조합 기준점 (harvest 자동) > 그날 0개면 현재 best 1회 |

상태: 2026-11-30 포기 (회고: insights/postmortems/google-verifiable-quantum-circuit-compilation.md)

방향·가설은 `HYPOTHESES.md` (4절), 지시는 `DIRECTIVES.md`. 로컬 환경: PyPI `kickmix` 1.0.0, CPU 전용.
