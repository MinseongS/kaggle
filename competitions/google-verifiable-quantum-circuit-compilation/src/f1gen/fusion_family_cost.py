"""F1 M1: fusion 계열의 root 폭 b 스윕 비용 모형 (공개 Q48 paper 원장으로 보정, 상대 비교용).
보정점 (b=13, 1차 보정): 정규화 97.5 / root 198 / divider 587.5 / product 240.5 / 표·seed·decoder 322.5 / endpoint 145 / T 1 / 회전 34 (238.0 C) / Q48.
현재 harvest best Q46 C 1712.3 은 같은 설계를 더 다듬은 것 -> 비율 1712.3/1830.0 을 '다듬기 계수' 로 모든 b 에 곱함.
"""
KR = 198 / sum(i + 2 for i in range(1, 14))
KD = 587.5 / (27 * 14)
KP = 240.5 / (13 * 10)
POLISH = 1712.3 / 1830.05
BEST = 78765.5

def cost(b, k):
    root = KR * sum(i + 2 for i in range(1, b + 1))
    div = KD * 27 * (b + 1)
    cbits, qbits = 26 - b, b - 3
    prod = KP * cbits * qbits
    tables = 322.5
    if k == 2:
        prod += KP * (qbits * qbits / 2 + max(1, 30 - 2 * b) * qbits)
        tables += 80
    C = (97.5 + root + div + prod + tables + 145 + 1 + 238.05) * POLISH
    Q = 46 + (b - 13)
    return Q, C, Q * C

if __name__ == '__main__':
    print('b k   Q      C       QxC    vs best')
    for b in range(10, 16):
        for k in (1, 2):
            Q, C, s = cost(b, k)
            print(f'{b:2d} {k}  {Q:2d}  {C:7.1f}  {s:8.0f}  {100*(s/BEST-1):+6.2f}%')
