"""H1 (C 감소형): 같은 대상 t 에 누적되는 무조건 CCX 묶음 (t ^= sum a_i b_i) 을 정적으로 찾는다.
묶음 사이의 게이트가 t 를 건드리지 않고 제어 선을 '쓰지' 않으면 (읽기만 = CX 제어, Z/CZ/Z_POW) 묶음 효과는
2차형식 Q(controls) 이고, Q 의 교대 행렬 GF(2) 랭크 r 이면 r/2 개 Toffoli (+CX) 로 구현할 수 있다.
len(묶음) > r/2 이면 절감 후보. 회로 파일을 데이터로 읽기만 한다.
Usage: uv run python src/inv_quad_groups.py <file.kmx>"""
import sys
from collections import defaultdict

lines = [l.rstrip("\n") for l in open(sys.argv[1])]
body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]


def qubits(tok):
    return [int(t[1:]) for t in tok if t.startswith("q")]


READ_ONLY_CTRL = {"Z", "CZ", "Z_POW", "S", "S_DAG", "T", "T_DAG"}
open_groups = {}  # t -> dict(pairs=[...], ctrls=set(), start=line)
closed = []


def close(t, i):
    g = open_groups.pop(t, None)
    if g and len(g["pairs"]) >= 2:
        g["end"] = i; g["t"] = t; closed.append(g)


depth = 0
for i, l in enumerate(body):
    tok = l.split(); op = tok[0]
    cond = " if " in l
    if op in ("PUSH_CONDITION", "POP_CONDITION"):
        depth += 1 if op == "PUSH_CONDITION" else -1
        continue
    qs = qubits(tok[1:])
    if op == "CCX" and depth == 0 and not cond:
        a, b, t = qs
        # this gate writes t, reads a,b. close groups whose target is a or b (we'd read their t), or whose ctrls include t
        for tt in list(open_groups):
            g = open_groups[tt]
            if tt != t and (tt in (a, b) or t in g["ctrls"]):
                close(tt, i)
        g = open_groups.setdefault(t, dict(pairs=[], ctrls=set(), start=i))
        g["pairs"].append((a, b)); g["ctrls"] |= {a, b}
        continue
    # any other gate: determine written vs read-only wires
    if op in READ_ONLY_CTRL and not (depth > 0 or cond) or (op in READ_ONLY_CTRL):
        # diagonal gates: commute with CCX on controls, not on target
        for tt in list(open_groups):
            if tt in qs:
                close(tt, i)
        continue
    if op == "CX":
        c, tg = qs
        for tt in list(open_groups):
            g = open_groups[tt]
            if tg == tt or tg in g["ctrls"] or c == tt:
                close(tt, i)
        continue
    # everything else (X, CCZ, CSWAP, HMR, R, NEG, BIT_*, conditional ops...) : close any group touching its qubits
    for tt in list(open_groups):
        g = open_groups[tt]
        if tt in qs or (g["ctrls"] & set(qs)):
            close(tt, i)
for tt in list(open_groups):
    close(tt, len(body))


def alt_rank(pairs):
    vs = sorted({v for p in pairs for v in p}); ix = {v: k for k, v in enumerate(vs)}
    n = len(vs)
    rows = [0] * n
    for a, b in pairs:
        if a == b:
            continue
        rows[ix[a]] ^= 1 << ix[b]; rows[ix[b]] ^= 1 << ix[a]
    r = 0; rows = rows[:]
    for c in range(n):
        piv = next((k for k in range(r, n) if (rows[k] >> c) & 1), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for k in range(n):
            if k != r and (rows[k] >> c) & 1:
                rows[k] ^= rows[r]
        r += 1
    return r


tot_save = 0
sizes = defaultdict(int)
for g in closed:
    r = alt_rank(g["pairs"]); need = r // 2
    sizes[len(g["pairs"])] += 1
    if len(g["pairs"]) > need:
        tot_save += len(g["pairs"]) - need
        print(f"line {g['start']}-{g['end']} t=q{g['t']} pairs {len(g['pairs'])} rank {r} -> {need} Toffoli  {g['pairs']}")
print("groups (size>=2):", dict(sizes), "total static saving", tot_save)
