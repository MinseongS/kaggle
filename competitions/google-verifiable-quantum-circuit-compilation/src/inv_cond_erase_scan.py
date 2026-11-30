"""H1 (C 감소형): 조건 블록 (PUSH_CONDITION if bN ... POP_CONDITION, 깊이 1) 안의 CCX 를 지울 수 있는지 의미 기반으로 검사.
블록을 CCX 앞/CCX/뒤 조각으로 나눠 (같은 조건으로 각각 감싸 의미 보존) 시뮬레이션하고, 조건이 참인 샷에서
t_after 가 (1, 다른 qubit) 의 GF(2) 선형결합이면 'CX L->t; HMR t; CZ a b if m; CX L->t' 로 Toffoli 를 없앨 수 있다.
Usage: uv run python src/inv_cond_erase_scan.py <file.kmx> [--shots 8192]"""
import argparse, json, re
import numpy as np, kickmix as km

ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("--shots", type=int, default=8192); ap.add_argument("--out")
a = ap.parse_args()
lines = [l.rstrip("\n") for l in open(a.kmx)]
full = km.Circuit("\n".join(lines)); regs = full.register_data; nq = full.num_qubits
body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]
units, cur, depth, starts, st = [], [], 0, [], 0
for i, l in enumerate(body):
    cur.append(l); op = l.split()[0]
    if op == "PUSH_CONDITION": depth += 1
    if op == "POP_CONDITION": depth -= 1
    if depth == 0:
        units.append(cur); starts.append(st); st = i + 1; cur = []
S = a.shots; rng = np.random.default_rng(11); MAXX = 3 * (2**10 - 2) ** 2
xs = np.concatenate([np.arange(1, 513), rng.integers(1, MAXX + 1, S - 1024), np.arange(MAXX - 511, MAXX + 1)]).astype(np.uint64)
sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=17); sim.clear_for_shot()
xq = [int(str(e)[1:]) for e in regs["x"]]
sim.write_across_shots(km.array([km.q(q) for q in xq]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
ALL = km.array([km.q(i) for i in range(nq)])
TOF = ("CCX", "CCZ", "CSWAP")


def toint(v): return int.from_bytes(np.packbits(v.astype(np.uint8)).tobytes(), "big")


def span_solve(target, cols):
    piv = {}
    for j, c in enumerate(cols):
        v, m = c, 1 << j
        while v:
            h = v.bit_length() - 1
            if h in piv: v ^= piv[h][0]; m ^= piv[h][1]
            else: piv[h] = (v, m); break
    v, m = target, 0
    while v:
        h = v.bit_length() - 1
        if h not in piv: return None
        v ^= piv[h][0]; m ^= piv[h][1]
    return m


hits = []; ncond_ccx = 0; skipped = 0
for ui, u in enumerate(units):
    is_cond = u[0].startswith("PUSH_CONDITION") and sum(l.startswith("PUSH_CONDITION") for l in u) == 1
    idx = [i for i, l in enumerate(u) if l.startswith("CCX ") and " if " not in l] if is_cond else []
    if not idx:
        sim.do(km.Circuit("\n".join(u))); continue
    head, tail = u[0], u[-1]
    cbit = re.search(r"if (b\d+)", head).group(1)
    inner = u[1:-1]
    pos = 0
    for i in idx:
        ii = i - 1  # index in inner
        if ii > pos:
            sim.do(km.Circuit("\n".join([head] + inner[pos:ii] + [tail])))
        A = sim.read_across_shots(ALL).astype(np.uint8)
        sim.do(km.Circuit("\n".join([head, inner[ii], tail])))
        Bm = sim.read_across_shots(ALL).astype(np.uint8)
        cond = (A != Bm).any(0) | True
        # condition truth per shot: CCX changed state only where a&b=1 and cond; use classical bit read
        try:
            cv = sim.read_across_shots(km.array([km.b(int(cbit[1:]))])).astype(bool)[0]
        except Exception:
            cv = None
        ncond_ccx += 1
        _, qa, qb, qt = inner[ii].split()[:4]; t = int(qt[1:])
        sel = cv if cv is not None else np.ones(S, bool)
        if sel.sum() < 64:
            skipped += 1; pos = ii + 1; continue
        others = [q for q in range(nq) if q != t]
        ONE = toint(np.ones(int(sel.sum()), np.uint8))
        cols = [ONE] + [toint(Bm[q][sel]) for q in others]
        m_after = span_solve(toint(Bm[t][sel]), cols)
        if m_after is not None:
            L = [("1" if j == 0 else f"q{others[j-1]}") for j in range(len(cols)) if (m_after >> j) & 1]
            hits.append(dict(line=starts[ui] + i, gate=inner[ii], cond=cbit, L=L, ptrue=float(sel.mean())))
        pos = ii + 1
    if pos < len(inner):
        sim.do(km.Circuit("\n".join([head] + inner[pos:] + [tail])))
print("cond CCX scanned", ncond_ccx, "skipped", skipped, "erase candidates", len(hits))
for h in hits[:40]: print(h)
if a.out: json.dump(hits, open(a.out, "w"))
