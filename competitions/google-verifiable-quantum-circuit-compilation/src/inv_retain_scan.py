"""H1d: '곱 보관(product retention)' 여지 스캔. 최상위 CCX 중 대상이 모든 샷에서 0 인 것 (= 새 AND) 의 곱 값이
그 이전에 어떤 qubit 에 (또는 그 보수로) 이미 있었던 경우, 마지막으로 있던 시점 t 에서 CX 로 빈 qubit f 에 복사해
j 까지 보관하면 그 CCX 를 SWAP/재표지로 바꿀 수 있다 (Toffoli −1). f 는 [t, j] 동안 어떤 연산도 건드리지 않고
값이 0 인 qubit 이어야 한다. 회로 파일 시뮬레이션만.
Usage: uv run python src/inv_retain_scan.py <file.kmx> [--shots 4096] [--out f.pkl]"""
import argparse, pickle, re
import numpy as np, kickmix as km
ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("--shots", type=int, default=4096); ap.add_argument("--out")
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
S = a.shots; MAXX = 3 * (2**10 - 2) ** 2; rng = np.random.default_rng(11)
xs = np.concatenate([np.arange(1, 513), rng.integers(1, MAXX + 1, S - 1024), np.arange(MAXX - 511, MAXX + 1)]).astype(np.uint64)
sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=9); sim.clear_for_shot()
xq = [int(str(e)[1:]) for e in regs["x"]]
sim.write_across_shots(km.array([km.q(q) for q in xq]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
ALL = km.array([km.q(i) for i in range(nq)])
qre = re.compile(r"\bq(\d+)\b")
touch = [sorted(set(int(m) for l in u for m in qre.findall(l))) for u in units]
last_seen = {}   # hash -> (unit index, qubit)
cands = []
nz_hist = np.zeros((len(units), nq), dtype=bool)
for ui, u in enumerate(units):
    A = sim.read_across_shots(ALL).astype(np.uint8)
    nz_hist[ui] = A.any(axis=1)
    P = np.packbits(A, axis=1)
    rows = [P[q].tobytes() for q in range(nq)]
    if len(u) == 1 and u[0].startswith("CCX ") and " if " not in u[0]:
        c1, c2, t = [int(x[1:]) for x in u[0].split()[1:4]]
        if not A[t].any():
            prod = (A[c1] & A[c2]).astype(np.uint8)
            if prod.any() and not prod.all():
                pb = np.packbits(prod).tobytes(); nb = np.packbits(1 - prod).tobytes()
                hit = last_seen.get(pb) or last_seen.get(nb)
                if hit is not None:
                    cands.append(dict(ui=ui, line=starts[ui], op=u[0], last_ui=hit[0], last_q=hit[1], neg=(last_seen.get(pb) is None)))
    for q in range(nq):
        if nz_hist[ui, q]:
            last_seen[rows[q]] = (ui, q)
    sim.do(km.Circuit("\n".join(u)))
# for each candidate, find qubit f untouched and zero over units (last_ui, ui)
tq = np.zeros((len(units), nq), dtype=bool)
for ui, qs in enumerate(touch): tq[ui, qs] = True
busy = tq | nz_hist
good = []
for c in cands:
    lo, hi = c["last_ui"] + 1, c["ui"]
    span = busy[lo:hi].any(axis=0)
    free = [q for q in range(nq) if not span[q]]
    c["free"] = free; c["gap_units"] = hi - lo
    c["maxlive"] = int(nz_hist[lo:hi + 1].sum(axis=1).max())
    if free: good.append(c)
print(f"units {len(units)}; fresh-AND recomputations {len(cands)}; with an idle qubit over the gap {len(good)}")
for c in cands:
    print(f"line {c['line']:6d} {c['op']:22s} last@unit{c['last_ui']} (line {starts[c['last_ui']]}) q{c['last_q']} neg={c['neg']} gap {c['gap_units']} maxlive {c['maxlive']} free {c['free'][:6]}")
if a.out: pickle.dump(dict(cands=cands, starts=starts, nz=nz_hist), open(a.out, "wb"))
