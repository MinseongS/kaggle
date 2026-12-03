"""H6 M0c: on scored frontier programs, for each target t with t=q*s+r (s an existing value computed before t's cone),
compare t's exclusive cone size with analytic cost: 2 if q and |r| already values (or q==1 -> 1 if |r| a value),
else 2 + #missing constants (each missing const assumed 1 op if it is 1-op from existing values else 2).
Potential gain = cone - analytic (>0). Register feasibility ignored (upper bound on gain)."""
import csv, json, sys, collections
sys.path.insert(0, 'src/santa'); from verify import load_puzzles
QMAX, RMAX, SMIN = 1 << 16, 4096, 10**5
def run(p, prog):
    R = [None]*p['regs']; prod = {}  # value -> first instr producing it
    for k, v in enumerate(p['start']): R[k] = ('s', k, v)
    nodes = []  # (val, src_node_ids)
    for n, (op, i, j, d) in enumerate(prog):
        a, b = R[i], R[j]
        va, vb = a[2], b[2]
        v = {'+': va+vb, '-': va-vb, '*': va*vb, '/': va//vb if vb else 0}[op]
        deps = [x[1] for x in (a, b) if x[0] == 'n']
        nodes.append((v, deps)); R[d] = ('n', n, v)
        prod.setdefault(v, n)
    return nodes, prod
def main(sub, puz, lim=1000):
    P = load_puzzles(puz); tot = 0; cnt = 0; ex = 0; rows = []
    for k, r in enumerate(csv.DictReader(open(sub))):
        if k >= lim: break
        p = P[r['id']]; prog = json.loads(r['program'])
        nodes, prod = run(p, prog)
        users = collections.defaultdict(set)
        for n, (v, deps) in enumerate(nodes):
            for d in deps: users[d].add(n)
        tset = set(p['targets']); S = set(p['start'])
        # first-occurrence nodes of targets
        tnode = {t: prod[t] for t in tset if t in prod and t not in S}
        tnodes = set(tnode.values())
        gain_p = 0
        for t, n0 in tnode.items():
            cone = {n0}; stack = list(nodes[n0][1])
            while stack:
                m = stack.pop()
                if m in cone or m in tnodes: continue
                if users[m] <= cone: cone.add(m); stack.extend(nodes[m][1])
            # values available before cone start (excluding cone)
            first = min(cone)
            avail = set(S) | {nodes[m][0] for m in range(first) if m not in cone}
            best = None
            for s in avail:
                if s < SMIN or s >= t: continue
                q = (t + s//2)//s; rr = t - q*s
                if q > QMAX or abs(rr) > RMAX: continue
                c = (0 if q == 1 else 1) + (0 if rr == 0 else 1)
                miss = (q != 1 and q not in avail) + (rr != 0 and abs(rr) not in avail)
                c += 2*miss  # pessimistic-ish const cost
                if best is None or c < best: best = c
            if best is not None:
                ex += 1
                g = len(cone) - best
                if g > 0: gain_p += g
        rows.append((r['id'], gain_p, len(prog))); tot += gain_p; cnt += 1
    rows.sort(key=lambda x: -x[1])
    print('puzzles', cnt, 'explained targets', ex, 'upper-bound gain (no reg check, no sharing)', tot)
    print('top', rows[:15])
if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1000)
