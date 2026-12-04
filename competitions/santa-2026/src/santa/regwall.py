"""H4 M0 driver: value set -> derivation alternatives -> bin/regsched (SA order+derivation) -> program -> verify.
usage: uv run python src/santa/regwall.py <values_csv(id,values)> <secs> <out_csv> [ids...]
values_csv: register_wall.csv format (values exclude start values).
"""
import csv, json, os, subprocess, sys
sys.path.insert(0, 'src/santa')
from verify import load_puzzles, check

P = load_puzzles('data/puzzles.csv')


def derivs(S, V, lim):
    allv = list(S) + list(V)
    idx = {v: i for i, v in enumerate(allv)}
    out = []
    for v in V:
        ds = []
        for a in allv:
            if a == v: continue
            b = v - a
            if b in idx and b != v and a <= b: ds.append(('+', idx[a], idx[b]))
            b = a - v
            if b > 0 and b in idx and b != v: ds.append(('-', idx[a], idx[b]))
            if a > 1 and v % a == 0:
                b = v // a
                if b in idx and a <= b and b != v: ds.append(('*', idx[a], idx[b]))
            if a % v == 0 and a != v:
                b = a // v
                if b in idx and b != v: ds.append(('/', idx[a], idx[b]))
        out.append(ds)
    return allv, out


def build(p, allv, order_lines):
    """order_lines: [(x, op, a, b)] indices into allv. Assign registers greedily."""
    R = p['regs']; nS = len(p['start'])
    reg = {i: i for i in range(nS)}  # value idx -> register
    last = {}
    for k, (x, op, a, b) in enumerate(order_lines):
        last[a] = k; last[b] = k
    free = set(range(nS, R))
    for i in range(nS):
        if i not in last: free.add(i); reg.pop(i)
    prog = []
    for k, (x, op, a, b) in enumerate(order_lines):
        ra, rb = reg[a], reg[b]
        for y in {a, b}:
            if last.get(y) == k: free.add(reg.pop(y))
        if not free: return None
        d = min(free); free.discard(d)
        prog.append([op, ra, rb, d])
        if last.get(x, -1) > k: reg[x] = d
        else: free.add(d)
    return prog


def main():
    src, secs, outp = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    ids = set(sys.argv[4:])
    res = []
    for r in csv.DictReader(open(src)):
        pid = r['id']
        if ids and pid not in ids: continue
        p = P[pid]; V = sorted(set(json.loads(r['values'])) - set(p['start']))
        allv, D = derivs(p['start'], V, p['limit'])
        nS = len(p['start'])
        T = set(p['targets']) - set(p['start'])
        lines = [f"{nS} {len(V)} {p['regs']}"]
        for v, ds in zip(V, D):
            if not ds: ds = []
            lines.append(f"{int(v in T)} {len(ds)} " + ' '.join(f"{o} {a} {b}" for o, a, b in ds))
        bad = [v for v, ds in zip(V, D) if not ds]
        if bad: print(pid, 'underivable values', len(bad), 'targets among', sum(v in T for v in bad), flush=True)
        if any(v in T for v in bad):
            print(pid, 'skip: target underivable'); continue
        if bad:  # drop underivable non-targets (they cannot be in a valid DAG anyway)
            keep = [i for i, ds in enumerate(D) if ds]
            # simple approach: give them an impossible marker -> regsched requires k>=1; drop instead
            V2 = [V[i] for i in keep]
            allv, D = derivs(p['start'], V2, p['limit']); V = V2
            lines = [f"{nS} {len(V)} {p['regs']}"] + [f"{int(v in T)} {len(ds)} " + ' '.join(f"{o} {a} {b}" for o, a, b in ds) for v, ds in zip(V, D)]
        out = subprocess.run([os.environ.get('RS_BIN', 'bin/regsched'), str(secs), os.environ.get('RS_SEED', '1')], input='\n'.join(lines) + '\n', capture_output=True, text=True).stdout.split('\n')
        head = out[0]; print(pid, head, flush=True)
        ol = []
        for ln in out[1:]:
            if not ln.strip(): continue
            x, op, a, b = ln.split(); ol.append((int(x), op, int(a), int(b)))
        prog = build(p, allv, ol)
        if prog is None: print(pid, 'register alloc failed'); continue
        ok, msg = check(p, prog)
        print(pid, 'len', len(prog), ok, msg, flush=True)
        if ok: res.append((pid, prog))
    with open(outp, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['id', 'program'])
        for pid, prog in res: w.writerow([pid, json.dumps(prog, separators=(',', ':'))])


if __name__ == '__main__':
    main()
