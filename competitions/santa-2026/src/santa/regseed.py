"""H4: schedule the frontier program's own distinct value set (drop recomputes) with regsched2 seeded by frontier order.
usage: uv run python src/santa/regseed.py <best_csv> <secs> <out_csv> [ids...]   (default: all puzzles with recompute)"""
import csv, json, os, subprocess, sys, tempfile
sys.path.insert(0, 'src/santa')
from verify import load_puzzles, check
from regwall import derivs, build
P = load_puzzles('data/puzzles.csv')
OPS = {'+': lambda a, b: a + b, '-': lambda a, b: a - b, '*': lambda a, b: a * b, '/': lambda a, b: a // b}


def run(pid, prog, secs, seed=1, T=('300', '1')):
    p = P[pid]; S = list(p['start'])
    R = [None] * p['regs']
    for k, v in enumerate(S): R[k] = v
    first = []  # (v, op, a_val, b_val) first occurrences
    seen = set(S)
    for op, i, j, d in prog:
        a, b = R[i], R[j]; v = OPS[op](a, b); R[d] = v
        if v not in seen: seen.add(v); first.append((v, op, a, b))
    V = sorted(v for v, *_ in first)
    allv, D = derivs(S, V, p['limit'])
    idx = {v: i for i, v in enumerate(allv)}
    T_ = set(p['targets'])
    inp = f"{len(S)} {len(V)} {p['regs']}\n" + '\n'.join(f"{int(v in T_)} {len(ds)} " + ' '.join(f"{o} {a} {b}" for o, a, b in ds) for v, ds in zip(V, D)) + '\n'
    seedl = []
    for v, op, a, b in first:
        ds = D[idx[v] - len(S)]
        try: j = ds.index((op, idx[a], idx[b]))
        except ValueError:
            try: j = ds.index((op, idx[b], idx[a]))
            except ValueError: return None, 'seed deriv missing'
        seedl.append(f"{idx[v]} {j}")
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f: f.write('\n'.join(seedl) + '\n'); sf = f.name
    out = subprocess.run(['bin/regsched2', str(secs), str(seed), T[0], T[1], sf], input=inp, capture_output=True, text=True).stdout.split('\n')
    os.unlink(sf)
    ol = [(int(x), op, int(a), int(b)) for x, op, a, b in (ln.split() for ln in out[1:] if ln.strip())]
    newp = build(p, allv, ol)
    if newp is None: return None, out[0]
    ok, msg = check(p, newp)
    return (newp if ok and len(newp) < len(prog) else None), out[0] + f' new {len(newp)} ok {ok}'


if __name__ == '__main__':
    src, secs, outp = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    ids = set(sys.argv[4:])
    res = []
    for r in csv.DictReader(open(src)):
        pid = r['id']
        if ids and pid not in ids: continue
        prog = json.loads(r['program']); p = P[pid]
        Rg = [None] * p['regs']
        for k, v in enumerate(p['start']): Rg[k] = v
        vals = []
        for op, i, j, d in prog:
            v = OPS[op](Rg[i], Rg[j]); Rg[d] = v; vals.append(v)
        dup = len(vals) - len(set(vals) - set(p['start']))
        if dup == 0: continue
        newp, info = run(pid, prog, secs, int(os.environ.get('RS_SEED', '1')))
        print(pid, 'len', len(prog), 'dup', dup, info, flush=True)
        if newp: res.append((pid, newp))
    with open(outp, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['id', 'program'])
        for pid, pr in res: w.writerow([pid, json.dumps(pr, separators=(',', ':'))])
