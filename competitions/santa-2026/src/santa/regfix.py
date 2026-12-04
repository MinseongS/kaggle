"""H4 M1 driver: value set -> regsched2 (unseeded SA) -> regexact (exact window repair) -> build -> verify.
usage: uv run python src/santa/regfix.py <mode wall|calib> <sa_secs> <ex_secs> <out_csv> [ids...]
  wall : value sets from public register_wall.csv
  calib: value sets = distinct values of outputs/best.csv programs (already fit 48 regs)
"""
import csv, json, os, subprocess, sys, tempfile
sys.path.insert(0, 'src/santa')
from verify import load_puzzles, check
from regwall import derivs, build
P = load_puzzles('data/puzzles.csv')
OPS = {'+': lambda a, b: a + b, '-': lambda a, b: a - b, '*': lambda a, b: a * b, '/': lambda a, b: a // b}


def best_values(prog, p):
    R = [None] * p['regs']
    for k, v in enumerate(p['start']): R[k] = v
    vals = []
    for op, i, j, d in prog:
        v = OPS[op](R[i], R[j]); R[d] = v; vals.append(v)
    return vals


def solve(pid, V, sa_secs, ex_secs, seed=1):
    p = P[pid]; S = list(p['start']); nS = len(S)
    V = sorted(set(V) - set(S))
    allv, D = derivs(S, V, p['limit'])
    T = set(p['targets'])
    inp = f"{nS} {len(V)} {p['regs']}\n" + '\n'.join(f"{int(v in T)} {len(ds)} " + ' '.join(f"{o} {a} {b}" for o, a, b in ds) for v, ds in zip(V, D)) + '\n'
    sa = subprocess.run(['bin/regsched2', str(sa_secs), str(seed)], input=inp, capture_output=True, text=True).stdout
    head = sa.split('\n')[0]
    cur = sa; info = [head]
    for pad in (0, 4, 8, 16, 32):
        if cur.startswith('OK') or cur.startswith('FIXED'): break
        with tempfile.NamedTemporaryFile('w', delete=False, suffix='.txt') as f: f.write(cur); of = f.name
        r = subprocess.run(['bin/regexact', of, str(ex_secs), str(pad)], input=inp, capture_output=True, text=True)
        os.unlink(of)
        tag = r.stdout.split('\n')[0]; info.append(f'pad{pad}:{tag.split()[0]}|{r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ""}')
        if tag.startswith('FIXED') or tag.startswith('OK'): cur = r.stdout; break
    ol = [(int(x), op, int(a), int(b)) for x, op, a, b in (ln.split() for ln in cur.split('\n')[1:] if ln.strip())]
    prog = build(p, allv, ol)
    if prog is None: return None, info
    ok, msg = check(p, prog)
    info.append(f'len {len(prog)} {ok} {msg}')
    return (prog if ok else None), info


if __name__ == '__main__':
    mode, sa_secs, ex_secs, outp = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    ids = sys.argv[5:]
    if mode == 'wall':
        src = {r['id']: json.loads(r['values']) for r in csv.DictReader(open('data/pub/santa-2026-frontier-history-pool/register_wall.csv'))}
    else:
        src = {r['id']: best_values(json.loads(r['program']), P[r['id']]) for r in csv.DictReader(open('outputs/best.csv'))}
    res = []
    for pid in ids:
        prog, info = solve(pid, src[pid], sa_secs, ex_secs, int(os.environ.get('RS_SEED', '1')))
        print(pid, ' ; '.join(info), flush=True)
        if prog: res.append((pid, prog))
    with open(outp, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['id', 'program'])
        for pid, pr in res: w.writerow([pid, json.dumps(pr, separators=(',', ':'))])
