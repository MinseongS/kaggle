"""Track A2 (12-18 21h): per-puzzle gap dashboard -> outputs/gap.csv.

Columns
  id, nt (targets), L (current floor length), over = L - nt (instructions beyond the targets themselves),
  bits (sum log2 targets), bpi (bits per instruction), L_hat (cost model fitted over all puzzles),
  resid = L - L_hat (positive: costlier than puzzles like it -> candidate gap), regpeak (max live values in the
  floor program order), L20 / drop20 (length in the 11-20 frontier and drop since), fresh (changed since the
  previous floor snapshot), basins (distinct value-set clusters among pool programs within +2 of the pool best,
  Jaccard < 0.5 to every earlier cluster; pool data is the stale 12-01 history-pool copy), prio (D/C ranking key).
Also snapshots the floor to outputs/floors/floor-<UTC>.csv so the next run can mark fresh puzzles.
Usage: uv run python src/santa/gap.py [floor.csv]
"""
import csv, glob, json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from verify import load_puzzles

csv.field_size_limit(10**9)
POOL = 'data/pub/santa-2026-frontier-history-pool/pool_programs.csv'


def read_progs(path):
    return {r['id']: json.loads(r['program']) for r in csv.DictReader(open(path))}


def values(p, prog):
    R = [None] * p['regs']
    for k, v in enumerate(p['start']):
        R[k] = v
    out = []
    for op, i, j, d in prog:
        a, b = R[i], R[j]
        R[d] = a + b if op == '+' else abs(a - b) if op == '-' else a * b if op == '*' else (a // b if b else 0)
        out.append(R[d])
    return out


def regpeak(p, prog):
    """max number of registers holding a value that is still read later (or is a target not yet re-held)."""
    last = {}
    for n, (op, i, j, d) in enumerate(prog):
        last[i] = n; last[j] = n
    live = set(range(len(p['start'])))
    peak = len(live)
    for n, (op, i, j, d) in enumerate(prog):
        live.add(d)
        peak = max(peak, len(live))
        for r in (i, j):
            if last.get(r) == n and r != d:
                live.discard(r)
    return peak


def main():
    floor = sys.argv[1] if len(sys.argv) > 1 else 'outputs/floor_apache.csv'
    P = load_puzzles('data/puzzles.csv')
    F = read_progs(floor)
    F20 = read_progs('outputs/frontier_20nov.csv') if os.path.exists('outputs/frontier_20nov.csv') else {}
    snaps = sorted(glob.glob('outputs/floors/floor-*.csv'))
    prev = read_progs(snaps[-1]) if snaps else {}
    pool = {}
    if os.path.exists(POOL):
        for r in csv.DictReader(open(POOL)):
            pool.setdefault(r['id'], []).append((int(r['length']), r['program']))
    rows = []
    for k in sorted(F):
        p, prog = P[k], F[k]
        nt = len(p['targets'])
        bits = sum(math.log2(max(t, 2)) for t in p['targets'])
        basins = 0
        if k in pool:
            b0 = min(l for l, _ in pool[k])
            reps = []
            for l, s in sorted(pool[k]):
                if l > b0 + 2:
                    continue
                vs = set(values(p, json.loads(s)))
                if any(len(vs & r) / max(1, len(vs | r)) >= 0.5 for r in reps):
                    continue
                reps.append(vs)
            basins = len(reps)
        rows.append(dict(id=k, nt=nt, L=len(prog), over=len(prog) - nt, bits=round(bits, 1), bpi=round(bits / len(prog), 2),
                         regpeak=regpeak(p, prog), L20=len(F20[k]) if k in F20 else '', fresh=int(k in prev and len(prev[k]) != len(prog)),
                         basins=basins, start=len(p['start'])))
    # cost model: L ~ a*nt + b*bits + c*nstart + d (least squares over all puzzles)
    X = np.array([[r['nt'], r['bits'], r['start'], 1.0] for r in rows]); y = np.array([r['L'] for r in rows], float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    for r, xh in zip(rows, X @ coef):
        r['L_hat'] = round(float(xh), 1); r['resid'] = round(r['L'] - float(xh), 1)
        r['drop20'] = (r['L20'] - r['L']) if r['L20'] != '' else ''
        # D/C priority: costlier than the model, single basin (planted-maze suspicion), large puzzles
        r['prio'] = round(r['resid'] / max(1.0, r['L_hat']) * 100 + (5 if r['basins'] == 1 else 0) + (3 if r['fresh'] else 0), 2)
    cols = ['id', 'nt', 'start', 'L', 'over', 'bits', 'bpi', 'L_hat', 'resid', 'regpeak', 'L20', 'drop20', 'fresh', 'basins', 'prio']
    with open('outputs/gap.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, cols); w.writeheader(); [w.writerow({c: r[c] for c in cols}) for r in sorted(rows, key=lambda r: -r['prio'])]
    os.makedirs('outputs/floors', exist_ok=True)
    snap = f"outputs/floors/floor-{time.strftime('%Y%m%dT%H%MZ', time.gmtime())}.csv"
    if not snaps or open(snaps[-1]).read() != open(floor).read():
        open(snap, 'w').write(open(floor).read())
    R2 = 1 - ((y - X @ coef) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"puzzles {len(rows)} total {int(y.sum())} model L = {coef[0]:.3f}*nt + {coef[1]:.4f}*bits + {coef[2]:.3f}*nstart + {coef[3]:.1f}  R2 {R2:.4f}")
    print(f"fresh vs prev snapshot: {sum(r['fresh'] for r in rows)} ({os.path.basename(snaps[-1]) if snaps else 'none'})")
    print(f"regpeak>=46: {sum(r['regpeak'] >= 46 for r in rows)}  basins==1: {sum(r['basins'] == 1 for r in rows)}  basins>=2: {sum(r['basins'] >= 2 for r in rows)}")
    big = [r for r in rows if r['resid'] > 0]
    print(f"resid>0: {len(big)} puzzles, sum resid {sum(r['resid'] for r in big):.0f}")
    print('top 12 prio:')
    for r in sorted(rows, key=lambda r: -r['prio'])[:12]:
        print(' ', {c: r[c] for c in ['id', 'nt', 'L', 'L_hat', 'resid', 'regpeak', 'drop20', 'basins', 'prio']})


if __name__ == '__main__':
    main()
