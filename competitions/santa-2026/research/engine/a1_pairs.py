"""A1: decompose public improvement pairs (before -> after) into value-set changes.

Pair sources:
  near : pool best+1..3 -> pool best  (license-safe pool programs; small steps, closest to "one move")
  big  : frontier_20nov -> current floor (two weeks of public progress)
Per pair: unique computed values before/after, removed/added sets, role of each value
(target / shared = feeds >=2 targets / private = feeds 1 / dead), depth from starts, magnitude, op mix,
register peak before/after, and how many targets got a new final derivation.

  uv run python research/engine/a1_pairs.py [--src near|big|both]
"""
import argparse, csv, json, math, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
from santa.verify import load_puzzles
csv.field_size_limit(1 << 30)


def dag(p, prog):
    """Return dict value -> (op, a_val, b_val) first derivation, register peak, final-derivation map."""
    R = [None] * p['regs']
    for k, v in enumerate(p['start']): R[k] = v
    S = set(p['start']); D = {}
    peak = 0
    # live = registers whose value is read later before overwrite
    n = len(prog); nxt_read = [False] * p['regs']
    live_at = [0] * (n + 1)
    alive = [False] * p['regs']
    for k in range(n - 1, -1, -1):
        op, i, j, d = prog[k]
        alive[d] = False; alive[i] = True; alive[j] = True
        live_at[k] = sum(alive)
    peak = max(live_at) if n else 0
    for op, i, j, d in prog:
        a, b = R[i], R[j]
        v = a + b if op == '+' else a - b if op == '-' else a * b if op == '*' else a // b
        if v not in S and v not in D: D[v] = (op, a, b)
        R[d] = v
    return D, peak


def roles(p, D):
    T = set(p['targets']); S = set(p['start'])
    users = defaultdict(set)
    for v, (op, a, b) in D.items():
        users[a].add(v); users[b].add(v)
    memo = {}
    order = sorted(D, key=lambda v: depth(v, D, S, {}), reverse=True)
    for v in order:  # descendants-first
        s = set()
        if v in T: s.add(v)
        for u in users.get(v, ()):
            s |= memo.get(u, set())
        memo[v] = s
    out = {}
    for v in D:
        nt = len(memo[v])
        out[v] = 'target' if v in T else 'dead' if nt == 0 else 'private' if nt == 1 else 'shared'
    return out, memo


def depth(v, D, S, memo):
    if v in S or v not in D: return 0
    if v in memo: return memo[v]
    st = [v]
    while st:
        x = st[-1]
        if x in memo or x in S or x not in D: st.pop(); continue
        _, a, b = D[x]
        pend = [y for y in (a, b) if y not in S and y in D and y not in memo]
        if pend: st.extend(pend); continue
        memo[x] = 1 + max(memo.get(a, 0) if a in D else 0, memo.get(b, 0) if b in D else 0); st.pop()
    return memo[v]


def load(path):
    return {r['id']: json.loads(r['program']) for r in csv.DictReader(open(path))}


def pairs_near():
    by = defaultdict(list)
    for r in csv.DictReader(open('data/pub/santa-2026-frontier-history-pool/pool_programs.csv')):
        if not any(s in r['source_license'].lower() for s in ('apache', 'cc0')): continue
        by[r['id']].append((int(r['length']), r['program']))
    out = []
    for k, lst in by.items():
        best = min(L for L, _ in lst)
        above = sorted((L, p) for L, p in lst if best < L <= best + 3)
        bp = [p for L, p in lst if L == best][0]
        if above: out.append((k, json.loads(above[0][1]), json.loads(bp)))
    return out


def pairs_big():
    a = load('outputs/frontier_20nov.csv'); b = load('outputs/floor_apache.csv')
    return [(k, a[k], b[k]) for k in a if len(b[k]) < len(a[k])]


def analyse(name, pairs, P):
    agg = Counter(); hist = defaultdict(Counter); rows = []
    for k, pb, pa in pairs:
        p = P[k]; S = set(p['start'])
        DB, pkB = dag(p, pb); DA, pkA = dag(p, pa)
        rB, _ = roles(p, DB); rA, _ = roles(p, DA)
        VB, VA = set(DB), set(DA)
        rem, add, keep = VB - VA, VA - VB, VB & VA
        # kept values whose derivation changed
        rederiv = sum(1 for v in keep if DB[v] != DA[v])
        T = set(p['targets'])
        tchg = sum(1 for t in T if t in DB and t in DA and DB[t] != DA[t])
        dmB, dmA = {}, {}
        for v in rem: hist['rem_role'][rB[v]] += 1; hist['rem_depth'][min(depth(v, DB, S, dmB), 12)] += 1; hist['rem_op'][DB[v][0]] += 1
        for v in add:
            hist['add_role'][rA[v]] += 1; hist['add_depth'][min(depth(v, DA, S, dmA), 12)] += 1; hist['add_op'][DA[v][0]] += 1
            hist['add_bits'][min(int(math.log2(v)) // 8 * 8, 48) if v > 0 else 0] += 1
            # operands of new values: kept / new / start
            for o in DA[v][1:]:
                hist['add_operand'][('start' if o in S else 'new' if o in add else 'kept')] += 1
        for v in rem: hist['rem_bits'][min(int(math.log2(v)) // 8 * 8, 48) if v > 0 else 0] += 1
        d = len(pb) - len(pa)
        agg['pairs'] += 1; agg['gain'] += d; agg['rem'] += len(rem); agg['add'] += len(add); agg['keep'] += len(keep)
        agg['rederiv'] += rederiv; agg['tchg'] += tchg; agg['targets'] += len(T)
        agg['peak_full_before'] += pkB >= 48; agg['peak_full_after'] += pkA >= 48
        rows.append((k, len(pb), len(pa), len(rem), len(add), rederiv, tchg, pkB, pkA))
        hist['nrem'][min(len(rem) // 5 * 5, 60)] += 1
    n = agg['pairs']
    print(f'== {name}: {n} pairs, gain {agg["gain"]} ({agg["gain"]/n:.2f}/pair)')
    print(f'  per pair: removed {agg["rem"]/n:.1f}  added {agg["add"]/n:.1f}  kept {agg["keep"]/n:.1f}  '
          f'kept-but-rederived {agg["rederiv"]/n:.1f}  targets w/ new final op {agg["tchg"]/n:.1f} of {agg["targets"]/n:.1f}')
    print(f'  reg peak>=48: before {agg["peak_full_before"]} after {agg["peak_full_after"]}')
    for h in ['nrem', 'rem_role', 'add_role', 'rem_depth', 'add_depth', 'rem_op', 'add_op', 'rem_bits', 'add_bits', 'add_operand']:
        c = hist[h]; tot = sum(c.values())
        print(f'  {h:12s} ' + ' '.join(f'{x}:{c[x]/tot:.0%}' for x in sorted(c)))
    os.makedirs('outputs/a1', exist_ok=True)
    with open(f'outputs/a1/{name}.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['id', 'before', 'after', 'removed', 'added', 'rederived', 'target_final_changed', 'peak_before', 'peak_after']); w.writerows(rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--src', default='both'); a = ap.parse_args()
    P = load_puzzles('data/puzzles.csv')
    if a.src in ('near', 'both'): analyse('near', pairs_near(), P)
    if a.src in ('big', 'both'): analyse('big', pairs_big(), P)
