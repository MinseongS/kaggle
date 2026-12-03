"""Compare optimistic analytic smooth-route cost (lower-ish bound) with frontier length on scored puzzles >=60% smooth-near."""
import csv, json, sys
sys.path.insert(0, 'research/h6'); from m0_smooth import near
P = {r['id']: r for r in csv.DictReader(open('data/puzzles.csv'))}
F = {r['id']: len(json.loads(r['program'])) for r in csv.DictReader(open('outputs/best.csv'))}
per = json.load(open('research/h6/scored_smooth.json'))
better = 0; n = 0; diff = []
for pid, frac, _ in per:
    if frac < .6: continue
    S = set(json.loads(P[pid]['starting_values'])); T = json.loads(P[pid]['targets'])
    primes = set(); cost_t = 0; unexp = 0
    for t in T:
        if t in S: continue
        h = near(t)
        if h is None: unexp += 1; continue
        d, fs = h; primes |= set(fs); cost_t += (len(fs) > 1) + (d != 0)
    pc = len([p for p in primes if p not in S])   # each new prime >= 1 op (optimistic)
    lb = pc + cost_t + 3*unexp                     # unexplained: optimistic 3 each
    n += 1; diff.append(F[pid] - lb); better += lb < F[pid]
diff.sort()
print('puzzles', n, 'analytic-optimistic < frontier:', better, 'median frontier-lb', diff[len(diff)//2], 'max', diff[-1], 'min', diff[0])
