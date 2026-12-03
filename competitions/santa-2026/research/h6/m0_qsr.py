"""H6 M0b: 2-op structure t = q*s + r between values. s in (targets ∪ start ∪ products of two start), q<=QMAX, |r|<=RMAX.
Reports per family the fraction of targets explained (excluding the smallest) and expected chance count."""
import csv, json, sys, collections
QMAX, RMAX, SMIN = 1 << 16, 4096, 10**5
def explain(S, T):
    T = sorted(set(T)); base = sorted(set(S) | {a*b for a in S for b in S})
    hits = 0; chance = 0.0; rel = []
    for k, t in enumerate(T):
        found = None
        for s in list(base) + T[:k]:
            if s < SMIN or s >= t: continue
            q = (t + s // 2) // s; r = t - q * s
            if q <= QMAX: chance += min(1.0, (2*RMAX+1)/s)
            if q <= QMAX and abs(r) <= RMAX:
                if found is None or q < found[1]: found = (s, q, r)
        if found: hits += 1; rel.append(found)
    return hits, len(T), chance, rel
if __name__ == '__main__':
    fam = collections.defaultdict(lambda: [0, 0, 0.0])
    for r in csv.DictReader(open(sys.argv[1])):
        S = json.loads(r['starting_values']); T = json.loads(r['targets']); f = r.get('family') or 'scored'
        h, n, c, rel = explain(S, T)
        a = fam[f]; a[0] += h; a[1] += n; a[2] += c
        if len(sys.argv) > 2 and r['id'] == sys.argv[2]: print(rel)
    for f, (h, n, c) in fam.items(): print(f'{f:15s} explained {h}/{n} = {h/n:.3f}  chance~{c:.1f}')
