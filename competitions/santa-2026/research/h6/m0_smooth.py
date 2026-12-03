"""H6 M0d: multiplicative smooth-basis recovery. Target is 'smooth-near' if t+d is B-smooth for some |d|<=D.
Report per family the fraction, and the prime basis size (distinct primes used across explained targets)."""
import csv, json, sys, collections
B, D = 1000, 20
PR = [p for p in range(2, B) if all(p % q for q in range(2, int(p**.5)+1))]
def smooth(n):
    fs = []
    for p in PR:
        while n % p == 0: n //= p; fs.append(p)
        if n == 1: return fs
    return None
def near(t):
    for d in sorted(range(-D, D+1), key=abs):
        if t+d > 1:
            f = smooth(t+d)
            if f is not None: return d, f
    return None
if __name__ == '__main__':
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
    fam = collections.defaultdict(lambda: [0, 0, 0, 0]); per = []
    for k, r in enumerate(csv.DictReader(open(sys.argv[1]))):
        if k >= lim: break
        T = json.loads(r['targets']); f = r.get('family') or 'scored'
        hits = [near(t) for t in T]; h = sum(x is not None for x in hits)
        primes = set(p for x in hits if x for p in x[1])
        a = fam[f]; a[0] += h; a[1] += len(T); a[2] += len(primes); a[3] += 1
        per.append((r['id'], h/len(T), len(primes)))
    for f, (h, n, pc, m) in fam.items(): print(f'{f:15s} smooth-near {h}/{n}={h/n:.3f}  mean distinct primes/puzzle {pc/m:.1f}')
    if fam.get('scored'):
        xs = [x for _, x, _ in per]; print('scored puzzles with >=60% smooth-near:', sum(x >= .6 for x in xs))
        json.dump(per, open(sys.argv[3] if len(sys.argv) > 3 else '/dev/null', 'w'))
