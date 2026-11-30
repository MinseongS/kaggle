"""Run a C++ solver over puzzles in parallel, verify, write submission + per-puzzle csv."""
import argparse, csv, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from santa.verify import load_puzzles, check

def to_line(pid, p):
    return f"{pid} {p['limit']} {len(p['start'])} {' '.join(map(str,p['start']))} {len(p['targets'])} {' '.join(map(str,p['targets']))}"

def parse(line):
    f = line.split(); pid, n = f[0], int(f[1]); prog = []
    for k in range(n):
        op, a, b, d = f[2+4*k:6+4*k]; prog.append([op, int(a), int(b), int(d)])
    return pid, prog

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bin', default='bin/solver'); ap.add_argument('--args', default='')
    ap.add_argument('--puzzles', default='data/puzzles.csv'); ap.add_argument('--ids', default='')
    ap.add_argument('--jobs', type=int, default=12); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    P = load_puzzles(a.puzzles)
    ids = a.ids.split(',') if a.ids else list(P)
    chunks = [ids[i::a.jobs] for i in range(a.jobs)]
    t0 = time.time()
    def run(ch):
        inp = '\n'.join(to_line(i, P[i]) for i in ch) + '\n'
        r = subprocess.run([a.bin] + a.args.split(), input=inp, capture_output=True, text=True)
        if r.returncode: raise RuntimeError(r.stderr[-2000:])
        return [parse(l) for l in r.stdout.splitlines() if l.strip()]
    res = {}
    with ThreadPoolExecutor(a.jobs) as ex:
        for out in ex.map(run, chunks):
            for pid, prog in out: res[pid] = prog
    bad = 0
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['id', 'program'])
        for pid in ids:
            ok, msg = check(P[pid], res[pid])
            if not ok: bad += 1; print('INVALID', pid, msg)
            w.writerow([pid, json.dumps(res[pid], separators=(',', ':'))])
    tot = sum(len(res[i]) for i in ids)
    fam = {}
    for i in ids:
        k = P[i].get('family') or 'scored'; fam.setdefault(k, [0, 0]); fam[k][0] += len(res[i]); fam[k][1] += len(P[i]['targets'])
    print(f'total {tot} invalid {bad} time {time.time()-t0:.0f}s')
    for k, (c, n) in sorted(fam.items()): print(f'  {k}: {c} instr, {c/n:.3f}/target')

if __name__ == '__main__':
    main()
