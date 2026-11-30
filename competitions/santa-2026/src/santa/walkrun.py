"""Run bin/walk over puzzles starting from a program CSV; verify; write improved CSV (per-puzzle min)."""
import argparse, csv, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from santa.verify import load_puzzles, check
from santa.run import to_line, parse
csv.field_size_limit(1 << 30)

def load_progs(path):
    return {r['id']: json.loads(r['program']) for r in csv.DictReader(open(path))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--secs', type=float, default=10); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--ids', default=''); ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--jobs', type=int, default=12); ap.add_argument('--puzzles', default='data/puzzles.csv')
    ap.add_argument('--bin', default='bin/walk'); ap.add_argument('--args', default='')
    a = ap.parse_args()
    P = load_puzzles(a.puzzles); init = load_progs(a.init)
    ids = a.ids.split(',') if a.ids else sorted(P)
    if a.n: ids = ids[:a.n]
    def run(k_ch):
        k, ch = k_ch
        inp = ''.join(to_line(i, P[i]) + '\n' + f"{len(init[i])} " + ' '.join(f'{o} {x} {y} {z}' for o, x, y, z in init[i]) + '\n' for i in ch)
        r = subprocess.run([a.bin, str(a.secs), str(a.seed + k)] + a.args.split(), input=inp, capture_output=True, text=True)
        if r.returncode: raise RuntimeError(r.stderr[-2000:])
        return [parse(l) for l in r.stdout.splitlines() if l.strip()]
    chunks = [(k, ids[k::a.jobs]) for k in range(a.jobs)]
    t0 = time.time(); res = {}
    with ThreadPoolExecutor(a.jobs) as ex:
        for out in ex.map(run, chunks):
            for pid, prog in out: res[pid] = prog
    gain = 0; bad = 0; final = dict(init)
    for pid in ids:
        ok, msg = check(P[pid], res[pid])
        if not ok: bad += 1; print('INVALID', pid, msg); continue
        if len(res[pid]) < len(init[pid]): gain += len(init[pid]) - len(res[pid]); final[pid] = res[pid]
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['id', 'program'])
        for pid in sorted(final): w.writerow([pid, json.dumps(final[pid], separators=(',', ':'))])
    print(f'puzzles {len(ids)} gain {gain} invalid {bad} total {sum(len(v) for v in final.values())} time {time.time()-t0:.0f}s')

if __name__ == '__main__': main()
