"""Merge program CSVs (any file with id + program columns) -> per-puzzle shortest valid program.
Also records per-puzzle source + license where available."""
import argparse, csv, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from santa.verify import load_puzzles, check
csv.field_size_limit(1 << 30)

def iter_programs(path):
    with open(path, newline='') as f:
        r = csv.DictReader(f)
        if not r.fieldnames or 'id' not in r.fieldnames or 'program' not in r.fieldnames: return
        for row in r:
            yield row['id'], row['program'], row.get('source_license') or ''

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('inputs', nargs='+'); ap.add_argument('--out', required=True)
    ap.add_argument('--puzzles', default='data/puzzles.csv'); ap.add_argument('--license-ok', default='')
    a = ap.parse_args()
    P = load_puzzles(a.puzzles); best = {}; bad = 0
    files = [f for g in a.inputs for f in glob.glob(g, recursive=True)]
    for fpath in files:
        n = 0
        for pid, prog_s, lic in iter_programs(fpath):
            if pid not in P: continue
            if a.license_ok and lic and lic not in a.license_ok.split(','): continue
            try: prog = json.loads(prog_s)
            except Exception: bad += 1; continue
            if pid in best and len(prog) >= len(best[pid][0]): continue
            ok, _ = check(P[pid], prog)
            if not ok: bad += 1; continue
            best[pid] = (prog, fpath); n += 1
        print(f'{fpath}: {n} improvements')
    missing = set(P) - set(best)
    print('missing', len(missing), 'invalid seen', bad)
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['id', 'program'])
        for pid in sorted(P): 
            if pid in best: w.writerow([pid, json.dumps(best[pid][0], separators=(',', ':'))])
    print('TOTAL', sum(len(v[0]) for v in best.values()))

if __name__ == '__main__': main()
