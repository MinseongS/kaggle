"""12-18 21h: chained-TR (args 24/25) vs control on recov puzzles, CPU-time budget, paired seeds."""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'src/santa')
from bench import load_puzzles, load_progs, to_line, SET
N = 12; SECS = '10'; SEEDS = [1, 2, 3]
BASE = '0.6 4 0 0 0 0 0 50 12 0 0 1073741824 0 1 1 20000 1 0 16 0 0'.split()  # args 3..23 (v3 default)
VAR = {'ctrl': ['0', '0'], 'c1r': ['1', '0'], 'c2r': ['2', '0'], 'c1n': ['1', '1'], 'c2n': ['2', '1']}
P = load_puzzles('data/puzzles.csv'); S = json.load(open(SET)); progs = load_progs('data/bench/recov_start.csv')
ids = list(S['recov'])[:N]
def one(job):
    name, seed, k = job; prog = progs[k]
    inp = to_line(k, P[k]) + '\n' + f"{len(prog)} " + ' '.join(f'{o} {x} {y} {z}' for o, x, y, z in prog) + '\n'
    r = subprocess.run(['bin/vwalk', SECS, str(seed)] + BASE + VAR[name], input=inp, capture_output=True, text=True, env={**os.environ, 'VW_CPU': '1'})
    best = int(r.stdout.split()[1]); c2 = [l for l in r.stderr.splitlines() if l.startswith('TRC2')]
    return name, seed, k, len(prog) - best, c2[0] if c2 else ''
jobs = [(n, s, k) for n in VAR for s in SEEDS for k in ids]
res = {}
with ThreadPoolExecutor(10) as ex:
    for name, seed, k, g, c2 in ex.map(one, jobs):
        res.setdefault(name, {}).setdefault(seed, 0); res[name][seed] += g
        if c2 and seed == 1: print(c2)
for name, d in res.items(): print(name, d, 'mean', round(sum(d.values()) / len(d), 1))
