"""12-18: depth-2 regrowth diagnostic. Runs bin/vwalk with VW_D2DIAG=1 on recov puzzles and aggregates
whether an exhaustive depth-2 search finds a chain when the budgeted search fails (budexh) or ends without budget (nobud)."""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'src/santa')
from bench import load_puzzles, load_progs, to_line, SET
N = int(sys.argv[1]) if len(sys.argv) > 1 else 12; SECS = sys.argv[2] if len(sys.argv) > 2 else '10'
ARGS = '0.6 4 0 0 0 0 0 50 12 0 0 1073741824 0 1 1 20000'.split()
P = load_puzzles('data/puzzles.csv'); S = json.load(open(SET)); progs = load_progs('data/bench/recov_start.csv')
ids = list(S['recov'])[:N]
def one(k):
    prog = progs[k]
    inp = to_line(k, P[k]) + '\n' + f"{len(prog)} " + ' '.join(f'{o} {x} {y} {z}' for o, x, y, z in prog) + '\n'
    r = subprocess.run(['bin/vwalk', SECS, '1'] + ARGS, input=inp, capture_output=True, text=True, env={**os.environ, 'VW_D2DIAG': '1', 'VW_CPU': '1'})
    return k, len(prog), r.stdout, r.stderr
agg = {}
with ThreadPoolExecutor(10) as ex:
    for k, n0, out, err in ex.map(one, ids):
        for l in err.splitlines():
            if l.startswith('D2DIAG'):
                f = l.split(); b = f[2]; d = dict(zip(f[3::2], map(int, f[4::2])))
                for kk, vv in d.items(): agg.setdefault(b, {}).setdefault(kk, 0); agg[b][kk] += vv
                print(k, b, d)
for b, d in agg.items():
    n = max(d['n'], 1)
    print(f"{b}: tries {d['n']} exhaustive-found {d['ok']} ({d['ok']/n:.1%}) mean sols/try {d['sol']/n:.1f} "
          f"mean lookups {d['look']/n:.0f} mean first-hit lookup {d['first']/max(d['ok'],1):.0f} lost/try {d['lost']/n:.2f} lost-with-sol/try {d['ysol']/n:.2f}")
