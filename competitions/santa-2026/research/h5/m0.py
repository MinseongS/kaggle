"""H5 M0 (track D, 12-19 09h): different-basin seeds vs floor start under the same CPU, engine = vwalk v3.

For each puzzle and each start kind, run the engine in chained segments (output of segment k = input of k+1) and record
the verified length after every segment -> descent curve at cumulative CPU seconds. Judgement (HYPOTHESES D): a seed kind
wins only if its curve ends below the floor-start curve at the same CPU (absolute length), or if it is still falling
much faster at the end (then a longer run is justified).

Start kinds (csv files id,program; any own constructor can be added with --kind name=path):
  floor : outputs/floor_apache.csv (control = E engine from the frontier)
  s0    : own greedy constructor v0 (bin/solver), built on the fly

  uv run python research/h5/m0.py --ids top10 --segs 10,20,60,150 --seeds 1,2
Writes outputs/h5/m0-<ts>.csv (kind,id,seed,t,len) and appends a summary row to research/h5/M0.md.
"""
import argparse, csv, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
from santa.verify import load_puzzles, check
from santa.run import to_line, parse
csv.field_size_limit(1 << 30)

V3_ARGS = '0.6 4 0 0 0 0 0 50 12 0 0 1073741824 0 1 1 20000'  # official vwalk-v3-d2 args (BENCH.md)


def load_progs(path):
    return {r['id']: json.loads(r['program']) for r in csv.DictReader(open(path))}


def top_ids(n, minL=94):
    R = [r for r in csv.DictReader(open('outputs/gap.csv')) if int(r['L']) >= minL]
    R.sort(key=lambda r: -float(r['prio']))
    return [r['id'] for r in R[:n]]


def build_s0(P, ids):
    out = {}
    inp = '\n'.join(to_line(i, P[i]) for i in ids) + '\n'
    r = subprocess.run(['bin/solver'], input=inp, capture_output=True, text=True, check=True)
    for l in r.stdout.splitlines():
        if l.strip():
            k, prog = parse(l); out[k] = prog
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', default='top10'); ap.add_argument('--segs', default='10,20,60,150')
    ap.add_argument('--seeds', default='1,2'); ap.add_argument('--jobs', type=int, default=10)
    ap.add_argument('--bin', default='bin/vwalk-v3'); ap.add_argument('--args', default=V3_ARGS)
    ap.add_argument('--kind', action='append', default=[]); ap.add_argument('--note', default='')
    a = ap.parse_args()
    P = load_puzzles('data/puzzles.csv')
    ids = top_ids(int(a.ids[3:])) if a.ids.startswith('top') else a.ids.split(',')
    kinds = {'floor': {k: v for k, v in load_progs('outputs/floor_apache.csv').items() if k in ids}, 's0': build_s0(P, ids)}
    for kv in a.kind:
        n, p = kv.split('='); kinds[n] = {k: v for k, v in load_progs(p).items() if k in ids}
    segs = [float(s) for s in a.segs.split(',')]; seeds = [int(s) for s in a.seeds.split(',')]
    env = dict(os.environ, VW_CPU='1')

    def chain(t):
        kind, k, sd = t
        prog = kinds[kind][k]; assert check(P[k], prog)[0], (kind, k)
        rows, tcum = [(kind, k, sd, 0, len(prog))], 0
        for i, s in enumerate(segs):
            inp = to_line(k, P[k]) + '\n' + f"{len(prog)} " + ' '.join(f'{o} {x} {y} {z}' for o, x, y, z in prog) + '\n'
            r = subprocess.run([a.bin, str(s), str(sd * 1000 + i)] + a.args.split(), input=inp, capture_output=True, text=True, env=env)
            out = [parse(l) for l in r.stdout.splitlines() if l.strip()]
            tcum += s
            if not r.returncode and out and check(P[k], out[0][1])[0] and len(out[0][1]) <= len(prog): prog = out[0][1]
            rows.append((kind, k, sd, tcum, len(prog)))
        return rows, (kind, k, sd, prog)

    tasks = [(kind, k, sd) for kind in kinds for k in ids for sd in seeds]
    t0 = time.time()
    with ThreadPoolExecutor(a.jobs) as ex: res = list(ex.map(chain, tasks))
    ts = time.strftime('%Y%m%d-%H%M'); os.makedirs('outputs/h5', exist_ok=True)
    with open(f'outputs/h5/m0-{ts}.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['kind', 'id', 'seed', 't', 'len'])
        for rows, _ in res: w.writerows(rows)
    # keep best own program per puzzle that beats the floor (own output for daily merge)
    floor = kinds['floor']; best = {}
    for _, (kind, k, sd, prog) in res:
        if len(prog) < len(floor[k]) and (k not in best or len(prog) < len(best[k])): best[k] = prog
    if best:
        with open(f'outputs/own/h5-{ts}.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['id', 'program'])
            for k, p in sorted(best.items()): w.writerow([k, json.dumps(p, separators=(',', ':'))])
    # summary: mean length per kind at each checkpoint, and per-puzzle final best vs floor
    T = [0] + [sum(segs[:i + 1]) for i in range(len(segs))]
    lines = [f'\n### {ts} segs {a.segs} seeds {a.seeds} ids {a.ids} ({time.time() - t0:.0f}s wall) {a.note}',
             '| kind | ' + ' | '.join(f't={t:g}' for t in T) + ' | best-of-seeds Σ vs floor Σ |', '|' + '---|' * (len(T) + 2)]
    fsum = sum(len(floor[k]) for k in ids)
    for kind in kinds:
        R = [rows for rows, _ in res if rows[0][0] == kind]
        means = [sum(r[i][4] for r in R) / len(seeds) for i in range(len(T))]
        bos = sum(min(r[-1][4] for r in R if r[0][1] == k) for k in ids)
        lines.append(f'| {kind} | ' + ' | '.join(f'{m:.1f}' for m in means) + f' | {bos} vs {fsum} ({bos - fsum:+d}) |')
    per = []
    for k in ids:
        row = [k, len(floor[k])]
        for kind in kinds:
            row.append(min(rows[-1][4] for rows, _ in res if rows[0][0] == kind and rows[0][1] == k))
        per.append(' '.join(map(str, row)))
    lines.append('per puzzle (id floor ' + ' '.join(kinds) + '): ' + '; '.join(per))
    if best: lines.append(f'own improvements written: {len(best)} puzzles, Σ {sum(len(floor[k]) - len(p) for k, p in best.items())}')
    txt = '\n'.join(lines)
    with open('research/h5/M0.md', 'a') as f: f.write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
