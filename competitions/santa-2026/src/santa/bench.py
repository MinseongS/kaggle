"""E0 engine benchmark harness (track E).

Two fixed suites, frozen once by `setup` (research/engine/bench_set.json, start programs in data/bench/):
  recov  : 48 puzzles sampled from those improved since the 11/20 frontier. Start = frontier_20nov program,
           reference = floor length frozen at setup. Recovery = (start - result) / (start - ref).
  redisc : 48 puzzles whose public pool holds a program 1-3 instr above the pool best. Start = that program,
           target = pool best. Success = result <= target. Also reports gain fraction.

Any engine speaking the bin/walk protocol works:  <bin> <secs> <seed> [args]  (stdin: 2 lines/puzzle, stdout: 1 line).
Every result is verified with the local verifier; an invalid program counts as no gain (and is reported).

  uv run python src/santa/bench.py setup
  uv run python src/santa/bench.py run --bin bin/walk --name walkv1 [--secs 60 --seeds 1,2 --jobs 12 --suites recov,redisc]
"""
import argparse, csv, json, os, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from santa.verify import load_puzzles, check
from santa.run import to_line, parse
csv.field_size_limit(1 << 30)

SET = 'research/engine/bench_set.json'
LOG = 'research/engine/BENCH.md'
POOL = 'data/pub/santa-2026-frontier-history-pool/pool_programs.csv'
LICENSE_OK = ('apache', 'cc0')


def load_progs(path):
    return {r['id']: json.loads(r['program']) for r in csv.DictReader(open(path))}


def write_progs(path, progs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['id', 'program'])
        for k in sorted(progs): w.writerow([k, json.dumps(progs[k], separators=(',', ':'))])


def setup(a):
    P = load_puzzles(a.puzzles)
    start = load_progs('outputs/frontier_20nov.csv'); floor = load_progs('outputs/floor_apache.csv')
    rng = random.Random(2026)
    improved = sorted(k for k in start if len(floor[k]) < len(start[k]))
    rec_ids = sorted(rng.sample(improved, 48))
    rec = {k: {'start': len(start[k]), 'ref': len(floor[k])} for k in rec_ids}
    write_progs('data/bench/recov_start.csv', {k: start[k] for k in rec_ids})
    # rediscovery pairs from the pool (license-safe sources only)
    by = {}
    for r in csv.DictReader(open(POOL)):
        if not any(s in r['source_license'].lower() for s in LICENSE_OK): continue
        by.setdefault(r['id'], []).append((int(r['length']), r['program']))
    cand = {}
    for k, lst in by.items():
        best = min(L for L, _ in lst)
        above = sorted((L, p) for L, p in lst if best < L <= best + 3)
        if above:
            prog = json.loads(above[0][1])
            if check(P[k], prog)[0]: cand[k] = (best, prog)
    red_ids = sorted(rng.sample(sorted(cand), min(48, len(cand))))
    red = {k: {'start': len(cand[k][1]), 'ref': cand[k][0]} for k in red_ids}
    write_progs('data/bench/redisc_start.csv', {k: cand[k][1] for k in red_ids})
    os.makedirs(os.path.dirname(SET), exist_ok=True)
    json.dump({'created': time.strftime('%Y-%m-%d %H:%M'), 'recov': rec, 'redisc': red,
               'note': 'recov: frontier_20nov -> floor_apache frozen at creation; redisc: pool best+1..3 -> pool best'},
              open(SET, 'w'), indent=1)
    gr = sum(v['start'] - v['ref'] for v in rec.values()); gd = sum(v['start'] - v['ref'] for v in red.values())
    print(f'recov 48 puzzles, gap {gr} | redisc {len(red)} pairs (of {len(cand)} candidates), gap {gd}')


def run(a):
    P = load_puzzles(a.puzzles); S = json.load(open(SET))
    seeds = [int(s) for s in a.seeds.split(',')]
    suites = a.suites.split(',')
    tasks = []
    for su in suites:
        progs = load_progs(f'data/bench/{su}_start.csv')
        for k in S[su]:
            for sd in seeds: tasks.append((su, k, sd, progs[k]))

    def one(t):
        su, k, sd, prog = t
        inp = to_line(k, P[k]) + '\n' + f"{len(prog)} " + ' '.join(f'{o} {x} {y} {z}' for o, x, y, z in prog) + '\n'
        r = subprocess.run([a.bin, str(a.secs), str(sd)] + a.args.split(), input=inp, capture_output=True, text=True)
        out = [parse(l) for l in r.stdout.splitlines() if l.strip()]
        if r.returncode or not out: return su, k, sd, len(prog), 'ERR'
        ok, _ = check(P[k], out[0][1])
        return su, k, sd, len(prog), len(out[0][1]) if ok else 'INVALID'

    t0 = time.time()
    with ThreadPoolExecutor(a.jobs) as ex: res = list(ex.map(one, tasks))
    wall = time.time() - t0
    ts = time.strftime('%Y%m%d-%H%M')
    os.makedirs('outputs/bench', exist_ok=True)
    with open(f'outputs/bench/{a.name}-{ts}.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['suite', 'id', 'seed', 'start', 'result']); w.writerows(res)
    lines = []
    for su in suites:
        R = [r for r in res if r[0] == su]
        bad = sum(1 for r in R if not isinstance(r[4], int))
        gap = sum(v['start'] - v['ref'] for v in S[su].values())
        per_seed = []
        for sd in seeds:
            g = sum(max(0, r[3] - r[4]) for r in R if r[2] == sd and isinstance(r[4], int)); per_seed.append(g)
        best = {}
        for r in R:
            if isinstance(r[4], int): best[r[1]] = min(best.get(r[1], r[3]), r[4])
        g_best = sum(S[su][k]['start'] - v for k, v in best.items())
        hit = sum(1 for k, v in best.items() if v <= S[su][k]['ref'])
        mean = sum(per_seed) / len(per_seed)
        lines.append(f'| {ts} | {a.name} | {su} | {a.secs:g}s×{len(seeds)} | {mean / gap:.1%} (mean {mean:.1f}/{gap}) | '
                     f'{g_best / gap:.1%} | {hit}/{len(S[su])} | {bad} | {a.args or "-"} |')
    if a.nolog: print('\n'.join(lines)); print(f'wall {wall:.0f}s (not logged)'); return
    new = not os.path.exists(LOG)
    with open(LOG, 'a') as f:
        if new:
            f.write('# 엔진 벤치 기록 (bench.py, 회수율 = 이득/갭)\n\n'
                    '| 시각 | 엔진 | suite | CPU/퍼즐 | 회수율(시드 평균) | 회수율(best-of-seeds) | ref 도달 | 무효/에러 | 인자 |\n'
                    '|---|---|---|---|---|---|---|---|---|\n')
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines)); print(f'wall {wall:.0f}s tasks {len(tasks)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['setup', 'run'])
    ap.add_argument('--puzzles', default='data/puzzles.csv')
    ap.add_argument('--bin', default='bin/walk'); ap.add_argument('--name', default='')
    ap.add_argument('--args', default=''); ap.add_argument('--secs', type=float, default=60)
    ap.add_argument('--seeds', default='1,2'); ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--suites', default='recov,redisc')
    ap.add_argument('--nolog', action='store_true', help='dev runs: print only, do not append to BENCH.md')
    a = ap.parse_args()
    if a.cmd == 'setup': setup(a)
    else:
        a.name = a.name or os.path.basename(a.bin); run(a)
