import sys,os,json,csv
# bench_input.py SUITE N  -> 2-line engine input for the first N puzzles of data/bench/<SUITE>_start.csv (run from comp root)
sys.path.insert(0,'src')
from santa.verify import load_puzzles
from santa.run import to_line
csv.field_size_limit(1<<30)
P=load_puzzles('data/puzzles.csv')
suite=sys.argv[1]; n=int(sys.argv[2])
rows=list(csv.DictReader(open(f'data/bench/{suite}_start.csv')))[:n]
for r in rows:
    prog=json.loads(r['program']); k=r['id']
    print(to_line(k,P[k])); print(f"{len(prog)} "+' '.join(f'{o} {x} {y} {z}' for o,x,y,z in prog))
