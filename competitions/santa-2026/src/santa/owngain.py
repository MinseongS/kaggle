"""Own contribution = sum over puzzles of max(0, floor_len - best_len) (best includes own outputs)."""
import csv, json, sys
csv.field_size_limit(1 << 30)
f = {r['id']: len(json.loads(r['program'])) for r in csv.DictReader(open(sys.argv[1]))}
b = {r['id']: len(json.loads(r['program'])) for r in csv.DictReader(open(sys.argv[2]))}
g = sum(max(0, f[i] - b[i]) for i in f); n = sum(f[i] > b[i] for i in f)
print(f'-{g} ({n} puzzles)')
