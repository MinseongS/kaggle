"""Exact local replica of the Santa 2026 metric (rules from data-description/evaluation pages)."""
import csv, json, sys

MAX_REG, MAX_INSTR, MAX_BYTES = 48, 4096, 131072


def load_puzzles(path):
    out = {}
    for r in csv.DictReader(open(path)):
        out[r['id']] = dict(start=json.loads(r['starting_values']), targets=json.loads(r['targets']),
                            limit=int(r['value_limit']), regs=int(r['registers']),
                            family=r.get('family'), tier=r.get('design_tier'))
    return out


def check(p, prog):
    """Return (ok, msg). prog: list of [op,i,j,d]."""
    if len(prog) > MAX_INSTR:
        return False, 'too many instructions'
    R = [None] * p['regs']
    for k, v in enumerate(p['start']):
        R[k] = v
    need = set(p['targets']) - set(x for x in R if x is not None)
    lim = p['limit']
    for n, ins in enumerate(prog):
        if not (isinstance(ins, list) and len(ins) == 4):
            return False, f'#{n} bad shape'
        op, i, j, d = ins
        if op not in '+-*/' or len(op) != 1:
            return False, f'#{n} bad op'
        for x in (i, j, d):
            if not (isinstance(x, int) and not isinstance(x, bool) and 0 <= x < p['regs']):
                return False, f'#{n} bad reg'
        a, b = R[i], R[j]
        if a is None or b is None:
            return False, f'#{n} undefined source'
        if op == '+': v = a + b
        elif op == '-':
            if a <= b: return False, f'#{n} non-positive sub'
            v = a - b
        elif op == '*': v = a * b
        else:
            if a % b: return False, f'#{n} inexact div'
            v = a // b
        if v > lim:
            return False, f'#{n} exceeds limit'
        R[d] = v
        need.discard(v)
    if need:
        return False, f'{len(need)} targets missing'
    return True, 'ok'


def score_file(sub_path, puz_path):
    P = load_puzzles(puz_path)
    total, seen = 0, set()
    for r in csv.DictReader(open(sub_path)):
        pid = r['id']
        if r['program'].encode() and len(r['program'].encode()) > MAX_BYTES:
            raise ValueError(f'{pid}: cell too large')
        prog = json.loads(r['program'])
        ok, msg = check(P[pid], prog)
        if not ok:
            raise ValueError(f'{pid}: {msg}')
        total += len(prog); seen.add(pid)
    missing = set(P) - seen
    if missing:
        raise ValueError(f'{len(missing)} puzzles missing')
    return total


if __name__ == '__main__':
    print(score_file(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'data/puzzles.csv'))
