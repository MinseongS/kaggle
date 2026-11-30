"""dqi kmx 의 INFO_TAG @enter/@exit 단계별 정적 Toffoli (조건 블록 밖/안), HMR, PUSH_CONDITION 수 (텍스트만 읽음).
최상위 단계 이름 (첫 @enter 가 열린 깊이 1) 기준으로 합산. Usage: uv run python src/dqi_stage_ledger.py a.kmx [b.kmx]"""
import sys, collections
def ledger(path):
    st = []; agg = collections.OrderedDict(); depth = 0
    with open(path) as fh:
        for line in fh:
            if line.startswith("INFO_TAG"):
                tag = line.split('"')[1]
                if tag.startswith("@enter:"): st.append(tag[7:])
                elif tag.startswith("@exit:") and st: st.pop()
                continue
            if line.startswith(("REGISTER", "APPEND")): continue
            op = line.split(' ', 1)[0].rstrip()
            if op == "PUSH_CONDITION": depth += 1
            elif op == "POP_CONDITION": depth -= 1
            key = st[0] if st else "(none)"
            a = agg.setdefault(key, [0, 0, 0, 0])
            if op in ("CCX", "CCZ", "CSWAP"):
                a[1 if (depth > 0 or " if " in line) else 0] += 1
            elif op == "HMR": a[2] += 1
            elif op == "PUSH_CONDITION": a[3] += 1
    return agg
res = [ledger(p) for p in sys.argv[1:]]
keys = list(res[0].keys()) + [k for r in res[1:] for k in r if k not in res[0]]
print(f"{'stage':28s}" + "".join(f" | {'tof':>7s} {'condTof':>7s} {'HMR':>6s} {'PUSH':>5s}" for _ in res))
tot = [[0, 0, 0, 0] for _ in res]
for k in keys:
    row = f"{k[:28]:28s}"
    for i, r in enumerate(res):
        v = r.get(k, [0, 0, 0, 0]); row += f" | {v[0]:7d} {v[1]:7d} {v[2]:6d} {v[3]:5d}"
        for j in range(4): tot[i][j] += v[j]
    print(row)
print(f"{'TOTAL':28s}" + "".join(f" | {t[0]:7d} {t[1]:7d} {t[2]:6d} {t[3]:5d}" for t in tot))
