"""H1c: 공개 정규화 시프터 (CSWAP 열) 에서 출발하는 대근방 탐색. 창 [a, a+k) 의 k 단계를 k-1 개 자유 단계 (쌍·발화 자유) 로
바꿔도 모든 경우가 만족되는지 SAT 로 판정 (창 밖 쌍은 고정, 발화는 전 단계 자유). 성공하면 망을 갱신하고 반복.
모형: 칸 0..W-1, 경우 b=1..W: 데이터 k (k<b-1) 가 칸 k → 칸 k+W-b. 0/선행 1 칸은 제약 없음. CSWAP 마다 발화 = b 의 임의 함수 (무료).
Usage: uv run python src/shifter_lns.py --net outputs/research/h1c/pub44.json --k 4 --minutes 60 --out best.json"""
import argparse, itertools, json, random, time
from pysat.solvers import Cadical153

W = 22


class Enc:
    def __init__(self): self.n = 0; self.cl = []
    def v(self): self.n += 1; return self.n


def feasible(steps, budget=200000):
    """steps: list of (p,q) or None (free). Returns new steps list (with pairs filled) and fire sets, or None."""
    e = Enc(); cl = e.cl
    pairs = list(itertools.combinations(range(W), 2))
    sel = {}
    for t, st in enumerate(steps):
        if st is None:
            ls = []
            for pi in range(len(pairs)):
                sel[(t, pi)] = e.v(); ls.append(sel[(t, pi)])
            cl.append(ls)
            for a_, b_ in itertools.combinations(ls, 2): cl.append([-a_, -b_])
    fire = {}
    for b in range(1, W + 1):
        L = b - 1
        if L == 0: continue
        # cell content vars: cur[i][d] (d data index) ; None means known false
        cur = [[None] * L for _ in range(W)]
        TRUE = e.v(); cl.append([TRUE])
        for k in range(L): cur[k][k] = TRUE
        for t, st in enumerate(steps):
            f = e.v(); fire[(t, b)] = f
            if st is not None:
                p, q = st
                newp = [None] * L; newq = [None] * L
                for d in range(L):
                    a, c = cur[p][d], cur[q][d]
                    if a is None and c is None: continue
                    # new_p = f ? c : a ; new_q = f ? a : c
                    for (tgt_list, keep, swap_in) in ((newp, a, c), (newq, c, a)):
                        nv = e.v()
                        # nv <-> (f & swap_in) | (!f & keep)
                        if swap_in is not None:
                            cl.append([-nv, -f, swap_in]); cl.append([nv, -f, -swap_in])
                        else:
                            cl.append([-nv, -f])
                        if keep is not None:
                            cl.append([-nv, f, keep]); cl.append([nv, f, -keep])
                        else:
                            cl.append([-nv, f])
                        tgt_list[d] = nv
                cur[p] = newp; cur[q] = newq
            else:
                acts = {}
                for pi, (p, q) in enumerate(pairs):
                    a_ = e.v(); acts[pi] = a_
                    cl.append([-a_, sel[(t, pi)]]); cl.append([-a_, f]); cl.append([a_, -sel[(t, pi)], -f])
                new = [[None] * L for _ in range(W)]
                for i in range(W):
                    touch = [(pi, (q if p == i else p)) for pi, (p, q) in enumerate(pairs) if i in (p, q)]
                    for d in range(L):
                        srcs = [cur[i][d]] + [cur[o][d] for _, o in touch]
                        if all(s is None for s in srcs): continue
                        nv = e.v(); new[i][d] = nv
                        tl = [acts[pi] for pi, _ in touch]
                        keep = cur[i][d]
                        # no active touch -> nv <-> keep
                        if keep is not None:
                            cl.append([-nv, keep] + tl); cl.append([nv, -keep] + tl)
                        else:
                            cl.append([-nv] + tl)
                        for pi, o in touch:
                            s = cur[o][d]
                            if s is not None:
                                cl.append([-acts[pi], -nv, s]); cl.append([-acts[pi], nv, -s])
                            else:
                                cl.append([-acts[pi], -nv])
                cur = new
        for k in range(L):
            v = cur[k + W - b][k]
            if v is None: return None
            cl.append([v])
    with Cadical153(bootstrap_with=cl) as S:
        S.conf_budget(budget)
        r = S.solve_limited()
        if not r: return None
        m = set(l for l in S.get_model() if l > 0)
    out = []
    for t, st in enumerate(steps):
        if st is None:
            pi = [pi for pi in range(len(pairs)) if sel[(t, pi)] in m][0]; st = pairs[pi]
        out.append((tuple(st), [b for b in range(2, W + 1) if fire[(t, b)] in m]))
    return out


def prune(net):
    """발화가 없는 단계 / 데이터를 옮기지 않는 단계 제거."""
    keep = []
    for (pq, fs) in net:
        if fs: keep.append((pq, fs))
    return keep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--net", required=True); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--minutes", type=float, default=30); ap.add_argument("--out"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=200000); ap.add_argument("--scatter", action="store_true")
    a = ap.parse_args(); rng = random.Random(a.seed)
    net = [(tuple(pq), fs) for pq, fs in json.load(open(a.net))["net"]]
    pairs = [pq for pq, _ in net]
    chk = feasible(pairs)
    print("start", len(pairs), "feasible:", chk is not None, flush=True)
    t0 = time.time(); tried = 0
    while time.time() - t0 < a.minutes * 60:
        K = len(pairs); k = min(a.k, K)
        st = rng.randrange(0, K - k + 1)
        if a.scatter:
            idx = sorted(rng.sample(range(K), k)); drop = idx[-1]
            trial = [None if i in idx[:-1] else pq for i, pq in enumerate(pairs) if i != drop]
        else:
            trial = pairs[:st] + [None] * (k - 1) + pairs[st + k:]
        tried += 1
        res = feasible(trial, a.budget)
        if res is not None:
            res = prune(res)
            pairs = [pq for pq, _ in res]
            print(f"[{time.time() - t0:.0f}s] improved -> {len(pairs)} (window {st}..{st + k}, tries {tried})", flush=True)
            if a.out: json.dump(dict(net=[[list(pq), fs] for pq, fs in res]), open(a.out, "w"))
    print("final", len(pairs), "tries", tried)
