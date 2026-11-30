"""H1c: invsqrt 형태 시프터 망을 w → w+1 로 키운다. w 최적망 (쌍 열) 을 새 칸에 끼워 넣고 (아래에 칸 추가: i→i+1, 또는 위: i→i)
자유 단계 2개 (쌍·발화 자유) 를 임의 위치에 넣어 SAT 로 가능한지 판정, 처음 성공을 채택해 반복.
Usage: uv run python src/shifter_grow.py --base outputs/research/h1c/inv_w8.json --wmax 22 --extra 2 --workers 6 --out-prefix outputs/research/h1c/grow"""
import argparse, itertools, json, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import shifter_lns as L


def try_one(args):
    W, steps = args
    L.W = W
    return L.feasible(steps, budget=500000), steps


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--wmax", type=int, default=22)
    ap.add_argument("--extra", type=int, default=2); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--out-prefix", required=True)
    a = ap.parse_args()
    d = json.load(open(a.base)); w = d["w"]; pairs = [tuple(p) for p, _ in d["seq"]]
    print(f"base w={w} K={len(pairs)}", flush=True)
    while w < a.wmax:
        W = w + 1; K = len(pairs); found = None; t0 = time.time()
        cands = []
        for c in range(W):
            f = lambda i: i + 1 if i >= c else i
            mp = [(f(p), f(q)) for p, q in pairs]
            for pos in itertools.combinations(range(K + a.extra), a.extra):
                steps = []; it = iter(mp)
                for s in range(K + a.extra):
                    steps.append(None if s in pos else next(it))
                cands.append((W, steps))
        with ProcessPoolExecutor(a.workers) as ex:
            futs = [ex.submit(try_one, c) for c in cands]
            for f in as_completed(futs):
                res, steps = f.result()
                if res is not None:
                    found = res
                    for g in futs: g.cancel()
                    break
        if found is None:
            print(f"w={W}: no extension with +{a.extra} among {len(cands)} candidates ({time.time() - t0:.0f}s)", flush=True); break
        found = [(pq, fs) for pq, fs in found if fs]
        pairs = [pq for pq, _ in found]; w = W
        print(f"w={W}: K={len(pairs)} ({time.time() - t0:.0f}s)", flush=True)
        json.dump(dict(w=W, K=len(pairs), net=[[list(pq), fs] for pq, fs in found]), open(f"{a.out_prefix}_w{W}.json", "w"))
