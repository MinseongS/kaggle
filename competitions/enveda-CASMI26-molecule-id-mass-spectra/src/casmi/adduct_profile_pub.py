"""H3 eval (b'): profile log-lik on top of the PUBLIC PubChem-channel rule (z + 0.15 * public_pop), not FP alone.

Input: outputs/h3/eval_b_rows.parquet (from casmi.adduct_profile_b: fold-safe zfz, ll, ll7 per candidate) joined with
sim2 prior columns. Score = zfz + lam * public_pop + w * ll, lam fixed at the public 0.15 (also 0.0 for reference),
w chosen nested over identity folds. Candidate keys (InChIKey14) collapsed to their best row (like sim2_eval.mrr_of).
Metrics: MRR@25, top-1, paired bootstrap vs w=0 on npx / e180.

usage: uv run python -m casmi.adduct_profile_pub [--h3 outputs/h3]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from casmi.sim2_eval import public_pop

WS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]


def per_query(R: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    d = R.assign(_s=score).sort_values(['ik14', '_s'], ascending=[True, False], kind='stable')
    d = d.drop_duplicates(['ik14', 'cand_ik14'])
    d['_r'] = d.groupby('ik14').cumcount() + 1
    t = d[d.is_truth].groupby('ik14')._r.min().reindex(R.ik14.unique())
    rr = (1.0 / t).where(t <= 25, 0.0).fillna(0.0)
    t1 = (t == 1).astype(float)
    return pd.DataFrame({'rr': rr, 't1': t1})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h3', default='outputs/h3')
    ap.add_argument('--sim2', default='data/ext/sim2')
    a = ap.parse_args()
    R = pd.read_parquet(f'{a.h3}/eval_b_rows.parquet')
    S = pd.read_parquet(f'{a.sim2}/sim2_rows.parquet',
                        columns=['ik14', 'cand_ik14', 'fz', 'lsid', 'lpmid', 'lsynonyms', 'np', 'src_mask', 'lotus_refs'])
    S = S[S.ik14.isin(R.ik14)].drop_duplicates(['ik14', 'cand_ik14', 'fz'])
    R = R.merge(S, on=['ik14', 'cand_ik14', 'fz'], how='left')
    assert R.lsid.notna().all()
    R['pop'] = public_pop(R)
    mols = pd.read_parquet(f'{a.sim2}/sim2_mols.parquet', columns=['ik14', 'src'])
    npx = set(mols.ik14[mols.src == 'npx'])
    folds = R.groupby('ik14').qfold.first()
    rng = np.random.default_rng(0)
    out = {}
    for lam in (0.15, 0.0):
        for llname in ('ll', 'll7'):
            for setname, keep in [('all_cands', np.ones(len(R), bool)), ('untrained_cands', ~R.cand_trained.values)]:
                Rk = R[keep]
                base = Rk.zfz.values + lam * Rk['pop'].values
                M = {w: per_query(Rk, base + w * Rk[llname].values) for w in WS}
                ix = M[0.0].index
                fq = folds.reindex(ix).values
                nrr, nt1, chosen = np.zeros(len(ix)), np.zeros(len(ix)), {}
                for k in np.unique(fq):
                    o = fq != k
                    wb = max(WS, key=lambda w: M[w].rr.values[o].mean())
                    chosen[int(k)] = wb
                    nrr[~o], nt1[~o] = M[wb].rr.values[~o], M[wb].t1.values[~o]
                res = {'chosen_w': chosen}
                for sub in ('npx', 'e180'):
                    m = np.array([(i in npx) == (sub == 'npx') for i in ix])
                    drr = nrr[m] - M[0.0].rr.values[m]
                    dt1 = nt1[m] - M[0.0].t1.values[m]
                    bi = rng.integers(0, m.sum(), (2000, m.sum()))
                    b1 = dt1[bi].mean(1)
                    res[sub] = dict(n=int(m.sum()), base_mrr=round(float(M[0.0].rr.values[m].mean()), 4),
                                    base_top1=round(float(M[0.0].t1.values[m].mean()), 4),
                                    d_mrr=round(float(drr.mean()), 4), d_mrr_se=round(float(drr[bi].mean(1).std()), 4),
                                    d_top1=round(float(dt1.mean()), 4),
                                    d_top1_ci95=[round(float(np.quantile(b1, .025)), 4), round(float(np.quantile(b1, .975)), 4)],
                                    grid_w03_d_top1=round(float((M[0.3].t1.values[m] - M[0.0].t1.values[m]).mean()), 4))
                key = f'lam{lam}/{llname}/{setname}'
                out[key] = res
                print(key, 'w', chosen, 'npx', res['npx'], 'e180', res['e180'], flush=True)
    json.dump(out, open(f'{a.h3}/result_pub.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
