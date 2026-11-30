"""H3 eval (b): fold-safe FP score + w * profile log-lik on real PubChem candidates (sim2 npx molecules).

Queries: sim2 molecules that have an enveda profile label (enveda-np-examples / enveda-180 inchikey14 in
outputs/h3/labels.parquet). Candidates: sim2_rows of that molecule (PubChem 10ppm window, out-of-fold FPNet fz),
top --top by fz, truth included only if it is really in the exported rows. Profile models: retrained per identity fold
on the cached outputs/h3 labels/features (model k never sees fold k). Candidates that are in model k's training set
(enveda molecules of other folds) get in-sample profile predictions -> reported with and without them.
Score = z_fz + w * loglik (z_fz = (fz - fz_mu) / fz_sd). w chosen nested over folds; also a fixed grid.
Metrics: MRR@25 and top-1 over queries (truth absent -> 0), paired bootstrap vs w=0.

usage: uv run python -m casmi.adduct_profile_b [--h3 outputs/h3] [--top 300]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from casmi.adduct_profile import AD, FOLDS, build_features, log

TARGETS = AD + ['any_pos', 'any_neg']
WS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]


def rank_metrics(score: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    if not truth.any():
        return 0.0, 0.0
    s = score[truth].max()
    r = 1 + (score > s).sum() + 0.5 * ((score == s).sum() - 1)
    return (1 / r if r <= 25 else 0.0), float(r == 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h3', default='outputs/h3')
    ap.add_argument('--sim2', default='data/ext/sim2')
    ap.add_argument('--top', type=int, default=300)
    ap.add_argument('--rounds', type=int, default=400)
    ap.add_argument('--procs', type=int, default=10)
    a = ap.parse_args()
    import lightgbm as lgb

    lab = pd.read_parquet(f'{a.h3}/labels.parquet')
    mols = pd.read_parquet(f'{a.sim2}/sim2_mols.parquet')
    q = mols.merge(lab, left_on='ik14', right_on='inchikey14', how='inner')
    log('sim2 molecules with enveda profile', len(q), 'npx', int(q.npx.sum()), q.src.value_counts().to_dict())

    rows = pd.read_parquet(f'{a.sim2}/sim2_rows.parquet', columns=['ik14', 'cand_ik14', 'smiles', 'fz', 'is_truth'])
    rows = rows[rows.ik14.isin(q.ik14)]
    rows = rows.sort_values(['ik14', 'fz'], ascending=[True, False]).groupby('ik14').head(a.top).reset_index(drop=True)
    log('candidate rows', len(rows), 'truth present', int(rows.groupby('ik14').is_truth.any().sum()))

    # profile training data (cached)
    st = pd.read_parquet(FOLDS, columns=['inchikey14', 'formula', 'fold_identity']).drop_duplicates('inchikey14')
    names = json.load(open(f'{a.h3}/feature_names.json'))
    X = np.load(f'{a.h3}/features.npy')
    # rebuild the row index used by adduct_profile (structures in labeled formula groups, same order)
    st = st.reset_index(drop=True)
    st['labeled'] = st.inchikey14.isin(lab.inchikey14)
    st = st[st.formula.isin(set(st.formula[st.labeled]))].reset_index(drop=True)
    assert len(st) == len(X), (len(st), len(X))
    row = pd.Series(np.arange(len(st)), index=st.inchikey14)
    lab = lab[lab.inchikey14.isin(row.index)].reset_index(drop=True)
    lab['row'] = row[lab.inchikey14].values
    lab['fold'] = st.fold_identity.values[lab.row]
    fold_of = dict(zip(lab.inchikey14, lab.fold))

    t0 = time.time()
    uniq = rows.drop_duplicates('smiles').smiles.tolist()
    XC, _ = build_features(uniq, a.procs)
    cidx = pd.Series(np.arange(len(uniq)), index=uniq)
    rows['xc'] = cidx[rows.smiles].values
    log(f'candidate features {XC.shape} in {time.time() - t0:.0f}s')

    q['fold'] = q.ik14.map(fold_of).fillna(q['fold']).astype(int)
    params = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.5,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=a.procs)
    PC = {t: np.zeros(len(rows), np.float32) for t in TARGETS}
    rows['qfold'] = rows.ik14.map(dict(zip(q.ik14, q.fold)))
    rows['cand_trained'] = [(c in fold_of) and (fold_of[c] != k) for c, k in zip(rows.cand_ik14, rows.qfold)]
    for k in sorted(q.fold.unique()):
        tr = lab[lab.fold != k]
        m_rows = (rows.qfold == k).values
        if not m_rows.any():
            continue
        for t in TARGETS:
            m = lgb.train(params, lgb.Dataset(X[tr.row.values], tr[t].values), num_boost_round=a.rounds)
            PC[t][m_rows] = m.predict(XC[rows.xc.values[m_rows]])
        log(f'fold {k} profile models done')

    eps = 1e-4
    ll = np.zeros(len(rows))
    ll7 = np.zeros(len(rows))
    qy = q.set_index('ik14')
    for t in TARGETS:
        p = np.clip(PC[t], eps, 1 - eps)
        y = qy.loc[rows.ik14, t].values.astype(float)
        term = y * np.log(p) + (1 - y) * np.log(1 - p)
        ll += term
        if t in AD:
            ll7 += term
    mu = rows.ik14.map(dict(zip(mols.ik14, mols.fz_mu))).values
    sd = rows.ik14.map(dict(zip(mols.ik14, mols.fz_sd))).values
    rows['zfz'] = (rows.fz.values - mu) / sd
    rows['ll'] = ll
    rows['ll7'] = ll7
    rows.drop(columns=['smiles']).to_parquet(f'{a.h3}/eval_b_rows.parquet')

    rng = np.random.default_rng(0)
    out = {}
    for setname, keep in [('all_cands', np.ones(len(rows), bool)), ('untrained_cands', ~rows.cand_trained.values)]:
        for llname in ['ll', 'll7']:
            R = rows[keep]
            per = []  # per query: fold, npx, metrics for each w
            for ik, g in R.groupby('ik14'):
                truth = g.is_truth.values.astype(bool)
                rec = dict(ik=ik, fold=int(g.qfold.iloc[0]), npx=bool(qy.loc[ik, 'npx']))
                for w in WS:
                    rec[f'rr{w}'], rec[f't1{w}'] = rank_metrics(g.zfz.values + w * g[llname].values, truth)
                per.append(rec)
            P = pd.DataFrame(per)
            # nested w: choose on other folds by MRR
            nested_rr, nested_t1, chosen = np.zeros(len(P)), np.zeros(len(P)), {}
            for k in P.fold.unique():
                o = P[P.fold != k]
                wb = max(WS, key=lambda w: o[f'rr{w}'].mean())
                chosen[int(k)] = wb
                mk = (P.fold == k).values
                nested_rr[mk] = P.loc[mk, f'rr{wb}'].values
                nested_t1[mk] = P.loc[mk, f't1{wb}'].values
            P['rr_nested'], P['t1_nested'] = nested_rr, nested_t1

            def stat(d, col_rr, col_t1):
                drr = d[col_rr].values - d['rr0.0'].values
                dt1 = d[col_t1].values - d['t10.0'].values
                bi = rng.integers(0, len(d), (2000, len(d)))
                b1 = dt1[bi].mean(1)
                return dict(n=len(d), base_mrr=round(float(d['rr0.0'].mean()), 4), base_top1=round(float(d['t10.0'].mean()), 4),
                            d_mrr=round(float(drr.mean()), 4), d_mrr_se=round(float(drr[bi].mean(1).std()), 4),
                            d_top1=round(float(dt1.mean()), 4), d_top1_ci95=[round(float(np.quantile(b1, .025)), 4),
                                                                              round(float(np.quantile(b1, .975)), 4)])
            res = dict(chosen_w=chosen)
            for sub, f in [('all', lambda d: d), ('npx', lambda d: d[d.npx]), ('e180', lambda d: d[~d.npx])]:
                d = f(P)
                if len(d) == 0:
                    continue
                res[sub] = dict(nested=stat(d, 'rr_nested', 't1_nested'),
                                grid={w: stat(d, f'rr{w}', f't1{w}') for w in WS[1:]})
            out[f'{setname}/{llname}'] = res
    json.dump(out, open(f'{a.h3}/result_b.json', 'w'), indent=1)
    for k, v in out.items():
        for sub in ['all', 'npx', 'e180']:
            if sub in v:
                log(k, sub, 'w', v['chosen_w'], v[sub]['nested'])


if __name__ == '__main__':
    main()
