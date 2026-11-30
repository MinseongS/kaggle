"""H4 stage 1 (GPU 0): rank-1 arbiter feasibility on the sim2v2 PubChem channel (scenario B).

For every molecule, take the public V17 channel order (S) top-3. Build pairs (rank-1 vs rank-k, k=2,3) with
difference features (S, zf, raw_fz, sc1, pop and its parts) + context (S margin, mass, Tanimoto(1,k)).
Label = rank-k candidate is the truth. LightGBM, identity folds (sim2v2 mols.fold) -> out-of-fold p.
Swap rule: per molecule take the k with max p; if p > tau, move it to rank 1 (others shift).
tau is chosen nested (inner 4 folds of the training part) to maximise MRR; we also report the full tau curve.

Metrics per group (npx = enveda np-examples, lib): headroom (truth at 2/3), swap precision, coverage, channel MRR@25 delta.
H4 criteria (HYPOTHESES): precision >= 0.65, coverage >= 5%, FL-replay delta >= +0.004 (not computed here: channel only).

usage: uv run python -m casmi.h4_arbiter [--out outputs/h4/arbiter_v1.json]
"""
from __future__ import annotations

import argparse
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')
D = 'data/ext/sim2v2'
NUM = ['S', 'zf', 'raw_fz', 'sc1', 'pop', 'ls', 'lp', 'syn', 'np_flag', 'src1', 'lotus']
K = 3
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return GEN.GetFingerprint(m) if m is not None else None


def build_pairs(rows: pd.DataFrame, mols: pd.DataFrame) -> pd.DataFrame:
    out = []
    mm = mols.set_index('ik14')
    for ik, g in rows.groupby('ik14', sort=False):
        g = g.sort_values('rank').head(K)
        if len(g) < 2:
            continue
        top = g.iloc[0]
        f1 = fp(top.smiles)
        for j in range(1, len(g)):
            c = g.iloc[j]
            d = {'ik14': ik, 'k': j + 1, 'y': bool(c.is_truth), 'top_truth': bool(top.is_truth)}
            for col in NUM:
                d['d_' + col] = float(c[col]) - float(top[col])
                d['c_' + col] = float(c[col])
            d['margin12'] = float(g.iloc[0].S - g.iloc[1].S)
            d['mass'] = float(mm.loc[ik, 'mass'])
            d['n_window'] = float(mm.loc[ik, 'n_window'])
            fk = fp(c.smiles)
            d['tani'] = DataStructs.TanimotoSimilarity(f1, fk) if f1 is not None and fk is not None else np.nan
            out.append(d)
    return pd.DataFrame(out)


FEAT = None
PARAMS = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_data_in_leaf=40, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0)


def fit_pred(tr: pd.DataFrame, te: pd.DataFrame, rounds=300):
    m = lgb.train(PARAMS, lgb.Dataset(tr[FEAT], tr.y.astype(int)), rounds)
    return m.predict(te[FEAT])


def rr(rank):
    return np.where((rank >= 1) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)


def apply_swap(mol: pd.DataFrame, pairs: pd.DataFrame, tau: float):
    """mol: one row per molecule with truth_rank (S order, nan/>25 = miss). pairs carry column p.
    returns new truth rank array and swap info."""
    best = pairs.sort_values('p', ascending=False).drop_duplicates('ik14').set_index('ik14')
    tr = mol.truth_rank.values.astype(float)
    new = tr.copy()
    swapped = np.zeros(len(mol), bool)
    hit = np.zeros(len(mol), bool)
    for i, ik in enumerate(mol.ik14.values):
        if ik not in best.index or best.at[ik, 'p'] <= tau:
            continue
        k = int(best.at[ik, 'k'])
        swapped[i] = True
        t = tr[i]
        if t == k:
            new[i] = 1
            hit[i] = True
        elif np.isfinite(t) and t < k:  # truth at 1..k-1 shifts down by one
            new[i] = t + 1
    return new, swapped, hit


def summarize(mol, new, swapped, hit):
    base = rr(np.nan_to_num(mol.truth_rank.values.astype(float), nan=999))
    nw = rr(np.nan_to_num(new, nan=999))
    n = len(mol)
    ns = int(swapped.sum())
    return dict(n=n, base_mrr=round(float(base.mean()), 4), delta=round(float((nw - base).mean()), 4),
                delta_se=round(float((nw - base).std(ddof=1) / np.sqrt(n)), 4) if n > 1 else None,
                swaps=ns, coverage=round(ns / n, 4), precision=round(float(hit.sum() / ns), 3) if ns else None,
                swaps_hurting_top1=int((swapped & (mol.truth_rank.values == 1)).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='outputs/h4/arbiter_v1.json')
    ap.add_argument('--feat', choices=['all', 'spectral'], default='all',
                    help='spectral = drop prior/popularity features (selection-bias check: sim2 truths are NP-library molecules)')
    a = ap.parse_args()
    rows = pd.read_parquet(f'{D}/sim2v2_rows.parquet')
    mols = pd.read_parquet(f'{D}/sim2v2_mols.parquet')
    mols = mols[mols.ik14.isin(rows.ik14.unique())].copy()
    tr_rank = rows[rows.is_truth].groupby('ik14')['rank'].min()
    mols['truth_rank'] = mols.ik14.map(tr_rank).astype(float)
    mols['grp'] = np.where(mols.src.astype(str) == 'npx', 'npx', 'lib')
    pairs = build_pairs(rows, mols)
    pairs = pairs.merge(mols[['ik14', 'fold', 'grp']], on='ik14')
    global FEAT
    FEAT = [c for c in pairs.columns if c.startswith(('d_', 'c_'))] + ['margin12', 'mass', 'n_window', 'tani', 'k']
    if a.feat == 'spectral':
        FEAT = [c for c in FEAT if not c.endswith(('_pop', '_ls', '_lp', '_syn', '_np_flag', '_src1', '_lotus', '_S'))]
    print('features', FEAT, flush=True)
    print('pairs', pairs.shape, 'pos', int(pairs.y.sum()), flush=True)

    taus = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    pairs['p'] = np.nan
    chosen = {}
    for f in sorted(mols.fold.unique()):
        trp = pairs[pairs.fold != f]
        tep = pairs.fold == f
        pairs.loc[tep, 'p'] = fit_pred(trp, pairs[tep])
        # nested tau on the training folds
        inner = trp.copy()
        inner['p'] = np.nan
        for g in sorted(trp.fold.unique()):
            m_ = inner.fold == g
            inner.loc[m_, 'p'] = fit_pred(trp[trp.fold != g], trp[m_])
        im = mols[mols.ik14.isin(inner.ik14)]
        best_tau, best_d = 1.01, 0.0
        for t in taus:
            new, sw, hit = apply_swap(im, inner, t)
            d = summarize(im, new, sw, hit)['delta']
            if d > best_d:
                best_tau, best_d = t, d
        chosen[int(f)] = best_tau
        print(f'fold {f}: nested tau {best_tau} (inner delta {best_d:+.4f})', flush=True)

    res = {'headroom': {}, 'nested': {}, 'curve': {}, 'chosen_tau': chosen,
           'importance_note': 'channel-level (scenario B) only; not a final-list delta'}
    for gname in ['all', 'npx', 'lib']:
        mg = mols if gname == 'all' else mols[mols.grp == gname]
        t = mg.truth_rank
        res['headroom'][gname] = dict(n=len(mg), r1=int((t == 1).sum()), r2=int((t == 2).sum()), r3=int((t == 3).sum()))
        # nested: per-fold tau
        news, sws, hits = [], [], []
        parts = []
        for f, tau in chosen.items():
            mf = mg[mg.fold == f]
            new, sw, hit = apply_swap(mf, pairs[pairs.fold == f], tau)
            parts.append((mf, new, sw, hit))
        mcat = pd.concat([p[0] for p in parts])
        res['nested'][gname] = summarize(mcat, np.concatenate([p[1] for p in parts]),
                                         np.concatenate([p[2] for p in parts]), np.concatenate([p[3] for p in parts]))
        res['curve'][gname] = {str(tau): summarize(mg, *apply_swap(mg, pairs[pairs.ik14.isin(mg.ik14)], tau))
                               for tau in taus}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pairs.drop(columns=[]).to_parquet(a.out.replace('.json', '_pairs.parquet'))
    json.dump(res, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
