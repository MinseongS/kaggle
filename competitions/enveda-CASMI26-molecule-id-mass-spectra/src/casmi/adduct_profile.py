"""H3: molecule-level adduct / polarity profile -> discriminate same-formula isomers (HYPOTHESES H3, eval (a)).

Labels (per inchikey14, enveda-180 + enveda-np-examples, timsTOF): presence of each visible-test adduct (7) over all
spectra of the molecule, any-pos / any-neg spectrum, and log10(max bpi neg / max bpi pos) when both polarities exist.
Features: RDKit descriptors (all of Descriptors._descList) + Morgan count r2 512 (from structures.parquet smiles).
Model: LightGBM per label, identity fold (structures.fold_identity) 5-fold. Model k never sees fold k.
Eval (a): for each held-out molecule q (fold k), candidates = same-formula structures not in model k's training set
(fold k, or never an enveda molecule). Score = log-lik of q's observed profile under each candidate's predicted
profile. MRR / top-1 of the truth vs the random baseline (H_n / n). Subsets: e180, npx.

usage: uv run python -m casmi.adduct_profile [--out outputs/h3] [--rounds 400] [--procs 10]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = 'data'
FOLDS = f'{ROOT}/ext/panel/casmi26-identity-disjoint-validation-folds/structures.parquet'
AD = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+CH2O2-H]-', '[M+Cl]-']
LIBS = ['enveda-180', 'enveda-np-examples']
NBITS = 512


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ---------------------------------------------------------------- labels
def build_labels() -> pd.DataFrame:
    t = pq.read_table(f'{ROOT}/comp/train.parquet',
                      columns=['ingest_lib', 'inchikey14', 'adduct', 'ionization_mode', 'base_peak_intensity'],
                      filters=[('ingest_lib', 'in', LIBS)]).to_pandas()
    t['pos'] = t.adduct.str.endswith('+')
    g = t.groupby('inchikey14')
    lab = pd.DataFrame({'npx': g.ingest_lib.agg(lambda s: (s == 'enveda-np-examples').any()),
                        'n_spec': g.size()})
    for a in AD:
        lab[a] = g.adduct.agg(lambda s, a=a: (s == a).any()).astype(np.int8)
    lab['any_pos'] = g.pos.any().astype(np.int8)
    lab['any_neg'] = (~t.pos).groupby(t.inchikey14).any().astype(np.int8)
    bp = t[t.pos].groupby('inchikey14').base_peak_intensity.max()
    bn = t[~t.pos].groupby('inchikey14').base_peak_intensity.max()
    r = np.log10(bn / bp).dropna()
    lab['lratio'] = r.reindex(lab.index)
    return lab.reset_index()


# ---------------------------------------------------------------- features
def _feat_chunk(smiles: list[str]) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    nd = len(Descriptors._descList)
    out = np.full((len(smiles), nd + NBITS), np.nan, dtype=np.float32)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        for j, (_, f) in enumerate(Descriptors._descList):
            try:
                v = f(m)
                out[i, j] = v if np.isfinite(v) and abs(v) < 1e12 else np.nan
            except Exception:
                pass
        out[i, nd:] = np.minimum(gen.GetCountFingerprintAsNumPy(m), 255)
    return out


def build_features(smiles: list[str], procs: int) -> tuple[np.ndarray, list[str]]:
    from rdkit.Chem import Descriptors
    names = [n for n, _ in Descriptors._descList] + [f'mc{i}' for i in range(NBITS)]
    chunks = [smiles[i:i + 2000] for i in range(0, len(smiles), 2000)]
    with ProcessPoolExecutor(procs) as ex:
        parts = []
        for i, p in enumerate(ex.map(_feat_chunk, chunks)):
            parts.append(p)
            if i % 20 == 0:
                log(f'  feat chunk {i}/{len(chunks)}')
    return np.vstack(parts), names


# ---------------------------------------------------------------- eval helpers
def mean_rank(scores: np.ndarray, truth: int) -> float:
    """1-based rank of truth with ties averaged."""
    s = scores[truth]
    return 1 + (scores > s).sum() + 0.5 * ((scores == s).sum() - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='outputs/h3')
    ap.add_argument('--rounds', type=int, default=400)
    ap.add_argument('--procs', type=int, default=10)
    ap.add_argument('--max-cand', type=int, default=200)
    ap.add_argument('--smoke', type=int, default=0, help='keep only N random formula groups (pipeline test)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import lightgbm as lgb

    st = pd.read_parquet(FOLDS, columns=['inchikey14', 'smiles', 'formula', 'fold_identity'])
    st = st.drop_duplicates('inchikey14').reset_index(drop=True)
    log('structures', len(st))

    lp = f'{a.out}/labels.parquet'
    if os.path.exists(lp):
        lab = pd.read_parquet(lp)
    else:
        lab = build_labels()
        lab.to_parquet(lp)
    log('labeled molecules', len(lab), 'npx', int(lab.npx.sum()))
    log('label rates', {c: round(float(lab[c].mean()), 3) for c in AD + ['any_pos', 'any_neg']},
        'lratio n', int(lab.lratio.notna().sum()))

    # restrict structures to formula groups that contain a labeled molecule (candidates) to save feature time
    st['labeled'] = st.inchikey14.isin(lab.inchikey14)
    fset = sorted(set(st.formula[st.labeled]))
    if a.smoke:
        fset = list(np.random.default_rng(1).choice(fset, a.smoke, replace=False))
    fset = set(fset)
    st = st[st.formula.isin(fset)].reset_index(drop=True)
    log('structures in labeled formula groups', len(st), 'labeled', int(st.labeled.sum()))

    fp = f'{a.out}/features.npy'
    if os.path.exists(fp):
        X = np.load(fp)
        names = json.load(open(f'{a.out}/feature_names.json'))
        assert len(X) == len(st)
    else:
        t0 = time.time()
        X, names = build_features(st.smiles.tolist(), a.procs)
        np.save(fp, X)
        json.dump(names, open(f'{a.out}/feature_names.json', 'w'))
        log(f'features {X.shape} in {time.time() - t0:.0f}s')

    row = pd.Series(np.arange(len(st)), index=st.inchikey14)
    lab = lab[lab.inchikey14.isin(row.index)].reset_index(drop=True)
    lab['row'] = row[lab.inchikey14].values
    lab['fold'] = st.fold_identity.values[lab.row]
    lab['formula'] = st.formula.values[lab.row]

    targets = AD + ['any_pos', 'any_neg']
    P = {t: np.zeros((5, len(st)), dtype=np.float32) for t in targets}   # fold model k -> prediction for all structs
    R = np.zeros((5, len(st)), dtype=np.float32)
    params = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.5,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=a.procs)
    auc = {}
    from sklearn.metrics import roc_auc_score
    for k in range(5):
        tr = lab[lab.fold != k]
        va = lab[lab.fold == k]
        Xtr = X[tr.row.values]
        for t in targets:
            y = tr[t].values
            if y.min() == y.max():
                P[t][k] = y[0]
                continue
            m = lgb.train(params, lgb.Dataset(Xtr, y, free_raw_data=False), num_boost_round=a.rounds)
            P[t][k] = m.predict(X)
            yv = va[t].values
            if 0 < yv.sum() < len(yv):
                auc.setdefault(t, []).append(roc_auc_score(yv, P[t][k][va.row.values]))
        rr = tr[tr.lratio.notna()]
        m = lgb.train({**params, 'objective': 'regression'}, lgb.Dataset(X[rr.row.values], rr.lratio.values),
                      num_boost_round=a.rounds)
        R[k] = m.predict(X)
        log(f'fold {k} done; auc so far', {t: round(float(np.mean(v)), 3) for t, v in auc.items()})
    np.savez_compressed(f'{a.out}/preds.npz', R=R, **{t: P[t] for t in targets})

    # OOF ratio residual sigma
    oof_r = R[lab.fold.values, lab.row.values]
    msk = lab.lratio.notna().values
    resid = lab.lratio.values[msk] - oof_r[msk]
    sigma = float(np.std(resid))
    base_sigma = float(np.std(lab.lratio.values[msk]))
    log(f'lratio OOF rmse {sigma:.3f} vs const {base_sigma:.3f}; corr {np.corrcoef(lab.lratio.values[msk], oof_r[msk])[0, 1]:.3f}')

    # ---------------------------------------------------------------- eval (a)
    trained = np.zeros((5, len(st)), dtype=bool)          # trained[k, row]: row in model k's training set
    for k in range(5):
        trained[k, lab.row.values[lab.fold.values != k]] = True
    by_formula = st.groupby('formula').indices
    eps = 1e-4
    variants = {
        'adduct7': AD,
        'polarity2': ['any_pos', 'any_neg'],
        'hm2': ['[M+H]+', '[M-H]-'],
        'all9': targets,
    }
    rng = np.random.default_rng(0)
    recs = []
    is_lab = np.zeros(len(st), dtype=bool)
    is_lab[lab.row.values] = True
    YV = {t: lab[t].values.astype(np.float64) for t in targets}
    for qi, q in enumerate(lab[['inchikey14', 'npx', 'fold', 'formula', 'row', 'lratio']].itertuples(index=False)):
      k = q.fold
      idx = by_formula[q.formula]
      for cmode in ('all', 'enveda'):
          cand = idx[~trained[k, idx]]
          if cmode == 'enveda':
              cand = cand[is_lab[cand]]
          if len(cand) < 2 or q.row not in cand:
              continue
          if len(cand) > a.max_cand:
              others = cand[cand != q.row]
              cand = np.concatenate([[q.row], rng.choice(others, a.max_cand - 1, replace=False)])
          ti = int(np.where(cand == q.row)[0][0])
          n = len(cand)
          rec = dict(ik=q.inchikey14, cmode=cmode, npx=q.npx, fold=k, n=n, rand_rr=float(np.sum(1 / np.arange(1, n + 1)) / n),
                     rand_top1=1 / n, has_ratio=not np.isnan(q.lratio))
          for vn, cols in variants.items():
              ll = np.zeros(n)
              for t in cols:
                  p = np.clip(P[t][k][cand], eps, 1 - eps)
                  y = YV[t][qi]
                  ll += y * np.log(p) + (1 - y) * np.log(1 - p)
              r = mean_rank(ll, ti)
              rec[f'rr_{vn}'] = 1 / r
              rec[f'top1_{vn}'] = float(r == 1)
              if rec['has_ratio']:
                  ll2 = ll - (q.lratio - R[k][cand]) ** 2 / (2 * sigma ** 2)
                  r2 = mean_rank(ll2, ti)
                  rec[f'rr_{vn}+ratio'] = 1 / r2
                  rec[f'top1_{vn}+ratio'] = float(r2 == 1)
          if rec['has_ratio']:
              r3 = mean_rank(-(q.lratio - R[k][cand]) ** 2, ti)
              rec['rr_ratio'] = 1 / r3
              rec['top1_ratio'] = float(r3 == 1)
          recs.append(rec)
    ev = pd.DataFrame(recs)
    ev.to_parquet(f'{a.out}/eval_a.parquet')

    def summ(d: pd.DataFrame) -> dict:
        out = dict(n=len(d), mean_cands=round(float(d.n.mean()), 1), rand_mrr=round(float(d.rand_rr.mean()), 4),
                   rand_top1=round(float(d.rand_top1.mean()), 4))
        for c in [c for c in d.columns if c.startswith('rr_')]:
            dd = d[d[c].notna()]
            diff = dd[c] - dd.rand_rr
            bs = [diff.values[rng.integers(0, len(dd), len(dd))].mean() for _ in range(300)]
            out[c[3:]] = dict(n=len(dd), mrr=round(float(dd[c].mean()), 4), d_mrr=round(float(diff.mean()), 4),
                              se=round(float(np.std(bs)), 4),
                              d_top1=round(float((dd['top1_' + c[3:]] - dd.rand_top1).mean()), 4))
        return out

    res = dict(auc={t: round(float(np.mean(v)), 4) for t, v in auc.items()},
               lratio=dict(rmse=sigma, const=base_sigma),
               **{f'{cm}/{nm}': summ(ev[(ev.cmode == cm) & f(ev)]) for cm in ('all', 'enveda')
                  for nm, f in [('e180', lambda d: ~d.npx), ('npx', lambda d: d.npx),
                                ('e180_le20', lambda d: ~d.npx & (d.n <= 20)),
                                ('npx_le20', lambda d: d.npx & (d.n <= 20))]})
    json.dump(res, open(f'{a.out}/result.json', 'w'), indent=1)
    log(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
