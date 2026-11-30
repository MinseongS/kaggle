"""H5: precision of the public 'external measured library -> rank-1 promotion' overlay on our own timsTOF queries.

Public 0.487 notebooks (alexchilton / guhongbin / ozertuu) promote the structure of the best external reference
spectrum (takumuhata extlib + MassBank harmonized) to rank 1 when cosine >= TAU (0.80) and >= 4 matched peaks,
with precursor window 10 ppm + 0.002 Da and ion mode only (no adduct check, SMILES string identity).

We replay that rule on train queries that look like the hidden test (timsTOF: enveda-np-examples = npx, and a
sample of enveda-180 = e180), with two scenarios:
  present : truth structure may be in the external library (as it is)
  absent  : every reference with the truth inchikey14 removed (test molecule not in the external library)
Per molecule we record the best hit (cos, k, ik14, correct), the best hit of a *different* ik14 (ambiguity margin),
adduct agreement, and the best hit in the absent scenario. Pre-declared rule variants are scored in `summarise`.

Usage: uv run python -m casmi.h5_extlib --n-e180 1500 --out outputs/h5
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TEST_ADDUCTS = ['[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+Cl]-']
ADD_ALIAS = {'[M+HCOO]-': '[M+CH2O2-H]-', '[M+FA-H]-': '[M+CH2O2-H]-'}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def norm_add(a):
    a = str(a)
    return ADD_ALIAS.get(a, a)


def load_refs():
    refs = []  # mode, prec, mz, it, ik14, adduct, src
    m = pd.read_parquet(ROOT / 'data/ext/extlib/ext_meta.parquet')
    mz_all = np.load(ROOT / 'data/ext/extlib/ext_mz.npy', mmap_mode='r')
    in_all = np.load(ROOT / 'data/ext/extlib/ext_in.npy', mmap_mode='r')
    # ext_mass.parquet has no exact_mass column -> the public overlay keeps every extlib row
    for idx in range(len(m)):
        r = m.iloc[idx]
        mz = np.asarray(mz_all[idx], np.float64); it = np.asarray(in_all[idx], np.float64)
        ok = (mz > 0) & (it > 0)
        if ok.sum() < 3:
            continue
        mz, it = mz[ok], it[ok]; o = np.argsort(mz)
        mode = 1 if 'pos' in str(r.ionization_mode).lower() else -1
        refs.append((mode, float(r.precursor_mz), mz[o], it[o], str(r.inchikey14), norm_add(r.adduct), 'extlib'))
    n_a = len(refs)
    mb = pd.read_parquet(ROOT / 'data/ext/mbh/spectra.parquet',
                         columns=['smiles', 'inchikey', 'exact_mass', 'ion_mode', 'adduct', 'mzs', 'intensities',
                                  'is_casmi_subset'])
    mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna()]
    for r in mb.itertuples(index=False):
        mz = np.asarray(r.mzs, np.float64); it = np.asarray(r.intensities, np.float64)
        ok = (mz > 0) & (it > 0)
        if ok.sum() < 3 or not np.isfinite(r.exact_mass):
            continue
        mz, it = mz[ok], it[ok]; o = np.argsort(mz)
        mode = 1 if 'pos' in str(r.ion_mode).lower() else -1
        # public overlay: prec = exact_mass + H for every MassBank row (adduct ignored)
        refs.append((mode, float(r.exact_mass) + 1.007276 * mode, mz[o], it[o], str(r.inchikey)[:14],
                     norm_add(r.adduct), 'mbh'))
    log('refs extlib', n_a, 'mbh', len(refs) - n_a)
    order = np.argsort([r[1] for r in refs], kind='stable')
    refs = [refs[i] for i in order]
    return refs, np.array([r[1] for r in refs])


def cosine(qm, qa, rm, ri, tol=0.015):
    """Public overlay cosine: sqrt intensities, unit norm, greedy one-to-one peak pairing."""
    ra = np.sqrt(ri); ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - tol, 'left'); j1 = np.searchsorted(rm, qm + tol, 'right')
    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); s += p; n += 1
    return float(s), n


def load_queries(n_e180, seed):
    cols = ['ingest_lib', 'inchikey14', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs',
            'ms2_normalized_intensities']
    t = pd.read_parquet(ROOT / 'data/comp/train.parquet', columns=cols,
                        filters=[('ingest_lib', 'in', ['enveda-np-examples', 'enveda-180'])])
    t = t[t.adduct.isin(TEST_ADDUCTS)]
    npx_ik = set(t.loc[t.ingest_lib == 'enveda-np-examples', 'inchikey14'])
    e = t[(t.ingest_lib == 'enveda-180') & ~t.inchikey14.isin(npx_ik)]
    rng = np.random.default_rng(seed)
    e_ik = rng.choice(np.array(sorted(e.inchikey14.unique())), size=min(n_e180, e.inchikey14.nunique()), replace=False)
    q = pd.concat([t[t.ingest_lib == 'enveda-np-examples'].assign(subset='npx'),
                   e[e.inchikey14.isin(set(e_ik))].assign(subset='e180')])
    # at most 6 spectra per molecule (test has ~4.9 per molecule)
    q = q.sample(frac=1.0, random_state=seed)
    q = q[q.groupby('inchikey14').cumcount() < 6]
    log('queries', q.inchikey14.nunique(), 'molecules', len(q), 'spectra', q.subset.value_counts().to_dict())
    return q


def run(args):
    refs, prec = load_refs()
    ref_ik = {r[4] for r in refs}
    q = load_queries(args.n_e180, args.seed)
    rows = []
    t0 = time.time()
    for n_mol, (ik, g) in enumerate(q.groupby('inchikey14', sort=False)):
        best = {}  # ik14 -> (cos, k, adduct_ok)
        for r in g.itertuples(index=False):
            qp = float(r.precursor_mz); mode = 1 if 'pos' in str(r.ionization_mode).lower() else -1
            qm = np.asarray(r.ms2_mzs, np.float64); qi = np.asarray(r.ms2_normalized_intensities, np.float64)
            ok = (qm > 0) & (qi > 0) & (qm <= qp + 0.5)
            qm, qi = qm[ok], qi[ok]; o = np.argsort(qm); qm, qi = qm[o], qi[o]
            if len(qm) == 0:
                continue
            qa = np.sqrt(qi); qa = qa / (np.linalg.norm(qa) + 1e-12)
            tol = qp * 10e-6 + 0.002
            lo, hi = np.searchsorted(prec, qp - tol, 'left'), np.searchsorted(prec, qp + tol, 'right')
            for ri in range(lo, hi):
                ref = refs[ri]
                if ref[0] != mode:
                    continue
                c, k = cosine(qm, qa, ref[2], ref[3])
                if k < 3:
                    continue
                aok = ref[5] == norm_add(r.adduct)
                prev = best.get(ref[4])
                if prev is None or c > prev[0]:
                    best[ref[4]] = (c, k, aok)
        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])
        rec = dict(ik=ik, subset=g.subset.iloc[0], truth_in_ext=ik in ref_ik, n_cand_ik=len(ranked))
        # top hits with k>=4 (public K_PEAKS) — present scenario
        k4 = [(i, v) for i, v in ranked if v[1] >= 4]
        for tag, lst in [('p', k4), ('a', [(i, v) for i, v in k4 if i != ik])]:
            if lst:
                (i1, v1) = lst[0]
                rec[f'{tag}_cos1'] = v1[0]; rec[f'{tag}_k1'] = v1[1]; rec[f'{tag}_add1'] = v1[2]
                rec[f'{tag}_ok1'] = i1 == ik
                rec[f'{tag}_cos2'] = lst[1][1][0] if len(lst) > 1 else 0.0
            else:
                rec[f'{tag}_cos1'] = 0.0; rec[f'{tag}_ok1'] = False; rec[f'{tag}_cos2'] = 0.0
                rec[f'{tag}_k1'] = 0; rec[f'{tag}_add1'] = False
        tv = best.get(ik)
        rec['truth_cos'] = tv[0] if tv else np.nan
        rows.append(rec)
        if n_mol % 200 == 0:
            log(f'{n_mol} molecules, {time.time() - t0:.0f}s')
    df = pd.DataFrame(rows)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / 'h5_extlib_mol.parquet')
    summ = summarise(df)
    (out / 'h5_extlib.json').write_text(json.dumps(summ, indent=1, default=float))
    log(json.dumps(summ, indent=1, default=float))


RULES = {  # pre-declared (HYPOTHESES H5)
    'pub_tau80': dict(tau=0.80, margin=0.0, adduct=False),
    'pub_tau85': dict(tau=0.85, margin=0.0, adduct=False),
    'tau80_adduct': dict(tau=0.80, margin=0.0, adduct=True),
    'tau80_margin05': dict(tau=0.80, margin=0.05, adduct=False),
}


def summarise(df):
    res = {}
    for sub in ['npx', 'e180']:
        d = df[df.subset == sub]
        r = dict(n=len(d), truth_in_ext=float(d.truth_in_ext.mean()),
                 truth_cos_ge80_given_in=float((d.truth_cos >= 0.8)[d.truth_in_ext].mean()) if d.truth_in_ext.any() else None)
        for name, ru in RULES.items():
            for tag, lab in [('p', 'present'), ('a', 'absent')]:
                fire = (d[f'{tag}_cos1'] >= ru['tau']) & ((d[f'{tag}_cos1'] - d[f'{tag}_cos2']) >= ru['margin'])
                if ru['adduct']:
                    fire &= d[f'{tag}_add1'].astype(bool)
                nf = int(fire.sum())
                r[f'{name}/{lab}'] = dict(fire_rate=float(fire.mean()), n_fire=nf,
                                          precision=float(d.loc[fire, f'{tag}_ok1'].mean()) if nf else None)
        res[sub] = r
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-e180', type=int, default=1500)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='outputs/h5')
    run(ap.parse_args())
