"""H5 step 2: final top-25 list delta of the public external-library overlay on top of the G2 final list (NP panel).

Base = h2_panel_cost end-to-end replay with gate 'G2 S>5.0&pop>=5' (public z, public main list) per panel scenario
(lib / nospec / dbdrop). Overlay hits come from casmi.h5_extlib per molecule (joined by ik14 = panel molecule):
  present : truth may be in the external library (as is)   -> p_cos1, p_k1, p_ok1
  absent  : truth ik14 removed from the external library   -> a_cos1, a_k1 (always wrong if it fires)
Overlay fires when cos >= TAU, peaks >= 4 and pipeline lib_max < 0.90 (public cell 24). It runs after the PubChem
promotion (external match wins the rank-1 conflict). Correct fire -> truth to rank 1; wrong fire -> an unseen
structure at rank 1, everything shifts down by one (truth may fall off at 25).

f_in mixture: delta(f) = f * mean(present delta | truth_in_ext) + (1-f) * mean(absent delta).
Paired bootstrap over molecules for the CI. Pre-declared TAU: 0.80 (public 0.487), 0.85.

usage: uv run python -m casmi.h5_panel_final [--out outputs/h5/h5_panel_final.json]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from casmi import h2_panel_cost as H

GATE = 'G2 S>5.0&pop>=5'
TAUS = [0.80, 0.85]
K_PEAKS = 4
FS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.87]


def overlay(lst, lib_max, cos, k, ok, truth, tau):
    if not (np.isfinite(cos) and cos >= tau and k >= K_PEAKS and lib_max < H.LIB_TAU):
        return lst, False
    top = truth if ok else '__EXT_WRONG__'
    return ([top] + [x for x in lst if x != top])[:25], True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='outputs/h5/h5_panel_final.json')
    a = ap.parse_args()
    c = pd.read_parquet(f'{H.P}/pubchem_candidates.parquet',
                        columns=['molecule', 'tier_row', 'partial_score', 'fpnet_score', 'scorer_key', 'is_truth', 'in_pool'])
    s = pd.read_parquet(f'{H.P}/pubchem_signals.parquet', columns=['tier_row', 'lsid', 'lpmid', 'src_mask', 'np', 'lotus_refs'])
    assert (c.tier_row.values == s.tier_row.values).all()
    popf = (s.lsid.astype(np.float32) + s.lpmid.astype(np.float32) + 0.5 * ((s.src_mask.values.astype(np.int64) & 1) != 0)
            + 1.0 * (s.np.values != 0) + 0.5 * np.log1p(s.lotus_refs.values.astype(np.float64)))
    c['popf'] = np.nan_to_num(np.asarray(popf, np.float64), nan=0.0)
    c['partial_score'] = c.partial_score.astype(np.float64)
    c['fpnet_score'] = c.fpnet_score.astype(np.float64)
    gd = pd.read_csv(f'{H.P}/gate_diagnostics.csv')
    best_excl = gd[(gd.weight == 0) & (gd['mode'] == 'fp_only')].set_index('molecule').best_pool_fz
    mc = pd.read_parquet(f'{H.P}/main_candidates.parquet',
                         columns=['scenario', 'molecule', 'rank', 'candidate_key', 'ranker_score', 'pool_row', 'popularity', 'lib_max'])
    mains = {}
    for (sc, mol), g in mc.sort_values('rank').groupby(['scenario', 'molecule'], sort=False):
        mains[(sc, mol)] = (H.main_list(g), float(g.lib_max.values[0]))
    CH = {mol: {'A': H.channel(g, 'A'), 'B': H.channel(g, 'B')} for mol, g in c.groupby('molecule', sort=False)}
    hx = pd.read_parquet('outputs/h5/h5_extlib_mol.parquet')
    hx = hx[hx.subset == 'npx'].drop_duplicates('ik').set_index('ik')
    mols = sorted(set(CH) & set(m for _, m in mains) & set(hx.index))
    print('molecules (panel ∩ h5 npx)', len(mols), 'truth_in_ext', float(hx.loc[mols].truth_in_ext.mean()))
    rng = np.random.default_rng(0)
    out = {'n': len(mols), 'truth_in_ext': float(hx.loc[mols].truth_in_ext.mean()), 'gate': GATE, 'res': {}}
    for sk, sc in H.SCEN.items():
        tag = 'B' if sk == 'dbdrop' else 'A'
        base = {}
        for mol in mols:
            b, lib_max = mains[(sc, mol)]
            lst, _ = H.final(b, lib_max, CH[mol][tag], best_excl.get(mol, np.nan), mol, GATE, 'v19', True, tag)
            base[mol] = (lst, lib_max)
        r0 = np.array([H.rr(base[m][0], m) for m in mols])
        inext = hx.loc[mols].truth_in_ext.values.astype(bool)
        for tau in TAUS:
            dp, da, fp, fa = [], [], [], []
            for mol in mols:
                lst, lib_max = base[mol]; h = hx.loc[mol]
                lp, f1 = overlay(lst, lib_max, h.p_cos1, h.p_k1, bool(h.p_ok1), mol, tau)
                la, f2 = overlay(lst, lib_max, h.a_cos1, h.a_k1, bool(h.a_ok1), mol, tau)
                dp.append(H.rr(lp, mol)); da.append(H.rr(la, mol)); fp.append(f1); fa.append(f2)
            dp = np.array(dp) - r0; da = np.array(da) - r0
            mix, n = {}, len(mols)
            for f in FS:
                pt = f * dp[inext].mean() + (1 - f) * da.mean()
                bs = []
                for _ in range(2000):
                    i = rng.integers(0, n, n); ii = i[inext[i]]
                    bs.append(f * (dp[ii].mean() if len(ii) else 0) + (1 - f) * da[i].mean())
                mix[str(f)] = dict(delta=float(pt), ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))])
            o = dict(base_mrr=float(r0.mean()), base_top1_inext=float((r0[inext] == 1).mean()),
                     present_delta_inext=float(dp[inext].mean()), present_fire_inext=float(np.mean(np.array(fp)[inext])),
                     absent_delta=float(da.mean()), absent_fire=float(np.mean(fa)),
                     absent_loss_when_fire=float(da[np.array(fa)].mean()) if any(fa) else None, mix=mix)
            out['res'][f'{sk}|tau{tau:.2f}'] = o
            print(f"{sk:7s} tau{tau:.2f} base {o['base_mrr']:.4f} | present(in_ext) Δ {o['present_delta_inext']:+.4f} "
                  f"fire {o['present_fire_inext']:.2f} | absent Δ {o['absent_delta']:+.4f} fire {o['absent_fire']:.2f} | "
                  + ' '.join(f"f{f}:{mix[str(f)]['delta']:+.4f}[{mix[str(f)]['ci'][0]:+.4f},{mix[str(f)]['ci'][1]:+.4f}]" for f in FS))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
