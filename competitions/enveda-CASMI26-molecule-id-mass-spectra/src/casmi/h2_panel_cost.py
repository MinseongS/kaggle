"""H1 1b (a)(b)(c) on the NP panel: end-to-end merge replay of H2 gate candidates and 'aggressive' variants.

Uses the cached public panel replay (data/ext/panel): main lists per scenario (main_candidates.parquet, public ranker,
lib_max) and the full 10 ppm PubChem window with the PUBLIC fingerprint model score (pubchem_candidates.fpnet_score).
So unlike sim2v2 the z here is the public-model z (answers (c) partially: S scale of public z vs fold-safe z).

Scenarios (as in panel merge_eval.py):
  lib    = reference_in_other_libraries   (truth in pool, library hit usually high -> mostly untouched)
  nospec = structure_in_pool_no_reference (truth in pool, no reference -> channel excludes truth: scenario A cost)
  dbdrop = structure_removed_from_pool    (truth only in PubChem: scenario B gain)
Channel (V17 as in sim2v2): pass1 top 5000 by partial score U top 200 by pop, zf over that set, S = zf + 0.15*pop,
walk S order, scorer_key dedupe, exclude pool keys (A: all pool incl. truth, B: pool except truth).

Variants: G0 public gate, G1 S>5.5&pop>=5, G2 S>5.0&pop>=5, 'promote always' (gate lifted),
'AGG slots always' (aggressive insertion for every routed molecule), 'AGG + no LIB_TAU' (also insert into lib>=0.9).

usage: uv run python -m casmi.h2_panel_cost [--out outputs/h1/h2_panel_cost.json]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

P = 'data/ext/panel'
LIB_TAU, REL_TH = 0.9, 600.0
AGG, GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]
SCEN = {'lib': 'reference_in_other_libraries', 'nospec': 'structure_in_pool_no_reference',
        'dbdrop': 'structure_removed_from_pool'}


def channel(g: pd.DataFrame, tag: str):
    ok = np.isfinite(g.fpnet_score.values) & np.isfinite(g.partial_score.values)
    g = g[ok]
    if len(g) == 0:
        return None
    sc1 = g.partial_score.values
    pop = g.popf.values
    n1 = min(5000, len(g))
    a = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < len(g) else np.arange(len(g))
    ku = min(200, len(g))
    b = np.argpartition(-pop, ku - 1)[:ku]
    idx = np.union1d(a, b)
    fz = g.fpnet_score.values[idx].astype(np.float64)
    zf = (fz - fz.mean()) / (fz.std() + 1e-9)
    S = zf + 0.15 * pop[idx]
    inpool = g.in_pool.values[idx]
    truth = g.is_truth.values[idx]
    excl = inpool if tag == 'A' else (inpool & ~truth)
    keys = g.scorer_key.values[idx]
    m = ~excl
    fz_top = float(fz[m].max()) if m.any() else np.nan
    lst, seen, top = [], set(), None
    for j in np.argsort(-S, kind='stable'):
        k = keys[j]
        if k in seen:
            continue
        seen.add(k)
        if excl[j]:
            continue
        if top is None:
            top = (float(S[j]), float(pop[idx][j]), float(fz[j]), float(zf[j]))
        lst.append(k)
        if len(lst) >= 25:
            break
    truth_fz = float(g.fpnet_score.values[g.is_truth.values].max()) if g.is_truth.values.any() else np.nan
    return dict(lst=lst, top=top, fz_top=fz_top, truth_fz=truth_fz)


def main_list(g: pd.DataFrame, mu=0.15, topn=60):
    """merge_eval.main_list: first 60 unique keys, z(ranker score) + 0.15*pop re-sort of pool rows, generated rows keep slots."""
    ks, sc, pid, pop = g.candidate_key.values, g.ranker_score.values, g.pool_row.values, g.popularity.values
    seen, idx = set(), []
    for i, k in enumerate(ks):
        if k not in seen:
            seen.add(k); idx.append(i)
        if len(idx) >= topn:
            break
    idx = np.array(idx)
    s = sc[idx].astype(np.float64); z = (s - s.mean()) / (s.std() + 1e-9); isg = pid[idx] < 0
    f = z + mu * np.where(isg, 0.0, pop[idx]); o = np.empty(len(idx), np.int64); pi = np.where(~isg)[0]
    o[isg] = np.where(isg)[0]; o[~isg] = pi[np.argsort(-f[pi], kind='stable')]
    return [ks[i] for i in idx[o]][:25]


def merge(base, pc, slots, n=25):
    bk = set(base)
    pcs = [x for x in pc if x not in bk]
    out, bi, pj = [], 0, 0
    for pos in range(1, n + 1):
        if pos in slots and pj < len(pcs):
            out.append(pcs[pj]); pj += 1
        elif bi < len(base):
            out.append(base[bi]); bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj]); pj += 1
    return out


def rr(lst, key):
    return next((1.0 / (j + 1) for j, x in enumerate(lst[:25]) if x == key), 0.0)


GATES = {
    'G0 public': lambda S, p, crel: (S > 6.0 and p >= 5) or crel > 150,
    'G1 S>5.5&pop>=5': lambda S, p, crel: (S > 5.5 and p >= 5) or crel > 150,
    'G2 S>5.0&pop>=5': lambda S, p, crel: (S > 5.0 and p >= 5) or crel > 150,
    'promote always': lambda S, p, crel: True,
    'G0 w/o crel (merge_eval)': lambda S, p, crel: S > 6.0 and p >= 5,
    'no promotion': lambda S, p, crel: False,
}
VARIANTS = [(g, 'v19', True) for g in GATES] + [('G0 public', 'agg', True), ('G0 public', 'agg', False)]


def final(base, lib_max, ch, best_excl, key_truth, gate, slots_mode, use_libtau, tag):
    if ch is None or not ch['lst']:
        return base, False
    if use_libtau and lib_max >= LIB_TAU:
        return base, False
    bp = best_excl if tag == 'B' else np.nanmax([best_excl, ch['truth_fz']])
    rel = (ch['fz_top'] - bp) if np.isfinite(bp) and np.isfinite(ch['fz_top']) else 1e9
    S, pop, raw, _ = ch['top']
    crel = (raw - bp) if np.isfinite(bp) else 1e9
    slots = AGG if (slots_mode == 'agg' or rel > REL_TH) else GENTLE
    usual = merge(base, ch['lst'], slots)
    if GATES[gate](S, pop, crel):
        top = ch['lst'][0]
        return ([top] + [x for x in usual if x != top])[:25], True
    return usual, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='outputs/h1/h2_panel_cost.json')
    a = ap.parse_args()
    c = pd.read_parquet(f'{P}/pubchem_candidates.parquet',
                        columns=['molecule', 'tier_row', 'partial_score', 'fpnet_score', 'scorer_key', 'is_truth', 'in_pool'])
    s = pd.read_parquet(f'{P}/pubchem_signals.parquet', columns=['tier_row', 'lsid', 'lpmid', 'src_mask', 'np', 'lotus_refs'])
    assert (c.tier_row.values == s.tier_row.values).all(), 'row order mismatch'
    popf = (s.lsid.astype(np.float32) + s.lpmid.astype(np.float32) + 0.5 * ((s.src_mask.values.astype(np.int64) & 1) != 0)
            + 1.0 * (s.np.values != 0) + 0.5 * np.log1p(s.lotus_refs.values.astype(np.float64)))
    c['popf'] = np.nan_to_num(np.asarray(popf, np.float64), nan=0.0)
    c['partial_score'] = c.partial_score.astype(np.float64)
    c['fpnet_score'] = c.fpnet_score.astype(np.float64)
    gd = pd.read_csv(f'{P}/gate_diagnostics.csv')
    best_excl = gd[(gd.weight == 0) & (gd['mode'] == 'fp_only')].set_index('molecule').best_pool_fz
    mc = pd.read_parquet(f'{P}/main_candidates.parquet',
                         columns=['scenario', 'molecule', 'rank', 'candidate_key', 'ranker_score', 'pool_row', 'popularity', 'lib_max'])
    mains = {}
    for (sc, mol), g in mc.sort_values('rank').groupby(['scenario', 'molecule'], sort=False):
        mains[(sc, mol)] = (main_list(g), float(g.lib_max.values[0]))
    CH = {}
    for mol, g in c.groupby('molecule', sort=False):
        CH[mol] = {'A': channel(g, 'A'), 'B': channel(g, 'B')}
    mols = sorted(set(CH) & set(m for _, m in mains))
    print('molecules', len(mols))
    rng = np.random.default_rng(0)
    res, ref, fired, s1 = {}, None, {}, {'A': [], 'B': []}
    for mol in mols:
        for t in 'AB':
            if CH[mol][t] is not None and CH[mol][t]['top'] is not None:
                s1[t].append(CH[mol][t]['top'])
    for gate, sm, lt in VARIANTS:
        name = f'{gate} | slots {sm}' + ('' if lt else ' | no LIB_TAU')
        row, fr = {}, {}
        for sk, sc in SCEN.items():
            tag = 'B' if sk == 'dbdrop' else 'A'
            v, f = [], []
            for mol in mols:
                if (sc, mol) not in mains:
                    continue
                base, lib_max = mains[(sc, mol)]
                lst, pr = final(base, lib_max, CH[mol][tag], best_excl.get(mol, np.nan), mol, gate, sm, lt, tag)
                v.append(rr(lst, mol)); f.append(pr)
            row[sk] = np.array(v); fr[sk] = float(np.mean(f))
        res[name] = row; fired[name] = fr
        if ref is None:
            ref = row
    out = {'n': len(mols), 'rules': {}}
    print(f"{'variant':44s} " + ' | '.join(f'{k:>30s}' for k in SCEN))
    for name, row in res.items():
        o = {}
        for sk in SCEN:
            d = row[sk] - ref[sk]
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            o[sk] = dict(mrr=float(row[sk].mean()), top1=float((row[sk] == 1).mean()), delta=float(d.mean()),
                         ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], promoted=fired[name][sk])
        out['rules'][name] = o
        print(f'{name:44s} ' + ' | '.join(f"{o[k]['mrr']:.4f} {o[k]['delta']:+.4f} pr{o[k]['promoted']:.2f}" for k in SCEN))
    for t in 'AB':
        arr = np.array(s1[t])
        q = np.quantile(arr, [.1, .25, .5, .75, .9], axis=0)
        out[f'top_stats_{t}'] = {'cols': ['S', 'pop', 'raw_fz', 'zf'], 'q10_25_50_75_90': q.tolist()}
        print(f'channel top ({t}) S/pop/zf quantiles 10/50/90:', np.round(q[[0, 2, 4]][:, [0, 1, 3]], 2).tolist())
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
