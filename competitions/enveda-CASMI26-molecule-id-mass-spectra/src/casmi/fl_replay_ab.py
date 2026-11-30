"""H1 FL-replay, scenarios A+B+C mixed: predicted public final-list MRR delta of PubChem-channel variants.

Data: data/ext/sim2v2 (kernel mins00/casmi26-sim2v2 v1, exact public V17 channel replay, top-100 rows per molecule).
Scenario B (answer only in PubChem): channel = rows as is; final rank via casmi.fl_replay.final_rank_b rules
  (slots / promotion gate of inner43). Bracket for the 2..25 re-ranking: 'slot' (as placed) and 'base_only'
  (answer at min(slot, 1 + channel rank), i.e. re-ranking can only lift it toward its channel rank).
Scenario A (answer in pool, main list rank-1 correct with prob p_main): the PubChem channel excludes pool keys,
  so the A-channel = the same rows WITHOUT the truth row. A promotion there is a false promotion: the main
  rank-1 answer drops to rank 2 (cost p_main * 0.5 per promoted molecule). Slot inserts at >=2 are ignored.
  Only molecules routed to the channel (lib_max < 0.9) count; the routed fraction is folded into fA.
Scenario C (no answer anywhere): 0 regardless.
Public delta = fB * dMRR_B + fA * (-0.5 * p_main * d(false promote rate)), swept over fB, fA, p_main, bracket.

Variants re-sort the channel rows by an order score; the promotion gate always uses the public S (z+0.15 pop),
pop and raw_fz of the NEW channel rank-1 (as in exp015/016 kernels: gate S and fz_top unchanged).

usage: uv run python -m casmi.fl_replay_ab [--dir data/ext/sim2v2] [--scale 1.5]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from casmi.fl_replay import REL_TH, SLOTS_AGG, SLOTS_GENTLE, mrr

S_TAU, POP_TAU, REL_PROMOTE = 6.0, 5.0, 150.0


def variants(r: pd.DataFrame) -> dict[str, np.ndarray | None]:
    pop = r['pop'].values.astype(np.float64)
    z = r.zf.values.astype(np.float64)
    return {
        'public': None,  # keep channel order
        'exp015 (order lam0.20)': z + 0.20 * pop,
        'exp016 (lam0.20 syn1 np1.5)': z + 0.20 * (pop + 0.5 * r.syn.values + 0.5 * r.np_flag.values),
        'order lam0.10': z + 0.10 * pop,
        'order z only': z,
    }


def channel_tables(m: pd.DataFrame, r: pd.DataFrame, order: np.ndarray | None, drop_truth: bool) -> pd.DataFrame:
    rr = r.copy()
    rr['o'] = -rr['rank'].values if order is None else order
    if drop_truth:
        rr = rr[~rr.is_truth.values]
    rr = rr.sort_values(['ik14', 'o'], ascending=[True, False])
    rr['nr'] = rr.groupby('ik14').cumcount() + 1
    top = rr[rr.nr == 1].set_index('ik14')[['S', 'pop', 'raw_fz']]
    tr = rr[rr.is_truth.values & (rr.nr <= 25)].groupby('ik14').nr.min()
    t = m.set_index('ik14')[['src', 'fz_top', 'best_pool_fz']].join(top).join(tr.rename('truth_rank'))
    if drop_truth:
        # Scenario A (truth in the pool): the public best_pool_fz includes the truth's own f.z and fz_top (best non-pool
        # structure) excludes it. sim2v2 stored the B convention (own key excluded from pool / allowed in fz_top). Fix 2026-11-09.
        truth_raw = r[r.is_truth.values].groupby('ik14').raw_fz.max()
        other_raw = r[~r.is_truth.values].groupby('ik14').raw_fz.max()
        tr_raw = truth_raw.reindex(t.index)
        t['best_pool_fz'] = np.fmax(t.best_pool_fz.values, tr_raw.values)
        was_truth = (t.fz_top - tr_raw).abs() < 1e-6
        t['fz_top'] = t.fz_top.where(~was_truth, other_raw.reindex(t.index))
    t['truth_rank'] = t.truth_rank.fillna(0).astype(int)
    return t


def place(t: pd.DataFrame, scale: float, bracket: str, gate=None) -> pd.DataFrame:
    rel = (scale * (t.fz_top - t.best_pool_fz)).where(t.best_pool_fz.notna(), 1e9)
    crel = (scale * (t.raw_fz - t.best_pool_fz)).where(t.best_pool_fz.notna(), 1e9)
    if gate is None:
        promote = ((t.S > S_TAU) & (t['pop'] >= POP_TAU)) | (crel > REL_PROMOTE)
    else:
        promote = gate(t, crel)
    promote = promote.fillna(False).values
    agg = (rel > REL_TH).values
    out = np.zeros(len(t), int)
    for i, (rk, pr, ag) in enumerate(zip(t.truth_rank.values, promote, agg)):
        slots = SLOTS_AGG if ag else SLOTS_GENTLE
        if rk < 1:
            continue
        if pr and rk == 1:
            out[i] = 1
            continue
        s = slots[rk - 1] if rk <= len(slots) else 0
        if bracket == 'base_only' and rk > 1:
            s = min(s, 1 + rk) if s else (1 + rk if rk <= 24 else 0)
        out[i] = s
    return pd.DataFrame({'final': out, 'promote': promote}, index=t.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='data/ext/sim2v2')
    ap.add_argument('--scale', type=float, default=1.5)
    ap.add_argument('--out', default='outputs/h1/fl_replay_ab.json')
    ap.add_argument('--rel', choices=['const', 'sigma'], default='const',
                    help="const: raw*scale (old). sigma: per-molecule raw -> public units via shortlist std "
                         "(public sigma from the panel replay, outputs/h1/panel_sigma.csv median; 2026-11-09)")
    ap.add_argument('--gates', choices=['basic', 'h2'], default='basic')
    a = ap.parse_args()
    m = pd.read_parquet(f'{a.dir}/sim2v2_mols.parquet')
    r = pd.read_parquet(f'{a.dir}/sim2v2_rows.parquet')
    m = m[(m.n_window > 0) & m.ik14.isin(r.ik14.unique())].drop_duplicates('ik14')
    scale = a.scale
    if a.rel == 'sigma':
        sig_pub = float(pd.read_csv('outputs/h1/panel_sigma.csv', index_col=0).iloc[:, 0].median())
        sig = m.set_index('ik14').fz_sd
        scale = (sig_pub / sig)
        scale.index.name = 'ik14'
        scale = scale.fillna(float(scale.median()))
        print(f'rel mode sigma: public sigma {sig_pub:.1f}, per-molecule scale median {scale.median():.1f}')
    gates = {
        'gate public': None,
        'gate none (no promotion)': lambda t, c: pd.Series(False, index=t.index),
    }
    if a.gates == 'h2':
        gates.update({
            'G1 S>5.5&pop>=5': lambda t, c: ((t.S > 5.5) & (t['pop'] >= POP_TAU)) | (c > REL_PROMOTE),
            'G2 S>5.0&pop>=5': lambda t, c: ((t.S > 5.0) & (t['pop'] >= POP_TAU)) | (c > REL_PROMOTE),
            'G0 without crel branch': lambda t, c: (t.S > S_TAU) & (t['pop'] >= POP_TAU),
            'G2 without crel branch': lambda t, c: (t.S > 5.0) & (t['pop'] >= POP_TAU),
        })
    res = {}
    base = {}
    for vname, order in variants(r).items():
        for gname, gate in gates.items():
            if gname != 'gate public' and vname != 'public':
                continue
            name = vname if gname == 'gate public' else gname
            tb = channel_tables(m, r, order, drop_truth=False)
            ta = channel_tables(m, r, order, drop_truth=True)
            row = {}
            for br in ('slot', 'base_only'):
                pb = place(tb, scale, br, gate)
                pa = place(ta, scale, br, gate)
                for sub in ('all', 'npx', 'lib'):
                    sel = np.ones(len(tb), bool) if sub == 'all' else (tb.src.values == sub)
                    row[f'{br}/{sub}/mrrB'] = mrr(pb.final.values[sel])
                    row[f'{br}/{sub}/falsepromA'] = float(pa.promote.values[sel].mean())
                    row[f'{br}/{sub}/promB'] = float(pb.promote.values[sel].mean())
            res[name] = row
            if name == 'public':
                base = row
    # mixture sweep
    print(f"{'variant':32s} {'sub':4s} {'br':9s} {'MRR_B':>7s} {'dMRR_B':>7s} {'fpA':>6s} {'dfpA':>7s}  public d (min..max over fB 5-15%, fA 30-40%, p_main .5-.9)")
    summary = {}
    for name, row in res.items():
        for sub in ('npx', 'all'):
            ds = []
            for br in ('slot', 'base_only'):
                dB = row[f'{br}/{sub}/mrrB'] - base[f'{br}/{sub}/mrrB']
                dA = row[f'{br}/{sub}/falsepromA'] - base[f'{br}/{sub}/falsepromA']
                d = [fB * dB - fA * 0.5 * pm * dA for fB in (0.05, 0.10, 0.15) for fA in (0.30, 0.40) for pm in (0.5, 0.7, 0.9)]
                ds += d
                print(f"{name:32s} {sub:4s} {br:9s} {row[f'{br}/{sub}/mrrB']:7.4f} {dB:+7.4f} {row[f'{br}/{sub}/falsepromA']:6.3f} {dA:+7.4f}  {min(d):+.4f}..{max(d):+.4f}")
            summary[f'{name}|{sub}'] = {'d_min': min(ds), 'd_max': max(ds), 'd_mid': float(np.median(ds))}
    import os
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({'rows': res, 'summary': summary}, open(a.out, 'w'), indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
