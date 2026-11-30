"""H1 FL-replay, scenario (B) part: final-list rank of a PubChem-only answer under the public 0.480 merge rules.

Input: data/ext/sim2v2/sim2v2_mols.parquet (+ rows) from kernel mins00/casmi26-sim2v2 (public V17 channel replay).
For a molecule whose answer is NOT in the pool and whose library match is weak (lib_max < LIB_TAU):
  slots = SLOTS_AGG if rel > REL_TH else SLOTS_GENTLE, rel = SCALE*(fz_top - best_pool_fz)       (inner43 merge)
  promote = (S1 > S_TAU and pop1 >= POP_TAU) or SCALE*(raw1 - best_pool_fz) > 150                (inner43 promote)
  base list holds no answer (scenario B) -> answer at channel rank r lands at slots[r-1] (r <= 5) or after the
  base list (r > 5: base fills the rest, so the answer is out of the top 25 unless the base list is short);
  promoted: channel rank 1 -> final rank 1, other channel ranks keep their slot (entries after slots[0] unchanged).
Bracket for the 2..25 re-ranking of the final layer (pxm_merge, cannot be replayed honestly):
  'slot'  = no re-ranking (rank as placed),  'base_only' = answer keeps only its channel-rank term (upper bound
  modelled as rank unchanged if it was 1, else min(slot, 2 + channel rank)).
A variant is a function (mols, rows) -> new (S1, pop1, raw1, truth_list_rank, ...) table; 'public' replays as is.

usage: uv run python -m casmi.fl_replay [--dir data/ext/sim2v2] [--scale 1.5]
UNTESTED until the sim2v2 output arrives (written 2026-11-08 11:55).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

LIB_TAU, REL_TH = 0.9, 600.0
SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]
S_TAU, POP_TAU = 6.0, 5.0


def final_rank_b(m: pd.DataFrame, scale: float, s_tau=S_TAU, pop_tau=POP_TAU, rel_promote=150.0) -> pd.DataFrame:
    """Per molecule final rank of the answer in scenario B (answer outside pool, lib_max < LIB_TAU)."""
    rel = scale * (m.fz_top - m.best_pool_fz)
    rel = rel.where(m.best_pool_fz.notna(), 1e9)
    cand_rel = scale * (m.raw1 - m.best_pool_fz)
    cand_rel = cand_rel.where(m.best_pool_fz.notna(), 1e9)
    promote = ((m.S1 > s_tau) & (m.pop1 >= pop_tau)) | (cand_rel > rel_promote)
    aggressive = rel > REL_TH
    r = m.truth_list_rank.fillna(-1).astype(int).values
    out = np.zeros(len(m), int)
    for i, (rk, pr, ag) in enumerate(zip(r, promote.values, aggressive.values)):
        slots = SLOTS_AGG if ag else SLOTS_GENTLE
        if rk < 1:
            out[i] = 0
        elif pr:
            # pc[0] moves from slots[0] to the front; entries after slots[0] keep their position
            out[i] = 1 if rk == 1 else (slots[rk - 1] if rk <= len(slots) else 0)
        else:
            out[i] = slots[rk - 1] if rk <= len(slots) else 0
    return pd.DataFrame({'ik14': m.ik14.values, 'final_rank': out, 'promote': promote.values, 'aggressive': aggressive.values,
                         'channel_rank': r})


def mrr(fr: np.ndarray) -> float:
    return float(np.where(fr > 0, 1.0 / np.maximum(fr, 1), 0.0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='data/ext/sim2v2')
    ap.add_argument('--scale', type=float, default=1.5)
    a = ap.parse_args()
    m = pd.read_parquet(f'{a.dir}/sim2v2_mols.parquet')
    m = m[m.n_window.notna() & m.get('error', pd.Series(index=m.index, dtype=object)).isna()]
    print('molecules', len(m), 'src', m.src.value_counts().to_dict())
    print('truth in window', m.truth_in_window.mean().round(3), 'in pass2', m.truth_in_pass2.mean().round(3),
          'listed<=25', (m.truth_list_rank > 0).mean().round(3), 'channel top1', (m.truth_list_rank == 1).mean().round(3))
    for scale in (1.0, a.scale):
        fr = final_rank_b(m, scale)
        for sub in ('lib', 'npx'):
            s = fr[m.src.values == sub]
            print(f'scale {scale} {sub}: n {len(s)} promote {s.promote.mean():.3f} aggressive {s.aggressive.mean():.3f} '
                  f'final MRR(B) {mrr(s.final_rank.values):.4f} top1 {(s.final_rank == 1).mean():.3f} '
                  f'channel MRR {mrr(s.channel_rank.values):.4f}')


if __name__ == '__main__':
    main()
