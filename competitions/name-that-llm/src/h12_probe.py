"""H12 probe: does a local Qwen3 likelihood member help the qwen3.8-max label when blended only on rows
ranked by p(qwen3.8-max) (native-family selection, V1 style)? Uses H10 features (no extraction)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, 'src')
from cvlib import LABELS, OUT, bacc, lb_gap_sd, load_train, per_class_recall
from stacklab import load_public, logmix, score
from h10_lik import OD, FN, design, oof_lr

tr = load_train(); y = tr.y.values
pub = load_public(tr); base = logmix(list(pub.values()), [1.0] * len(pub)); b0 = score(tr, base)
rb = per_class_recall(y, base)
print('base', b0, 'qwen rec', rb['qwen3.8-max'], 'kimi', rb['kimi-k3'], flush=True)

def sel_blend(base, member, cls, cover, W, mode):
    z = np.log(base + 1e-9); idx = [LABELS.index(c) for c in cls]
    s = base[:, idx].sum(1)
    if mode == 'close': s = s * (1 - base.max(1))
    k = int(round(cover * len(base))); sel = np.argsort(-s)[:k]
    z2 = z.copy(); z2[sel] += W * np.log(member[sel] + 1e-9)
    e = np.exp(z2 - z2.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

rows = []
feats = {f'q4b_L{L}': np.nan_to_num(np.load(OD / f'feat_q4b_L{L}.npy')) for L in (160, 512)}
feats.update({f'qpair_L{L}': design(np.load(OD / f'feat_q4b_L{L}.npy'), np.load(OD / f'feat_q17_L{L}.npy'), FN) for L in (160, 512)})
feats['q4b_both'] = np.hstack([feats['q4b_L160'], feats['q4b_L512']])
for name, X in feats.items():
    P = oof_lr(tr, X); rm = per_class_recall(y, P)
    print(name, 'member bacc', round(bacc(y, P), 4), 'qwen rec', rm['qwen3.8-max'], flush=True)
    for cls in (['qwen3.8-max'], ['glm-5.3', 'glm-5.3-flash', 'claude-fable-5'], ['kimi-k3']):
        for mode in ('mass', 'close'):
            for cover in (0.10, 0.15, 0.30):
                for W in (0.5, 1.0):
                    p = sel_blend(base, P, cls, cover, W, mode); s = score(tr, p); rc = per_class_recall(y, p)
                    rows.append(dict(feat=name, cls='+'.join(c.split('-')[0][:5] for c in cls), mode=mode, cover=cover, W=W,
                                     d_m2=round(s['m2'] - b0['m2'], 4), d_bacc=round(s['bacc'] - b0['bacc'], 4),
                                     qwen=round(rc['qwen3.8-max'] - rb['qwen3.8-max'], 3), gap_sd=round(lb_gap_sd(base, p, y), 4)))
df = pd.DataFrame(rows); (OUT / 'h12').mkdir(exist_ok=True); df.to_csv(OUT / 'h12' / 'probe.csv', index=False)
print(df.sort_values('d_m2', ascending=False).head(15).to_string())
print(df.groupby(['cls', 'mode']).d_m2.agg(['mean', 'max']).round(4))
