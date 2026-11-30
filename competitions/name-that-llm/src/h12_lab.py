"""H12: real GLM-5.3 / Flash likelihood (pub694 V1 features, computed on all train rows by the Kaggle kernel
mins00/ntl-glmlik-train) -> 18-class LR OOF (prompt GroupKFold, V1 design: 24+24 stats + 6 flash-glm53 diffs,
StandardScaler, C 0.05) -> lab base6 selective blend.

Questions: (1) member strength with REAL source-model features (vs proxies H2/H10: bacc 0.14-0.18)
(2) gain vs cover (0.15 ... 1.0): is V1 runtime-bound (would more cover help?) (3) selection by GLM mass vs
close-call (glm+flash+fable mass x (1 - top p)) (4) W.
usage: uv run python src/h12_lab.py --feat outputs/glmlik/glmlik
"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import log_softmax
sys.path.insert(0, 'src')
from cvlib import LABELS, OUT, bacc, lb_gap_sd, load_train, per_class_recall
from stacklab import load_public, logmix, score
from h10_lik import oof_lr, pair_acc

MODEL = json.loads((OUT / 'pubcheck' / 'll_model.json').read_text())


def entropy(z):
    return float(-(np.exp(z) * z).sum(1).mean())


def match_temperature(z, h_ref):
    lo, hi = 1e-3, 1e3
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if entropy(log_softmax(z * mid, 1)) > h_ref:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def load_feats(root, tr):
    blocks = {}
    for tag in ('flash', 'glm53'):
        fs = [pd.read_csv(f, dtype={'id': str}) for f in sorted(glob.glob(f'{root}/p*/{tag}_features.csv'))]
        blocks[tag] = pd.concat(fs).set_index('id').add_prefix(f'{tag}:')
    F = pd.concat(blocks.values(), axis=1, join='inner')
    for c in MODEL['diff_features']:
        F[f'd:{c}'] = F[f'flash:{c}'] - F[f'glm53:{c}']
    F = F[MODEL['features']]
    keep = tr.id.astype(str).isin(F.index).values
    return F, keep


def blend(base, member, cover, W, mode, tm):
    z = np.log(base + 1e-9)
    cls = ['glm-5.3', 'glm-5.3-flash'] + (['claude-fable-5'] if mode == 'close' else [])
    s = base[:, [LABELS.index(c) for c in cls]].sum(1)
    if mode == 'close':
        s = s * (1 - base.max(1))
    k = int(round(cover * len(base)))
    sel = np.argsort(-s, kind='stable')[:k]
    w = W / tm if tm else W
    z2 = z.copy()
    z2[sel] += w * np.log(member[sel] + 1e-9)
    e = np.exp(z2 - z2.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', default=str(OUT / 'glmlik' / 'glmlik'))
    a = ap.parse_args()
    tr0 = load_train()
    F, keep = load_feats(a.feat, tr0)
    print('feature rows', len(F), 'train rows covered', int(keep.sum()), '/', len(tr0), flush=True)
    pub0 = load_public(tr0)
    tr = tr0[keep].reset_index(drop=True)
    pub = {k: v[keep] for k, v in pub0.items()}
    base = logmix(list(pub.values()), [1.0] * len(pub))
    y = tr.y.values
    X = F.loc[tr.id.astype(str)].to_numpy(np.float64)
    assert np.isfinite(X).all()
    b0 = score(tr, base)
    tm = match_temperature(np.log(base + 1e-9), MODEL['entropy_ref'])
    print('base6', b0, 'pair', round(pair_acc(tr, base), 3), 'temp', round(tm, 3), flush=True)
    od = OUT / 'h12'; od.mkdir(exist_ok=True)
    rows = []
    for C in (0.05, 0.2):
        P = oof_lr(tr, X, C=C)
        np.save(od / f'oof_real_C{C}.npy', P)
        rec = per_class_recall(y, P)
        r0 = dict(C=C, mode='member', cover=0, W=0, bacc=round(bacc(y, P), 4), pair=round(pair_acc(tr, P), 3),
                  glm=rec['glm-5.3'], flash=rec['glm-5.3-flash'], fable=rec['claude-fable-5'])
        print(r0, flush=True); rows.append(r0)
        for mode in ('mass', 'close'):
            for cover in (0.1, 0.15, 0.2, 0.3, 0.5, 1.0):
                for W, t in ((0.5, None), (1.0, None), (1.0, tm)):
                    p = blend(base, P, cover, W, mode, t)
                    s = score(tr, p); rc = per_class_recall(y, p)
                    r = dict(C=C, mode=mode, cover=cover, W=W if t is None else f'{W}/T', **s,
                             d_m2=round(s['m2'] - b0['m2'], 4), d_bacc=round(s['bacc'] - b0['bacc'], 4),
                             pair=round(pair_acc(tr, p), 3), glm=rc['glm-5.3'], flash=rc['glm-5.3-flash'],
                             fable=rc['claude-fable-5'], gap_sd=round(lb_gap_sd(base, p, y), 4))
                    print(r, flush=True); rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(od / 'lab_real.csv', index=False)
    print(df[df['mode'] != 'member'].sort_values('d_m2', ascending=False).head(12).to_string())
    print('saved', od / 'lab_real.csv', flush=True)


if __name__ == '__main__':
    main()
