"""F1 lab upgrade: reproduce pub684's heaviest CPU member (comp_stack 'stylegram', W=1.516) as a train OOF.

pub684 (s019, LB 0.684) comp_stack.py: StyleGrams (char 3-5, word 1-3, shape 2-6, function-word 1-3 TF-IDF)
fit on train + extra passages, LinearSVC C=0.5 with extra rows reweighted (EXTRA_SHARE 0.5), and on test rows
in content groups of size 2..18 a second SVC trained on group-centred features replaces the plain one.

Here: prompt GroupKFold (cvlib.folds). Per fold the SVCs see train-fold + extra only. Variants written:
  plain  : plain SVC probs
  cfull  : centred SVC on held-out rows, centring by true prompt group (full panel, unlike test)
  c2     : centred SVC, held-out rows centred within random pairs of the same prompt (test-like m=2 groups)
  ccont  : centred SVC, centring by content clusters of the held-out fold (full panels, not test-like)
  ccont2 : test-like: rows split into pair subsets (subset s = pair s of every train prompt, ~300 rows), content
           clusters per subset (pub684 test procedure), centred SVC on rows in clusters of size 2..18, plain otherwise
Deviations (logged in EXPERIMENTS): vectorizer fit once on train+extra (label-free); open pool rows flagged
near/regen of train prompts dropped (they would leak into CV only); passages_clean.csv (pv_) not available locally.

uv run python src/f1_stylegram.py [--smoke] [--jobs 3]
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix, diags, hstack, vstack
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from cvlib import DATA, LABELS, OUT, folds, load_train

K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
GROUP_MIN, GROUP_MAX, STYLE_GROUP_THRESH = 2, 18, 0.90
EXTRA_MIN_LABELS, EXTRA_SHARE = 12, 0.5
EXT = DATA / "ext"
OD = OUT / "f1sg"

FUNCTION_WORDS = frozenset("a an the and or but if while although because as so than that which who whom whose this these those it its "
                           "they them their theirs he him his she her hers we us our ours you your yours i me my mine in on at to from with "
                           "without for of by over under between through into about is are was were be been being have has had do does did "
                           "can could will would shall should may might must not no nor all any some each every both either neither other "
                           "another such only also just very too more most less least here there when where why how what whether then now "
                           "still yet even much many few little".split())
TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def shape_view(t):
    return re.sub(r"[^\W\d_]+", lambda m: 'X' if m[0].isupper() else 'x', t)


def function_view(t):
    return ' '.join(w.lower() if (w.lower() in FUNCTION_WORDS or not w.isalnum()) else 'CONTENT' for w in TOKEN_RE.findall(t))


def ident(t):
    return t


VIEWS = [('char', ident, (3, 5), 250_000, 1.0), ('word', ident, (1, 3), 180_000, 0.7),
         ('char', shape_view, (2, 6), 60_000, 0.5), ('word', function_view, (1, 3), 50_000, 0.5)]


def style_matrix(texts, fit_n=None, verbose=True):
    """fit_n: fit the vectorizers on texts[:fit_n] only (pub684 StyleGrams().fit(train) then transform(test))."""
    mats = []
    for analyzer, view, ngr, maxf, w in VIEWS:
        opts = dict(analyzer=analyzer, ngram_range=ngr, lowercase=False, sublinear_tf=True, min_df=2, max_features=maxf, dtype=np.float64)
        if analyzer == 'word':
            opts['token_pattern'] = r"(?u)\b\w+\b|[^\w\s]"
        v = [view(t) for t in texts]
        if fit_n is None:
            mats.append(TfidfVectorizer(**opts).fit_transform(v) * w)
        else:
            mats.append(TfidfVectorizer(**opts).fit(v[:fit_n]).transform(v) * w)
        if verbose:
            print(f'  view {analyzer}/{view.__name__} done', flush=True)
    return hstack(mats, format='csr')


def load_extra(smoke: bool) -> pd.DataFrame:
    srcs = [(EXT / 'ntl-extra-api-passages/ntl_extra_passages_claude.csv', 'model', None, None),
            (EXT / 'ntl-free-proxy-generations/gen_passages.csv', 'model', None,
             ('batch', {f'b{i}' for i in (1, 2, *range(5, 16))} | {f'v2b{i:02d}' for i in range(1, 21)})),
            (EXT / 'ntl-generations/ntl_generations.csv', 'label', 'finish_reason',
             ('batch', {'b001', 'b001g', 'b003', 'b003a', 'd1028', 'd1029', 'd1030', 'pilot', 'pilot2', 'pilot3', 'pilotpro'})),
            (EXT / 'ntl-proxy-generations/ntl_proxy_generations.csv', 'label', None, None)]
    parts = []
    for f, lab, fin, pin in srcs:
        d = pd.read_csv(f)
        if pin is not None and pin[0] in d:
            d = d[d[pin[0]].astype(str).isin(pin[1])]
        if fin and fin in d:
            d = d[d[fin].eq('stop')]
        d = d.rename(columns={lab: 'model'})[['prompt_id', 'model', 'text']].copy()
        d['prompt_id'] = f.parent.name + ':' + d['prompt_id'].astype(str)
        print(f'  extra {f.name}: {len(d)}', flush=True)
        parts.append(d)
    p = pd.read_parquet(DATA / 'open_pool/ntl_open_pool.parquet')
    p = p[~(p.flag_near_train_prompt | p.flag_train_prompt_regen)]
    p = p[['prompt_group', 'model', 'text']].rename(columns={'prompt_group': 'prompt_id'})
    p['prompt_id'] = 'op_' + p['prompt_id'].astype(str)
    parts.append(p)
    x = pd.concat(parts, ignore_index=True)
    x = x[x['model'].isin(LABELS)].copy()
    x['text'] = x['text'].astype(str).map(lambda t: re.sub(r'\s+', ' ', re.sub(r'^\*\*(.*)\*\*$', r'\1', t.strip())).strip())
    x = x[x['text'].str.split().str.len().between(30, 300)].drop_duplicates(subset=['model', 'text'])
    x = x.drop_duplicates(subset=['prompt_id', 'model'])
    x = x[x.groupby('prompt_id')['model'].transform('nunique') >= EXTRA_MIN_LABELS].reset_index(drop=True)
    if smoke:
        x = x[x.prompt_id.isin(pd.Series(x.prompt_id.unique()).sample(300, random_state=0))].reset_index(drop=True)
    return x


def group_centre(X, groups, lo=GROUP_MIN, hi=GROUP_MAX):
    X = csr_matrix(X)
    _, inv, cnt = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
    keep = np.flatnonzero((cnt >= lo) & (cnt <= hi))
    if not len(keep):
        return X.copy()
    col = np.full(len(cnt), -1); col[keep] = np.arange(len(keep))
    rows = np.flatnonzero(col[inv] >= 0)
    M = csr_matrix((np.ones(len(rows)), (rows, col[inv][rows])), shape=(X.shape[0], len(keep)))
    means = diags(1.0 / cnt[keep]) @ (M.T @ X)
    return (X - M @ means).tocsr()


def eligible(groups, lo=GROUP_MIN, hi=GROUP_MAX):
    _, inv, cnt = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
    s = cnt[inv]
    return (s >= lo) & (s <= hi)


def content_groups(texts):
    X = TfidfVectorizer(stop_words='english', sublinear_tf=True, max_features=100_000, dtype=np.float32).fit_transform(texts)
    D = np.clip(1.0 - (X @ X.T).toarray(), 0.0, 1.0)
    med = max(float(np.median(D[np.triu_indices(len(texts), 1)])), 1e-6)
    D = D / med
    np.fill_diagonal(D, 0.0)
    return fcluster(linkage(squareform(D, checks=False), method='average'), STYLE_GROUP_THRESH, criterion='distance')


def probs(svc, X):
    S = svc.decision_function(X)
    S = S - S.max(1, keepdims=True)
    P = np.exp(S); P /= P.sum(1, keepdims=True)
    out = np.zeros((X.shape[0], K)); out[:, svc.classes_] = P
    return out


def pair_groups(prompts, seed):
    rng = np.random.default_rng(seed)
    g = np.empty(len(prompts), dtype=object)
    for p, idx in pd.Series(np.arange(len(prompts))).groupby(np.asarray(prompts)).groups.items():
        idx = rng.permutation(np.asarray(idx))
        for j, i in enumerate(idx):
            g[i] = f'{p}#{min(j // 2, (len(idx) - 2) // 2) if len(idx) >= 2 else 0}'  # odd tail joins last pair (size 3)
    return g


def run_fold(k, tri, vai, X_tr, y, prompt, X_ex, ey, eg, texts, Xc2, el2):
    t0 = time.time()
    n_tr = np.bincount(y[tri], minlength=K).astype(float)
    n_ex = np.bincount(ey, minlength=K).astype(float)
    w = np.concatenate([np.where(n_ex[y[tri]] > 0, 1.0 - EXTRA_SHARE, 1.0), EXTRA_SHARE * n_tr[ey] / np.maximum(n_ex[ey], 1.0)])
    yy = np.concatenate([y[tri], ey])
    svc_p = LinearSVC(C=0.5, random_state=42, max_iter=4000).fit(vstack([X_tr[tri], X_ex]).tocsr(), yy, sample_weight=w)
    Xc = vstack([group_centre(X_tr[tri], prompt[tri]), group_centre(X_ex, eg, GROUP_MIN, 10 ** 6)]).tocsr()
    svc_c = LinearSVC(C=0.5, random_state=42, max_iter=4000).fit(Xc, yy, sample_weight=w)
    Xv = X_tr[vai]
    plain = probs(svc_p, Xv)
    out = {'plain': plain}
    out['cfull'] = probs(svc_c, group_centre(Xv, prompt[vai]))
    g2 = pair_groups(prompt[vai], seed=k)
    out['c2'] = probs(svc_c, group_centre(Xv, g2))
    gc = content_groups([texts[i] for i in vai])
    el = eligible(gc)
    cc = plain.copy()
    if el.any():
        cc[el] = probs(svc_c, group_centre(Xv[el], gc[el]))
    out['ccont'] = cc
    c2c = plain.copy()
    ev = el2[vai]
    if ev.any():
        c2c[ev] = probs(svc_c, Xc2[vai][ev])
    out['ccont2'] = c2c
    print(f'fold {k}: {time.time() - t0:.0f}s, content-eligible {el.mean():.2f}', flush=True)
    return k, vai, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--dense', type=int, default=0, help='add this many unlabeled extra rows (2 per extra prompt) to each ccont2 clustering subset (test density ~4000 rows)')
    a = ap.parse_args()
    t0 = time.time()
    tr = load_train()
    if a.smoke:
        tr = tr[tr.prompt_id.isin(tr.prompt_id.drop_duplicates().sample(60, random_state=0))].reset_index(drop=True)
    ex = load_extra(a.smoke)
    print(f'train {len(tr)}, extra {len(ex)} rows / {ex.prompt_id.nunique()} prompts', flush=True)
    TR = tr.text.tolist()
    X = style_matrix(TR + ex.text.tolist())
    X_tr, X_ex = X[:len(TR)], X[len(TR):]
    print(f'features {X.shape}, nnz {X.nnz}, {time.time() - t0:.0f}s', flush=True)
    y = tr.y.to_numpy(); prompt = tr.prompt_id.astype(str).to_numpy(dtype=object)
    ey = ex.model.map(L2I).to_numpy(); eg = ex.prompt_id.to_numpy(dtype=object)
    # test-like content groups: subset s = s-th random pair of every prompt; cluster each subset by content
    pg = pair_groups(prompt, seed=123)
    sub = np.array([g.split('#')[1] for g in pg])
    gc2 = np.empty(len(tr), dtype=object)
    rng = np.random.default_rng(7)
    ex_pairs = ex.groupby('prompt_id').head(2).index.to_numpy()
    blocks = {}
    for s_ in np.unique(sub):
        idx = np.flatnonzero(sub == s_)
        add = rng.choice(ex_pairs, min(a.dense, len(ex_pairs)), replace=False) if a.dense else np.array([], dtype=int)
        texts = [TR[i] for i in idx] + [ex.text.iat[j] for j in add]
        g = content_groups(texts)
        gc2[idx] = [f'{s_}:{c}' for c in g[:len(idx)]]
        Xs = vstack([X_tr[idx], X_ex[add]]).tocsr() if len(add) else X_tr[idx]
        blocks[s_] = (idx, group_centre(Xs, g)[:len(idx)], g)
    el2 = np.zeros(len(tr), dtype=bool)
    rows, mats = [], []
    for s_, (idx, Xs_c, g) in blocks.items():
        _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
        el2[idx] = ((cnt[inv] >= GROUP_MIN) & (cnt[inv] <= GROUP_MAX))[:len(idx)]
        rows.append(idx); mats.append(Xs_c)
    order = np.argsort(np.concatenate(rows))
    Xc2 = vstack(mats).tocsr()[order]
    _, sz = np.unique(gc2, return_counts=True)
    print(f'ccont2 (dense={a.dense}) train-row groups: {len(sz)}, eligible rows {el2.mean():.2f}, train-only size dist {np.bincount(np.minimum(sz, 10))}', flush=True)
    res = Parallel(n_jobs=a.jobs)(delayed(run_fold)(k, tri, vai, X_tr, y, prompt, X_ex, ey, eg, TR, Xc2, el2)
                                  for k, (tri, vai) in enumerate(folds(tr)))
    OD.mkdir(parents=True, exist_ok=True)
    tag = ('_smoke' if a.smoke else '') + (f'_dense{a.dense}' if a.dense else '')
    for v in ['plain', 'cfull', 'c2', 'ccont', 'ccont2']:
        oof = np.zeros((len(tr), K))
        for _, vai, out in res:
            oof[vai] = out[v]
        np.save(OD / f'oof_stylegram_{v}{tag}.npy', oof)
        acc = (oof.argmax(1) == y)
        bacc = np.mean([acc[y == c].mean() for c in np.unique(y)])
        print(f'{v}: bacc {bacc:.4f}', flush=True)
    print(f'DONE {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
