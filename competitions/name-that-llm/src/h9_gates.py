"""H9 / F1 lab upgrade: reproduce pub684 comp_stack's CPU-only within-family gates and stylometry_lgb as train OOF,
then measure on the stack lab what each family gate does at pub684's lambda and around it.

pub684 comp_stack.py (s019, LB 0.684):
  family_gate(fam): StyleGrams fit on that family's training texts (+ extra rows of the family), LinearSVC
    claude: train claude rows + ntl_extra_passages_claude.csv (unweighted), C 0.5
    gpt/gemini: train + extra (weight 0.25), C 1.0, balanced;  glm: same, C 0.5
  _apply_conditional_family_gate: inside the family block of the final logit, mix base log-softmax with
    gate log-softmax (scores standardised per row) with strength min(0.45, lam/(1+lam)) * clip((0.45-margin)/0.45, 0, 1)
    lam: claude 1.5 (style gate), gpt/gemini/glm 0.25  (claude_lora gate needs GPU, not reproduced)
  stylometry_lgb: LightGBM on 20 + punct + stop-word rate features, train only.

Here: prompt GroupKFold (cvlib.folds). Each fold's gate sees train-fold rows + extra only.
Outputs outputs/h9/gate_<fam>.npy (n, |fam|) and oof_stylometry_lgb.npy, then lab table outputs/h9/lab.csv.

uv run python src/h9_gates.py [--smoke] [--jobs 4]
uv run python src/h9_gates.py --eval-only
"""
from __future__ import annotations

import argparse
import re
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import logsumexp
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.svm import LinearSVC

from cvlib import LABELS, OUT, folds, load_train, lb_gap_sd
from f1_stylegram import EXT, L2I, load_extra, style_matrix
from stacklab import load_public, score

K = len(LABELS)
FAMILY_IDX = {f: np.array([i for i, l in enumerate(LABELS) if l.startswith(f)]) for f in ('claude', 'gpt', 'gemini', 'glm')}
GATE_CFG = {'claude': dict(C=0.5, balanced=False, ex_w=1.0), 'gpt': dict(C=1.0, balanced=True, ex_w=0.25),
            'gemini': dict(C=1.0, balanced=True, ex_w=0.25), 'glm': dict(C=0.5, balanced=True, ex_w=0.25)}
PUB_LAM = {'claude': 1.5, 'gpt': 0.25, 'gemini': 0.25, 'glm': 0.25}
OD = OUT / 'h9'


def gate_fold(fam, k, tri, vai, TR, y, ex_t, ex_y, ex_w):
    t0 = time.time()
    idx = FAMILY_IDX[fam]
    m = np.isin(y[tri], idx)
    texts = [TR[i] for i in tri[m]] + list(ex_t)
    labels = np.concatenate([y[tri][m], ex_y])
    w = np.concatenate([np.ones(int(m.sum())), np.full(len(ex_t), ex_w)])
    X = style_matrix(texts + [TR[i] for i in vai], fit_n=len(texts), verbose=False)
    cfg = GATE_CFG[fam]
    svc = LinearSVC(C=cfg['C'], class_weight='balanced' if cfg['balanced'] else None, random_state=42, max_iter=4000)
    svc.fit(X[:len(texts)], labels, sample_weight=w)
    assert list(svc.classes_) == list(idx)
    d = svc.decision_function(X[len(texts):])
    d = np.column_stack([-d, d]) if len(idx) == 2 else d
    print(f'gate {fam} fold {k}: {len(texts)} rows, {time.time() - t0:.0f}s', flush=True)
    return fam, vai, d


PUNCT = list(',.;:!?()[]"\'-') + ['—', '–', '‘', '’', '“', '”', '…', '*', '/', '%']
STOPS = sorted(ENGLISH_STOP_WORDS)
SENT_RE, WORD_RE = re.compile(r'(?<=[.!?])\s+'), re.compile(r"[A-Za-z’']+")


def stylometry(t):  # verbatim from pub684 comp_stack.py
    words = WORD_RE.findall(t)
    low = [w.lower() for w in words]
    nw, nc = max(len(words), 1), max(len(t), 1)
    sents = [s for s in SENT_RE.split(t.strip()) if s]
    sl = np.array([len(WORD_RE.findall(s)) for s in sents] or [0], dtype=float)
    wl = np.array([len(w) for w in words] or [0], dtype=float)
    f = [np.log1p(nw), len(sents), sl.mean(), sl.std(), sl.max(), sl.min(), wl.mean(), wl.std(), (wl >= 9).mean(), len(set(low)) / nw,
         sum(c.isupper() for c in t) / nc, sum(c.isdigit() for c in t) / nc, sum(ord(c) > 127 for c in t) / nc,
         t.count(', ') / nw, t.count(' and ') / nw, t.count(' but ') / nw,
         sum(1 for s in sents if s[:1].isupper() and s.split()[0].lower() in ('this', 'these', 'it', 'they')) / max(len(sents), 1),
         sum(w.endswith('ly') for w in words) / nw, sum(w.endswith('ing') for w in words) / nw, sum(w.endswith('tion') for w in words) / nw]
    f += [t.count(q) / nw for q in PUNCT]
    counts = pd.Series(low).value_counts() if low else pd.Series(dtype=float)
    f += [counts.get(s, 0) / nw for s in STOPS]
    return f


def stylometry_oof(tr):
    import lightgbm as lgb
    F = np.array([stylometry(t) for t in tr.text], dtype=np.float32)
    y = tr.y.to_numpy()
    oof = np.zeros((len(tr), K))
    for tri, vai in folds(tr):
        b = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=10, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.5, reg_lambda=1.0, random_state=0, verbose=-1, n_jobs=4).fit(F[tri], y[tri])
        oof[np.ix_(vai, b.classes_)] = b.predict_proba(F[vai])
    return oof


def log_softmax(z):
    return z - logsumexp(z, axis=1, keepdims=True)


def apply_gate(logit, score_, fam, lam):  # verbatim logic of pub684 _apply_conditional_family_gate (style gates)
    if lam <= 0:
        return logit
    idx = FAMILY_IDX[fam]
    s = score_ - score_.mean(1, keepdims=True)
    s = s / np.maximum(np.sqrt(np.mean(s * s, axis=1, keepdims=True)), 0.25)
    gate_lp = log_softmax(s)
    base = logit[:, idx]
    base_lp = log_softmax(base)
    sp = np.sort(np.exp(base_lp), axis=1)
    conf = np.clip((0.45 - (sp[:, -1] - sp[:, -2])) / 0.45, 0.0, 1.0)
    st = min(0.45, lam / (1.0 + lam)) * conf
    out = logit.copy()
    out[:, idx] = logsumexp(base, axis=1)[:, None] + log_softmax((1 - st[:, None]) * base_lp + st[:, None] * gate_lp)
    return out


def evaluate(tr):
    y = tr.y.to_numpy()
    gates = {f: np.load(OD / f'gate_{f}.npy') for f in FAMILY_IDX}
    pub = list(load_public(tr).values())
    sg = np.load(OUT / 'f1sg/oof_stylegram_plain.npy')
    sty = np.load(OD / 'oof_stylometry_lgb.npy')
    bases = {'base6': (pub, [1.0] * 6), 'base6+sg': (pub + [sg], [1.0] * 6 + [1.0])}
    rows = []
    for f, g in gates.items():  # gate alone, within-family accuracy on true-family rows
        idx = FAMILY_IDX[f]; m = np.isin(y, idx)
        rows.append({'base': 'gate-only', 'name': f, 'within_acc': round(float((idx[g[m].argmax(1)] == y[m]).mean()), 4)})
    for bn, (mem, w) in bases.items():
        lp = sum(wi * np.log(mm / mm.sum(1, keepdims=True) + 1e-9) for wi, mm in zip(w, mem)) / sum(w)
        lp = log_softmax(lp)
        p0 = np.exp(lp)
        s0 = score(tr, p0)
        within = {f: round(float((FAMILY_IDX[f][p0[np.isin(y, FAMILY_IDX[f])][:, FAMILY_IDX[f]].argmax(1)] == y[np.isin(y, FAMILY_IDX[f])]).mean()), 4) for f in FAMILY_IDX}
        rows.append({'base': bn, 'name': 'none', **s0, 'd_m2': 0.0, **{f'w_{f}': v for f, v in within.items()}})
        sty_p = np.exp(log_softmax((sum(w) * lp + 0.5 * np.log(sty + 1e-9)) / (sum(w) + 0.5)))
        s = score(tr, sty_p); rows.append({'base': bn, 'name': 'stylometry_lgb@0.5', **s, 'd_m2': round(s['m2'] - s0['m2'], 4)})
        def run(name, lams):
            L = lp.copy()
            for f in ('claude', 'gpt', 'gemini', 'glm'):
                L = apply_gate(L, gates[f], f, lams.get(f, 0.0))
            p = np.exp(log_softmax(L))
            s = score(tr, p)
            wa = {f'w_{f}': round(float((FAMILY_IDX[f][p[np.isin(y, FAMILY_IDX[f])][:, FAMILY_IDX[f]].argmax(1)] == y[np.isin(y, FAMILY_IDX[f])]).mean()), 4) for f in FAMILY_IDX}
            rows.append({'base': bn, 'name': name, **s, 'd_m2': round(s['m2'] - s0['m2'], 4), 'gap_sd': round(lb_gap_sd(p, p0, y), 4), **wa})
        run('pub684 lams', PUB_LAM)
        for f in FAMILY_IDX:
            for lam in (0.25, 0.5, 1.0, 1.5, 3.0, 10.0):
                run(f'{f}@{lam}', {f: lam})
            run(f'pub684 minus {f}', {**PUB_LAM, f: 0.0})
    df = pd.DataFrame(rows)
    df.to_csv(OD / 'lab.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_rows', 200):
        print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--eval-only', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    tr = load_train()
    OD.mkdir(parents=True, exist_ok=True)
    if a.eval_only:
        evaluate(tr); return
    y = tr.y.to_numpy(); TR = tr.text.tolist()
    sty = stylometry_oof(tr)
    np.save(OD / 'oof_stylometry_lgb.npy', sty)
    print(f'stylometry_lgb OOF bacc {np.mean([(sty.argmax(1) == y)[y == c].mean() for c in range(K)]):.4f}, {time.time() - t0:.0f}s', flush=True)
    ex = load_extra(a.smoke)
    api = pd.read_csv(EXT / 'ntl-extra-api-passages/ntl_extra_passages_claude.csv')
    api = api[api.model.isin(LABELS)]
    ex_y = ex.model.map(L2I).to_numpy()
    tasks = []
    fl = folds(tr)
    for f in FAMILY_IDX:
        if f == 'claude':
            et, ey, ew = api.text.astype(str).tolist(), api.model.map(L2I).to_numpy(), 1.0
        else:
            me = np.isin(ex_y, FAMILY_IDX[f])
            et, ey, ew = ex.text[me].tolist(), ex_y[me], GATE_CFG[f]['ex_w']
        if a.smoke:
            et, ey = et[:400], ey[:400]
        for k, (tri, vai) in enumerate(fl):
            tasks.append((f, k, tri, vai, et, ey, ew))
    res = Parallel(n_jobs=a.jobs)(delayed(gate_fold)(f, k, tri, vai, TR, y, et, ey, ew) for f, k, tri, vai, et, ey, ew in tasks)
    for f in FAMILY_IDX:
        G = np.zeros((len(tr), len(FAMILY_IDX[f])))
        for ff, vai, d in res:
            if ff == f:
                G[vai] = d
        np.save(OD / f'gate_{f}.npy', G)
    print(f'gates done {time.time() - t0:.0f}s', flush=True)
    evaluate(tr)
    print(f'DONE {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
