"""H10: does pub694's V1 likelihood recipe work with proxy scorers we can run locally?

V1 (pub694, outputs/pubcheck/v1): per-text token stats (features.py, 24 values) under two sibling scorers
(GLM-5.3-Flash and GLM-5.3, the real source models), plus 6 flash-minus-glm53 difference features ->
18-class LR (StandardScaler, C 0.05) on train 2,699 -> blended only on the texts ranked highest by
p(glm-5.3)+p(glm-5.3-flash) (cover 15-30 %), z + W * logp_member. Author's train OOF: +0.030 at 15-30 % cover.

Here: same recipe, scorers = sibling pairs available locally
  qpair : Qwen3-1.7B-Base vs Qwen3-4B-Base  (V1 24 stats, recomputed here; max_len 160 like V1 and 512)
  gpair : GLM-4-9B-0414 vs glm-edge-1.5b    (H2 11 stats, already in outputs/lik; GLM family proxy)
Eval (prompt GroupKFold OOF): member bacc, glm-5.3|flash same-prompt pair accuracy, lab base6 + selective blend
(cover 0.15/0.30/1.0, W 0.5/1), m2 (test-like 2-row cut).

nohup uv run python src/h10_lik.py > outputs/jobs/<ts>-H10.log 2>&1 &     (--smoke: 64 rows, no eval)
"""
from __future__ import annotations

import argparse
import gc
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

from cvlib import LABELS, OUT, bacc, folds, lb_gap_sd, load_train, per_class_recall
from stacklab import load_public, logmix, score

OD = OUT / 'h10'
SCORERS = {'q17': 'Qwen/Qwen3-1.7B-Base', 'q4b': 'Qwen/Qwen3-4B-Base'}
FN = ['n_tok', 'lp_mean', 'lp_std', 'lp_q05', 'lp_q10', 'lp_q25', 'lp_q50', 'lp_q75', 'lp_q90', 'lp_min', 'ent_mean',
      'ent_std', 'fdg', 'surprise_mean', 'z_mean', 'logrank_mean', 'top1', 'top5', 'top20', 'rank_ge100',
      'lp_mean_first', 'lp_mean_second', 'bpc', 'tok_per_char']
DIFF = ['lp_mean', 'lp_q50', 'ent_mean', 'top1', 'logrank_mean', 'fdg']
GLM = [LABELS.index('glm-5.3'), LABELS.index('glm-5.3-flash')]


def one(lp, h, m2, rank, n_chars):
    n = len(lp)
    var = np.maximum(m2 - h * h, 1e-9)
    half = max(n // 2, 1)
    q = np.quantile(lp, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90])
    return [n, lp.mean(), lp.std(), *q, lp.min(), h.mean(), h.std(), (lp + h).sum() / np.sqrt(var.sum()),
            (-lp - h).mean(), ((lp + h) / np.sqrt(var)).mean(), np.log1p(rank).mean(), (rank == 0).mean(),
            (rank < 5).mean(), (rank < 20).mean(), (rank >= 100).mean(), lp[:half].mean(),
            lp[half:].mean() if n > half else lp.mean(), -lp.sum() / max(n_chars, 1) / np.log(2), n / max(n_chars, 1)]


@torch.no_grad()
def extract(tag, max_len, texts, bs=4, od=None):
    out = (od or OD) / f'feat_{tag}_L{max_len}.npy'
    if out.exists() and len(np.load(out)) == len(texts):
        print(tag, max_len, 'exists, skip', flush=True)
        return
    name = SCORERS[tag]
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = 'right'
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to('mps').eval()
    order = np.argsort([len(t) for t in texts])
    F = np.zeros((len(texts), len(FN)), dtype=np.float64)
    t0 = time.time()
    for i in range(0, len(texts), bs):
        idx = order[i:i + bs]
        b = tok([(tok.bos_token or '') + texts[j] for j in idx], return_tensors='pt', padding=True,
                truncation=True, max_length=max_len + 1, add_special_tokens=False).to('mps')
        lg_all = m(input_ids=b.input_ids, attention_mask=b.attention_mask).logits[:, :-1]
        for k, j in enumerate(idx):
            mk = b.attention_mask[k, 1:].bool()
            lg = lg_all[k][mk].float()
            tgt = b.input_ids[k, 1:][mk]
            lp = torch.log_softmax(lg, -1)
            p = lp.exp()
            tl = lp.gather(-1, tgt[:, None])[:, 0]
            h = -(p * lp).sum(-1)
            m2 = (p * lp * lp).sum(-1)
            rank = (lp > tl[:, None]).sum(-1)
            F[j] = one(tl.cpu().double().numpy(), h.cpu().double().numpy(), m2.cpu().double().numpy(),
                       rank.cpu().numpy(), len(texts[j]))
        del lg_all
        if i % (bs * 100) == 0:
            print(f'  {tag} L{max_len} {i}/{len(texts)} {time.time() - t0:.0f}s', flush=True)
    bad = int((~np.isfinite(F)).any(1).sum())
    print(f'{tag} L{max_len} done {time.time() - t0:.0f}s, non-finite rows {bad}', flush=True)
    np.save(out, F)
    del m
    gc.collect()
    torch.mps.empty_cache()


def design(fa, fb, names):
    ia = [names.index(c) for c in DIFF if c in names]
    d = fa[:, ia] - fb[:, ia]
    X = np.hstack([fa, fb, d])
    return np.nan_to_num(X)


def oof_lr(tr, X, C=0.05):
    P = np.zeros((len(tr), len(LABELS)))
    for a, b in folds(tr):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        clf.fit(X[a], tr.y.values[a])
        P[b] = clf.predict_proba(X[b])
    return P


def pair_acc(tr, P):
    """same prompt, glm-5.3 vs flash rows: share where the member's log-ratio orders the two correctly."""
    d = pd.DataFrame({'pid': tr.prompt_id, 'm': tr.model, 'r': np.log(P[:, GLM[0]] + 1e-9) - np.log(P[:, GLM[1]] + 1e-9)})
    a = d[d.m == 'glm-5.3'].set_index('pid').r
    b = d[d.m == 'glm-5.3-flash'].set_index('pid').r
    j = a.index.intersection(b.index)
    return float((a[j] > b[j]).mean())


def selective(base, member, cover, W):
    z = np.log(base + 1e-9)
    s = base[:, GLM].sum(1)
    k = int(round(cover * len(base)))
    sel = np.argsort(-s)[:k]
    z2 = z.copy()
    z2[sel] += W * np.log(member[sel] + 1e-9)
    e = np.exp(z2 - z2.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def evaluate(tr):
    pub = load_public(tr)
    base = logmix(list(pub.values()), [1.0] * len(pub))
    y = tr.y.values
    b0 = score(tr, base)
    gl0 = per_class_recall(y, base)[['glm-5.3', 'glm-5.3-flash']].round(3).to_dict()
    print('base6', b0, 'pair', round(pair_acc(tr, base), 3), gl0, flush=True)
    variants = {}
    for L in (160, 512):
        fa, fb = OD / f'feat_q17_L{L}.npy', OD / f'feat_q4b_L{L}.npy'
        if fa.exists() and fb.exists():
            variants[f'qpair_L{L}'] = design(np.load(fb), np.load(fa), FN)   # bigger minus smaller sibling
            variants[f'q4b_L{L}'] = np.nan_to_num(np.load(fb))
    lik = OUT / 'lik'
    if (lik / 'glm9.npy').exists() and (lik / 'glmedge.npy').exists():
        from likfeat import FN as FN2
        variants['gpair_h2'] = design(np.load(lik / 'glm9.npy'), np.load(lik / 'glmedge.npy'), FN2)
    rows = []
    for name, X in variants.items():
        P = oof_lr(tr, X)
        np.save(OD / f'oof_{name}.npy', P)
        rec = per_class_recall(y, P)
        r0 = dict(variant=name, cover='member', W=0, bacc=round(bacc(y, P), 4), pair=round(pair_acc(tr, P), 3),
                  glm=rec['glm-5.3'], flash=rec['glm-5.3-flash'])
        print(r0, flush=True)
        rows.append(r0)
        for cover in (0.15, 0.30, 1.0):
            for W in (0.5, 1.0):
                p = selective(base, P, cover, W)
                s = score(tr, p)
                rc = per_class_recall(y, p)
                r = dict(variant=name, cover=cover, W=W, **s, d_m2=round(s['m2'] - b0['m2'], 4),
                         d_bacc=round(s['bacc'] - b0['bacc'], 4), pair=round(pair_acc(tr, p), 3),
                         glm=rc['glm-5.3'], flash=rc['glm-5.3-flash'], gap_sd=round(lb_gap_sd(base, p, y), 4))
                print(r, flush=True)
                rows.append(r)
    pd.DataFrame(rows).to_csv(OD / 'lab.csv', index=False)
    print('saved', OD / 'lab.csv', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--lens', nargs='*', type=int, default=[160, 512])
    ap.add_argument('--eval_only', action='store_true')
    a = ap.parse_args()
    OD.mkdir(parents=True, exist_ok=True)
    tr = load_train()
    if a.smoke:
        sd = OD / 'smoke'
        sd.mkdir(exist_ok=True)
        texts = tr.text.fillna('').astype(str).tolist()[:16]
        for tag in SCORERS:
            extract(tag, 512, texts, od=sd)
            print('smoke', tag, np.load(sd / f'feat_{tag}_L512.npy')[:2].round(3), flush=True)
        return
    texts = tr.text.fillna('').astype(str).tolist()
    if not a.eval_only:
        for L in a.lens:
            for tag in SCORERS:
                extract(tag, L, texts)
    evaluate(tr)
    print('ALLDONE', flush=True)


if __name__ == '__main__':
    main()
