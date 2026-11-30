"""F1 lab upgrade: reproduce pub684 comp_stack ENC_HEADS (plain heads) as train OOF on local MPS.

pub684 comp_stack.py ENC_HEADS: mean / stop-word+punct ('style') pooled hidden states of a frozen encoder,
StandardScaler + LogisticRegression(C=0.005) on train; test features standardised with the TEST set's own
mean/std (transductive). Weights in comp_stack W: desk 0.132, debv3l 0.05, electl 0.032.

Here: HF checkpoints (microsoft/deberta-v3-large, google/electra-large-discriminator, desklib/ai-text-detector-v1.01)
loaded with AutoModel like the notebook. Features cached to outputs/f1enc/feat_<key>.npz, OOF by prompt GroupKFold.
Two OOF variants per head: 'te' (held-out fold standardised by its own stats, as pub684) and 'tr' (train scaler).

uv run python src/f1_enc.py [--keys desk debv3l electl] [--limit 200]
"""
from __future__ import annotations

import argparse
import re
import time

import numpy as np
import torch
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

from cvlib import LABELS, OUT, folds, load_train

K = len(LABELS)
OD = OUT / 'f1enc'
HEADS = {'debv3l': ('microsoft/deberta-v3-large', [(24, 'mean'), (6, 'mean')], 0.005),
         'electl': ('google/electra-large-discriminator', [(21, 'mean'), (24, 'style')], 0.005),
         'desk': ('desklib/ai-text-detector-v1.01', [(23, 'mean'), (23, 'style')], 0.005)}
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'


def style_token_mask(tok):
    pieces = [tok.decode([i]) for i in range(len(tok))]
    return torch.tensor([(p.strip().lower() in ENGLISH_STOP_WORDS) or bool(re.fullmatch(r'\s*[^\w\s]+\s*', p)) for p in pieces])


@torch.no_grad()
def pooled(model, tok, texts, parts, bs=8, max_len=512):
    H = model.config.hidden_size
    out = {f'L{L}_{p}': np.zeros((len(texts), H), dtype=np.float32) for L, p in parts}
    smask = style_token_mask(tok).to(DEV) if any(p == 'style' for _, p in parts) else None
    order = np.argsort([len(t) for t in texts])
    t0 = time.time()
    for b, b0 in enumerate(range(0, len(texts), bs)):
        idx = order[b0:b0 + bs]
        enc = tok([texts[i] for i in idx], return_tensors='pt', padding=True, truncation=True, max_length=max_len).to(DEV)
        hs = model(**enc, output_hidden_states=True).hidden_states
        ma = enc['attention_mask'].float()
        for L, p in parts:
            m = ma * smask[enc['input_ids']].float() if p == 'style' else ma
            m = m.unsqueeze(-1)
            out[f'L{L}_{p}'][idx] = ((hs[L].float() * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy()
        if b % 50 == 0:
            print(f'    batch {b}, {b0}/{len(texts)} rows, {time.time() - t0:.0f}s', flush=True)
    return {k: np.nan_to_num(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keys', nargs='*', default=['desk', 'debv3l', 'electl'])
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    tr = load_train()
    if a.limit:
        tr = tr.iloc[:a.limit].reset_index(drop=True)
    y = tr.y.to_numpy(); texts = tr.text.astype(str).tolist()
    OD.mkdir(parents=True, exist_ok=True)
    tag = f'_lim{a.limit}' if a.limit else ''
    for key in a.keys:
        t0 = time.time()
        repo, parts, C = HEADS[key]
        fp = OD / f'feat_{key}{tag}.npz'
        if fp.exists():
            feats = dict(np.load(fp))
        else:
            tok = AutoTokenizer.from_pretrained(repo)
            model = AutoModel.from_pretrained(repo, dtype=torch.float32)
            if key == 'desk':  # checkpoint keys are 'model.*' (DesklibAIDetectionModel wrapper): strip prefix, else random init
                from huggingface_hub import hf_hub_download
                from safetensors.torch import load_file
                sd = load_file(hf_hub_download(repo, 'model.safetensors'))
                sd = {k[len('model.'):]: v for k, v in sd.items() if k.startswith('model.')}
                missing, unexpected = model.load_state_dict(sd, strict=False)
                print(f'  desk prefix-stripped load: missing {len(missing)}, unexpected {len(unexpected)}', flush=True)
                assert len(missing) <= 2, missing
            model = model.to(DEV).eval()
            print(f'{key}: loaded {type(model).__name__} from {repo}, {model.config.num_hidden_layers} layers, {time.time() - t0:.0f}s', flush=True)
            feats = pooled(model, tok, texts, parts)
            np.savez(fp, **feats)
            del model
            if DEV == 'mps':
                torch.mps.empty_cache()
        E = np.concatenate([feats[f'L{L}_{p}'] for L, p in parts], 1)
        oof = {'te': np.zeros((len(tr), K)), 'tr': np.zeros((len(tr), K))}
        for tri, vai in folds(tr):
            sc = StandardScaler().fit(E[tri])
            clf = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(E[tri]), y[tri])
            Ev = E[vai]
            oof['te'][np.ix_(vai, clf.classes_)] = clf.predict_proba((Ev - Ev.mean(0)) / (Ev.std(0) + 1e-6))
            oof['tr'][np.ix_(vai, clf.classes_)] = clf.predict_proba(sc.transform(Ev))
        for v, o in oof.items():
            np.save(OD / f'oof_{key}_{v}{tag}.npy', o)
            acc = o.argmax(1) == y
            print(f'{key} [{v}]: bacc {np.mean([acc[y == c].mean() for c in np.unique(y)]):.4f}', flush=True)
        print(f'{key} done {time.time() - t0:.0f}s', flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
