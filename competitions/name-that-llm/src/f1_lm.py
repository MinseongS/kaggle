"""F1 lab upgrade (long job): pub684 comp_stack LM_HEADS pooled hidden-state features for train rows, on local MPS.

pub684 LM_HEADS (truncated decoders, keep = max layer + 1):
  q3_4b  Qwen3-4B-Base   parts L4 style, L7 style (+ L4 mean for gauss head)   -> twin W 0.125, gauss_q3_4b_L4
  q3_8b  Qwen3-8B-Base   parts L7 mean, L22 mean                              -> twin W 0.329, gauss_q3_8b_L22
  (glm9b / q25_7b: checkpoints come from other users' Kaggle kernels, not reproduced here)
Plain heads have W 0 in pub684; only twin (group-centred LR) and gaussian group heads are used, both on test
groups. This job only caches features (outputs/f1lm/feat_<key>.npz); twin/gauss OOF under test-like 2-row
groups is evaluated in the next run (DAILY 4: test-group stages are judged on 2-row subsets).

uv run python src/f1_lm.py [--keys q3_4b q3_8b] [--limit 32]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from cvlib import OUT, load_train
from f1_enc import DEV, style_token_mask

OD = OUT / 'f1lm'
LMS = {'q3_4b': ('Qwen/Qwen3-4B-Base', [(4, 'style'), (7, 'style'), (4, 'mean')]),
       'q3_8b': ('Qwen/Qwen3-8B-Base', [(7, 'mean'), (22, 'mean')])}


@torch.no_grad()
def pooled(model, tok, texts, parts, bs=4, max_len=512):
    H = model.config.hidden_size
    out = {f'L{L}_{p}': np.zeros((len(texts), H), dtype=np.float32) for L, p in parts}
    smask = style_token_mask(tok).to(DEV) if any(p == 'style' for _, p in parts) else None
    order = np.argsort([len(t) for t in texts])
    t0 = time.time()
    for b, b0 in enumerate(range(0, len(texts), bs)):
        idx = order[b0:b0 + bs]
        batch = [(tok.bos_token or '') + texts[i] for i in idx]
        enc = tok(batch, return_tensors='pt', padding=True, truncation=True, max_length=max_len, add_special_tokens=False).to(DEV)
        hs = model(**enc, output_hidden_states=True).hidden_states
        ma = enc['attention_mask'].float()
        for L, p in parts:
            m = ma * smask[enc['input_ids'].clamp(max=len(smask) - 1)].float() if p == 'style' else ma
            m = m.unsqueeze(-1)
            out[f'L{L}_{p}'][idx] = ((hs[L].float() * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy()
        if b % 50 == 0:
            print(f'    batch {b}, {b0}/{len(texts)} rows, {time.time() - t0:.0f}s', flush=True)
    bad = sum(int(~np.isfinite(v).all()) for v in out.values())
    print(f'    non-finite parts: {bad}', flush=True)
    return {k: np.nan_to_num(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keys', nargs='*', default=['q3_4b', 'q3_8b'])
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    tr = load_train()
    if a.limit:
        tr = tr.iloc[:a.limit].reset_index(drop=True)
    texts = tr.text.astype(str).tolist()
    OD.mkdir(parents=True, exist_ok=True)
    tag = f'_lim{a.limit}' if a.limit else ''
    for key in a.keys:
        t0 = time.time()
        repo, parts = LMS[key]
        fp = OD / f'feat_{key}{tag}.npz'
        if fp.exists():
            print(f'{key}: cached', flush=True); continue
        keep = max(L for L, _ in parts) + 1
        cfg = AutoConfig.from_pretrained(repo)
        cfg.num_hidden_layers = keep
        if getattr(cfg, 'layer_types', None):
            cfg.layer_types = cfg.layer_types[:keep]
        tok = AutoTokenizer.from_pretrained(repo)
        tok.padding_side = 'right'
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModel.from_pretrained(repo, config=cfg, dtype=torch.bfloat16).to(DEV).eval()
        print(f'{key}: loaded {type(model).__name__} keep {keep}, {time.time() - t0:.0f}s', flush=True)
        feats = pooled(model, tok, texts, parts)
        np.savez(fp, **feats)
        del model
        torch.mps.empty_cache()
        print(f'{key} done {time.time() - t0:.0f}s', flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
