"""H2 likelihood fingerprint: per-text token log-prob statistics under several open-weight scorers.

For each scorer, saves outputs/lik/<tag>.npy (train order, n x F) with:
  lp_mean, lp_sd, lp_p10, lp_p50, lp_p90, ent_mean, ent_sd, top1, top5, lp_over_ent, ntok
Then evaluates (src/likeval.py): same-prompt pair win rates, LR OOF, stack lab.

nohup uv run python src/likfeat.py --scorers q17 glmedge phi4 glm9 > outputs/jobs/<ts>-H2.log 2>&1 &
"""
from __future__ import annotations

import argparse
import gc
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cvlib import OUT, load_train

SCORERS = {
    "q17": ("Qwen/Qwen3-1.7B-Base", 8, False),
    "glmedge": ("zai-org/glm-edge-1.5b-chat", 8, True),
    "phi4": ("microsoft/Phi-4-mini-instruct", 4, True),
    "glm9": ("zai-org/GLM-4-9B-0414", 2, True),  # ~19GB; cache deleted after use (disk is tight)
}
FN = ["lp_mean", "lp_sd", "lp_p10", "lp_p50", "lp_p90", "ent_mean", "ent_sd", "top1", "top5", "lp_over_ent", "ntok"]


def run(tag: str, max_len: int):
    name, bs, delete_after = SCORERS[tag]
    out = OUT / "lik" / f"{tag}.npy"
    if out.exists():
        print(tag, "exists, skip", flush=True)
        return
    tr = load_train()
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to("mps").eval()
    texts = tr.text.tolist()
    order = np.argsort([len(t) for t in texts])
    F = np.zeros((len(texts), len(FN)), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            b = tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True,
                    max_length=max_len).to("mps")
            lg_all = m(input_ids=b.input_ids, attention_mask=b.attention_mask).logits[:, :-1]
            for k, j in enumerate(idx):
                mk = b.attention_mask[k, 1:].bool()
                if mk.sum() == 0:
                    continue
                lg = lg_all[k][mk].float()  # (T, V) one row at a time keeps memory small
                tgt = b.input_ids[k, 1:][mk]
                lp = torch.log_softmax(lg, -1)
                tl = lp.gather(-1, tgt[:, None])[:, 0]
                ent = -(lp.exp() * lp).sum(-1)
                rank = (lp > tl[:, None]).sum(-1)
                x, e, r = tl.cpu().numpy(), ent.cpu().numpy(), rank.cpu().numpy()
                F[j] = [x.mean(), x.std(), *np.percentile(x, [10, 50, 90]), e.mean(), e.std(),
                        (r == 0).mean(), (r < 5).mean(), -x.mean() / max(e.mean(), 1e-3), np.log1p(len(x))]
            del lg_all
            if i % (bs * 80) == 0:
                print(f"{tag} {i}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
    out.parent.mkdir(exist_ok=True)
    np.save(out, F)
    print(tag, "done", f"{time.time() - t0:.0f}s", flush=True)
    del m
    gc.collect()
    torch.mps.empty_cache()
    if delete_after:
        d = Path.home() / ".cache/huggingface/hub" / ("models--" + name.replace("/", "--"))
        shutil.rmtree(d, ignore_errors=True)
        print("deleted cache", d, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorers", nargs="+", default=list(SCORERS))
    ap.add_argument("--max_len", type=int, default=384)
    a = ap.parse_args()
    for t in a.scorers:
        try:
            run(t, a.max_len)
        except Exception as e:  # keep going with the other scorers
            print(t, "FAILED", repr(e), flush=True)
    import subprocess, sys
    subprocess.run([sys.executable, str(Path(__file__).with_name("likeval.py"))], check=False)


if __name__ == "__main__":
    main()
