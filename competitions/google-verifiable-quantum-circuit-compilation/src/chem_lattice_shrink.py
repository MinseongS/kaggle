"""공개 격자 테이블에서 형상 축소 (B: rho 마다 |w| 합 최소 b 제거, C: Lambda 기여 최소 c 제거) → 코드 재투영 → state npz (q,w,W).
Usage: uv run python src/chem_lattice_shrink.py <out.npz> --dropB 8 [--dropC 0]"""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from chem_qat import PUB, N, project_words, load_inputs
from chem_cont_opt import shrink
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--dropB", type=int, default=0); ap.add_argument("--dropC", type=int, default=0)
a = ap.parse_args()
d = np.load(PUB); inp = load_inputs(str(PUB)); w = np.asarray(inp.w); W = np.asarray(inp.W)
R, B, C = w.shape
q = d["angle_words"][N:].reshape(R, B, 75).astype(float)
# shrink on q as if it were U (same row selection logic)
mag = np.abs(w).sum(2)
keep = np.sort(np.argsort(-mag, axis=1)[:, :B - a.dropB], axis=1)
q2 = np.stack([q[r][keep[r]] for r in range(R)]); w2 = np.stack([w[r][keep[r]] for r in range(R)])
_, w2, W2 = shrink(np.zeros((R, B - a.dropB, 2)), w2, W, a.dropC, 0)
qq, codes = project_words(q2.reshape(-1, 75))
chg = (qq != np.mod(q2.reshape(-1, 75), 256)).sum()
print(f"shape {w2.shape} words changed by re-coding: {chg} / {qq.size}")
np.savez(a.out, q=qq, w=w2, W=W2)
