"""Build kernels/h2g2 from kernels/sota0480: H2 gate G2 — PubChem rank-1 promotion S_TAU 6.0 -> 5.0 (pop>=5, crel>150 unchanged).
Only the promotion-gate constant inside the pinned frozen pipeline changes; FROZEN_SHA256 is recomputed.
usage: python kernels/h2g2/build.py [S_TAU]"""
import base64, hashlib, json, sys, re
S_NEW = sys.argv[1] if len(sys.argv) > 1 else '5.0'
SRC = 'kernels/sota0480/casmi26-sota0480.ipynb'
nb = json.load(open(SRC))
cell = nb['cells'][11]
s = ''.join(cell['source'])
old_sha = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", s).group(1)
m = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", s)
raw = base64.b64decode(m.group(1))
assert hashlib.sha256(raw).hexdigest() == old_sha
fz = json.loads(raw)
hits = 0
for c in fz['cells']:
    src = ''.join(c['source'])
    if 'S_TAU, POP_TAU = 6.0, 5.0' in src:
        hits += src.count('S_TAU, POP_TAU = 6.0, 5.0')
        src = src.replace('S_TAU, POP_TAU = 6.0, 5.0', f'S_TAU, POP_TAU = {S_NEW}, 5.0  # H2 gate (casmi26-h2g2): public 6.0')
        c['source'] = [src]
assert hits == 1, f'gate line found {hits} times'
new_raw = json.dumps(fz).encode()
new_sha = hashlib.sha256(new_raw).hexdigest()
s = s.replace(old_sha, new_sha).replace(m.group(1), base64.b64encode(new_raw).decode())
cell['source'] = [s]
json.dump(nb, open('kernels/h2g2/casmi26-h2g2.ipynb', 'w'))
meta = json.load(open('kernels/sota0480/kernel-metadata.json'))
meta.update(id='mins00/casmi26-h2g2', title='casmi26-h2g2', code_file='casmi26-h2g2.ipynb', is_private=True)
json.dump(meta, open('kernels/h2g2/kernel-metadata.json', 'w'), indent=2)
print('ok gate hits', hits, 'sha', new_sha[:12], 'S_TAU', S_NEW)
