"""H15 부속: dqi kmx 에서 지정 본문 줄 (INFO/REGISTER/APPEND 제외 번호) 을 지운 회로를 kmb 로 쓴다.
지울 줄 목록은 dqi_dead_ctrl.py 의 npz (lines, ops) — 줄 내용이 일치하는지 확인한다.
Usage: uv run python src/dqi_drop_lines.py <dqi.kmx> <dead.npz> <out.kmb> [--tmp out.kmx]"""
import argparse, os, numpy as np, kickmix as km
ap = argparse.ArgumentParser(); ap.add_argument('kmx'); ap.add_argument('dead'); ap.add_argument('out'); ap.add_argument('--tmp')
a = ap.parse_args()
d = np.load(a.dead); drop = dict(zip((int(x) for x in d['lines']), (str(o) for o in d['ops'])))
tmp = a.tmp or a.out + '.kmx'
ln = 0; n = 0
with open(a.kmx) as fh, open(tmp, 'w') as fo:
    for l in fh:
        if l.startswith(('REGISTER', 'APPEND', 'INFO')): fo.write(l); continue
        ln += 1
        if ln in drop:
            assert l.strip() == drop[ln], (ln, l, drop[ln]); n += 1; continue
        fo.write(l)
print('dropped', n, 'of', len(drop))
c = km.Circuit.from_file(tmp); print('qubits', c.num_qubits, 'static toffoli-like', c.operation_statistics().num_toffoli_like)
c.to_file(a.out, format='kmb'); os.remove(tmp); print('wrote', a.out)
