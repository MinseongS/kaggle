"""Rewrite bare /kaggle/input/<slug> dataset paths in a cloned public notebook to our mount layout
(/kaggle/input/datasets/<owner>/<slug>), using kernel-metadata.json dataset_sources. Clears outputs.

Public authors often have old datasets mounted at /kaggle/input/<slug>; on our account every dataset mounts under
/kaggle/input/datasets/<owner>/<slug>, so their mount asserts fail at commit (s023 v1/v2, 2026-11-14).

uv run python src/fix_mounts.py kernels/<name>
"""
import json
import re
import sys
from pathlib import Path

d = Path(sys.argv[1])
meta = json.loads((d / 'kernel-metadata.json').read_text())
nbp = d / meta['code_file']
nb = json.loads(nbp.read_text())
cnt = {}
for c in nb['cells']:
    if c['cell_type'] != 'code':
        continue
    src = ''.join(c['source'])
    for ds in meta.get('dataset_sources', []):
        o, s = ds.split('/')
        src, n = re.subn(r'/kaggle/input/(?!datasets/)' + re.escape(s) + r'(?![\w.-])', f'/kaggle/input/datasets/{o}/{s}', src)
        if n:
            cnt[ds] = cnt.get(ds, 0) + n
    c['source'], c['outputs'], c['execution_count'] = src, [], None
nbp.write_text(json.dumps(nb, indent=1))
print('rewritten:', cnt)
left = sorted(set(re.findall(r'/kaggle/input/(?!datasets/|competitions/|models/|notebooks/)[\w.-]+', nbp.read_text())))
print('bare /kaggle/input paths left (check: kernel sources / fallbacks):', left)
