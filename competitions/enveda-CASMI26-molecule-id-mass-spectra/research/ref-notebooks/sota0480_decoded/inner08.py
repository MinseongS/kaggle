## 1. Attributed reproduction assets

The pipeline is assembled from public components by several authors. [Public Models and Candidate Sets](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets) holds
byte-identical copies of the public datasets it needs, each in a folder named after its source and listed with author
and licence in `ATTRIBUTION.md`. The top level keeps the 134 flat input files of the original v4g inference notebook
(v4g is the version label of that upstream notebook). Fourteen folders date from the version of 13 October; the
standardised ChEBI and LIPID MAPS structures were added on 16 October and the PubChemLite candidates on 18 October, and
the earlier ChEBI and LIPID MAPS bank is retained so that older versions can be reproduced. The sixteen source folders
are thus available through one attached dataset; the original licences and notices apply to every copied folder. Table 1 lists the folders with their role.

Kaggle mounts datasets under different paths in older and newer notebooks, so each dataset is located by a file it
contains:

```python
import glob
from pathlib import Path

def dataset_dir(slug, marker):
    hits = sorted(glob.glob(f'/kaggle/input/**/{slug}/{marker}', recursive=True), key=len)
    return Path(hits[0]).parent if hits else None

V4G = dataset_dir('casmi26-attributed-v4g-reproduction-assets', 'ATTRIBUTION.md')
```