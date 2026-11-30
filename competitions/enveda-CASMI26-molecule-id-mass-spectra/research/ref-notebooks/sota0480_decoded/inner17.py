*Table 4. The natural-product panel: size and files; prior-only ranking of the candidates with the answer
formula; what the fold-safe checkpoint excluded from training; the PubChem-channel shortlist with and without it.*

## 4. Natural product knowledge table

[Natural Product Knowledge Table](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-knowledge-table) collects 153,964 natural products from LOTUS (frozen release of 2026-04-13) and NPAtlas, one row per InChIKey
connectivity block (`ik14`), with the scorer key, the pathway, superclass and class assigned by the NPClassifier model where available (7,101
entries have no pathway), producing organisms, PubChem documentation and flags for presence in the candidate pool and in
the training file; `lotus_structure_genus.parquet` adds 293,503 structure–genus pairs. Since version 15 the main engine's reference
library also holds 751 public MassBank, MoNA and GNPS spectra of 469 trained structures from the table's
`external_reference_spectra/` folder; the training file already contains 99.4% of the eligible public records. The table describes the chemistry
from which the hidden answers are likely drawn, not the answers themselves. In this catalogue 12,291 entries (8.0%) have a
spectrum in the competition training file and 151,115 (98.1%) are in the public candidate pool; these overlaps
describe the catalogue, not the composition of the hidden test. Since version 8
the PubChem channel uses its LOTUS reference counts, now read as a tier-aligned array from the popularity
dataset (Section 2). `candidate_joins.parquet` adds representative PubChem tier and PubChemLite rows,
joined by raw InChIKey connectivity block. Table 5 gives the composition and candidate coverage.

```python
TABLE = dataset_dir('casmi26-natural-product-knowledge-table', 'natural_products.parquet')
nt = pd.read_parquet(TABLE / 'natural_products.parquet',
                     columns=['ik14', 'scorer_key', 'smiles', 'np_pathway', 'in_casmi_train', 'in_casmi_pool'])
genus = pd.read_parquet(TABLE / 'lotus_structure_genus.parquet')    # structure-genus pairs, joined by `ik14`
```