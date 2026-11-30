## 2. PubChem popularity prior

A spectrum often fits several structures of the same formula almost equally well. The pipeline then prefers the
structure with more PubChem substance records and linked PubMed articles, through the **documentation prior**
`pop = ln(1 + substance records) + ln(1 + PubMed articles)` from [PubChem Popularity Prior](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior). The prior enters
three places. The PubChem channel orders its shortlist by `S = z(fingerprint score) + 0.15 · pop` (0.25 up to version 9), where `z`
standardises the fingerprint score over the molecule's shortlist; `S` is a ranking score, not a probability. The main list re-orders its pool candidates by
`z(ranker score) + 0.15 · pop`. A leading PubChem proposal with `S > 6` and `pop ≥ 5` may move to rank 1 (Section 5
gives the complete merge rule). Since version 3 of this notebook, PubChem candidates deposited by a spectral library
(MassBank Europe, MoNA or the NIST Mass Spectrometry Data Center) receive `pop + 0.5` in the PubChem channel: the bonus
contributes 0.075 directly to `S` and also counts in the channel's documentation shortlist and in the condition `pop ≥ 5`, while the
pool re-ordering keeps the unmodified prior. Since version 5, PubChem candidates found in COCONUT, LOTUS or NPAtlas
(`pc_np`) receive a further `pop + 1.0` in the same channel; on a simplified replay of the panel's PubChem candidates
this raised MRR@25 by 0.003, an optimistic figure because every panel answer is a natural product. Since version 8 the channel also adds
`0.5 · ln(1 + LOTUS references)` from the knowledge table of Section 4. The counts are pre-aligned by InChIKey connectivity block in
`pc_lotus_refs.npy` in the popularity dataset; on the
same replay the two natural-product terms together raised MRR@25 by 0.008. Since version 14 the channel also adds `0.5 · ln(1 + PubChem synonyms)` of the representative compound
(`pc_lsynonyms.npy` in the popularity dataset); on the panel's PubChem replay this raised MRR@25 from 0.9647 to
0.9703 (three molecules improved, none worse). Documentation measures how often a structure has been recorded, not whether
it is present in the sample.

Since version 15 the channel also searches two supplements of the same dataset: the 36,303 structures of its
version-4 delta and 11,177 structures deposited after the tier snapshot (PubChem release of 2026-10-19). The dataset
also carries the PubChem tier searched by the channel: 105,875,489 stored rows sorted by mass
(`pc_mass.npy`), whose SMILES are decoded from the byte buffer `pc_smiles.npy` with the offsets `pc_off.npy`. The
annotation arrays `pc_*.npy` follow these rows, the arrays `pool_*.npy` follow `pool_meta.parquet` of the assets in
`pid` order, and in the CSV views `tier_row` and `pool_row` give the array row; `pool_popularity.csv` is a table view
of the pool. Substance, PubMed and patent counts aggregate the
matched stereo variants of a structure. Version 5 of the dataset adds, for the representative PubChem compound (CID) of
each row, the groups of PubChem depositors that submitted it (spectral libraries, metabolite and pathway resources,
ChEBI, LIPID MAPS, drug and toxicology resources, chemical vendors, Wikidata), the numbers of distinct depositors and
vendors, and the number of MeSH (Medical Subject Headings) terms. A CID of 0 in the arrays, −1 in the CSV, marks an
unmatched structure; a zero flag of a matched structure means that no such depositor was found for its representative
CID, which does not exclude evidence on another stereo variant. Table 2 shows two isomers, structures with the same
formula C8H10N4O2: caffeine and isocaffeine.

```python
import numpy as np, pandas as pd
POP = dataset_dir('casmi26-pubchem-popularity-prior', 'pc_lsid.npy')
lsid = np.load(POP / 'pc_lsid.npy', mmap_mode='r')        # ln(1 + substance records), one value per tier row
pool = pd.read_csv(POP / 'pool_popularity.csv', usecols=['inchikey14', 'compound_name', 'pubchem_cid', 'pop'])
lotus_refs = np.load(POP / 'pc_lotus_refs.npy', mmap_mode='r')  # uint16 counts, same tier-row order
pool[pool.inchikey14.isin(['RYYVLZVUVIJVGH', 'LPHGQDQBBGAPDZ'])]   # caffeine, isocaffeine
```