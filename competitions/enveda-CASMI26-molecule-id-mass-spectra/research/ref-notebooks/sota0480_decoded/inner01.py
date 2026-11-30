# CASMI 26: The Data Behind Spectra to Structures

### What the competition provides and what a ranked answer needs

CASMI (Critical Assessment of Small Molecule Identification) 2026 asks for the structure of an unknown molecule from its
tandem mass spectra (MS/MS). A spectrum lists the mass-to-charge ratios and intensities of the fragments into which the
ionised molecule breaks; one molecule can have several spectra. The answer for each molecule is one ordered list of up
to 25 candidate structures written as SMILES, a line notation for chemical structures. The score, MRR@25, averages over molecules the reciprocal rank of the
first correct structure (1 at rank 1, 0.5 at rank 2, 0 when it is missing from the 25). A structure counts as correct
when the first 14 characters of its InChIKey, the connectivity block that ignores stereochemistry, equal those of the
answer after the scorer's RDKit 2026.03.3 tautomer standardisation.

**The competition files.** In `train.parquet` a row is one labelled spectrum: the peak arrays `ms2_mzs` and
`ms2_normalized_intensities`, the precursor m/z, the ion form (`adduct`), polarity, instrument and collision energy, the
answer as `normalized_smiles`, `inchikey`, `inchikey14` and `molecular_formula`, and the source collection
`ingest_lib`. `test.parquet` holds unlabelled spectra with the same measurement fields, grouped by `molecule_id`; the
released file is a format example drawn from the training spectra, and the leaderboard rerun replaces it with hidden
spectra measured on timsTOF instruments, of molecules between 157 and 1,159 Da with 1 to 16 spectra each.
`sample_submission.csv` fixes the rows and the format `molecule_id,smiles`, with up to 25 SMILES separated by
semicolons. The table below gives the size of the mounted files.

**Beyond the spectra.** A ranked answer also needs candidate structures, models trained on the labelled spectra,
evidence on how well each candidate is documented, and labelled material for development. The pipeline of
[CASMI 26: From Spectra to Structures](https://www.kaggle.com/code/dmitriigluzdov/casmi-26-from-spectra-to-structures) takes them from public sources:

| Data | Origin | Use | Section |
|---|---|---|---|
| candidate pool, 710,701 structures | training structures and COCONUT, an open natural-product collection | main engine | 1 |
| fingerprint models, rankers, ICEBERG and GLACIER | public competition notebooks; ms-pred | scoring and final reordering | 1 |
| COCONUT, ChEBI, LIPID MAPS and PubChemLite candidates | the four catalogues | second engine | 1 |
| PubChem tier, 105,875,489 structures, with documentation counts | PubChem | PubChem channel and documentation prior | 2 |
| fingerprint model trained without the panel molecules (fold-safe FPNet) | the author's training run | PubChem channel | 3 |
| 250 labelled natural products with cached candidates | the training library `enveda-np-examples` | development measurements | 3 |
| 153,964 natural products with classes and organisms | LOTUS (natural products linked to organisms and literature) and NPAtlas (microbial natural products) | description of the target chemistry; literature prior | 4 |

The text uses the following terms.

| Term | Meaning in this notebook |
|---|---|
| candidate | a structure proposed as the answer for one molecule |
| natural product | a compound made by a living organism |
| pool | 710,701 stored candidate rows (training structures and COCONUT, an open natural-product collection), searched first |
| PubChem tier | 105,875,489 stored PubChem rows sorted by mass, searched for candidates outside the pool |
| neutral mass, ppm | the mass of the uncharged molecule inferred from the measured ion, in daltons (Da); 10 parts per million (ppm) of 300 Da is ±0.003 Da |
| fingerprint, FPNet | a binary vector of substructure features; FPNet models predict it from the spectra |
| ranker | a gradient-boosted model that orders candidates from their features |
| engine, channel | a candidate-search and scoring branch of the pipeline |
| ICEBERG, GLACIER | forward models that simulate the spectrum of a candidate for comparison with the measured one |
| `pop` | the documentation prior, `ln(1 + PubChem substance records) + ln(1 + PubMed articles)` (Section 2) |
| panel | the 250 labelled natural products of Section 3, used for development measurements |
| stored key (`ik14`, `inchikey14`) | the InChIKey connectivity block as stored by a source |
| scorer key (`scorer_key`) | the same block recomputed after the scorer's standardisation; it can differ from the stored key, so the two are not interchangeable join columns |

Sections 1–4 describe these data and the public datasets that hold them, with tables read from the mounted files and
the code that loads them; Section 5 runs the complete pipeline on the competition test file. Version 13 of this notebook
scored **0.456** on the public leaderboard; Section 6 lists every version with its score, the sources and the
licences. The method description and its version history are in the [main notebook](https://www.kaggle.com/code/dmitriigluzdov/casmi-26-from-spectra-to-structures).