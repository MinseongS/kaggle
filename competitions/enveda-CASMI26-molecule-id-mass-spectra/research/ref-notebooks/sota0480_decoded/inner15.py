*Table 3. Fixed-weight additions to the documentation prior (`pop + w · signal`) on the exact-formula PubChem
candidates of the 250 panel molecules: shares of flagged answers and competing candidates in percent, changes of MRR@25
in absolute units. Seven of the thirteen signals are shown; `BENCHMARK_SOURCES.csv` holds all of them and
`BENCHMARK_METHOD.json` the protocol. The panel favours familiar natural products and is not the hidden test.*

## 3. Natural-product panel benchmark

The hidden test comes from biological extracts. The training library `enveda-np-examples` is the closest labelled
material: 250 natural products with 1,184 spectra in the competition training file, measured on timsTOF.
[Natural-Product Panel Benchmark](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-panel-benchmark) stores for these molecules every candidate considered by the public v4
pipeline, an earlier pipeline without the second engine and the forward-model reordering, and the scores it assigns in
three simulated situations: the molecule's spectra of this library hidden from the reference library
(`reference_in_other_libraries`), every reference spectrum of the molecule hidden (`structure_in_pool_no_reference`),
and the structure also removed from the candidate pool (`structure_removed_from_pool`). A change to a prior, a merge
rule or a ranker can then be replayed in seconds without a GPU. The dataset holds no spectra. It also holds
identity-disjoint validation folds for the whole training file: `fold_identity` keeps all spectra of structures that
share a scorer or stored key in one fold, and `fold_scaffold` also keeps structures with the same Bemis–Murcko scaffold (the ring-and-linker
framework) in one fold, acyclic structures forming their own groups.

The panel measured the effect that motivated the documentation prior. With the answer removed from the pool, the PubChem
channel ordered its 10-ppm window by fingerprint score alone at MRR@25 0.512 with a 5,000-row shortlist; adding
`0.25 · pop` raised it to 0.951 at the same depth (246 of the 250 answers lie in the window; the variants of this
measurement are in `results_pubchem_channel.json`). This 0.951 combines the fingerprint score with the prior in the
5,000-row shortlist replay with its pool-exclusion rule, whereas the 0.8034 of Table 3 uses the prior alone on
exact-formula candidates.

These are development measurements with known limits. The full1 fingerprint model was trained on all folds, the panel
included; the training code of the FPNet A+B models excludes this library by default, but the exact training rosters
of the public checkpoints are not published, and the rankers and their feature resources may have seen these
molecules. 249 of the 250 answers are in COCONUT, so a documentation prior looks better here than it will for rarely
studied compounds. The removed-from-pool situation lets the analogue generator rebuild a known structure from close
relatives, and the thresholds of the pipeline were chosen on these molecules. Table 4 lists the size of the panel, its files and cached results. The panel's
`replay_public_priors.py` recomputes the prior-only table from the panel dataset alone, without a GPU.

[CASMI26 Fold-Safe FPNet](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet) holds a training loop for FPNet and a checkpoint trained without identity fold 0 and
without the 250 panel molecules, so the panel can measure it honestly. Since version 12 the PubChem channel adds it to
FPNet A+B as `z_AB + 0.5 · z_fold0`, which keeps the raw-score units of the merge thresholds; on the panel's PubChem
replay this raised MRR@25 from 0.9616 to 0.9647 (paired 95% interval 0 to +0.009; two molecules improved, none worse).
Table 4 also shows the checkpoint's split audit (`SPLIT_AUDIT.json`), its input description
(`MODEL_INPUTS.json`) and the cached shortlist replay (`PANEL_REPLAY_PUBLIC.json`) from that dataset.

```python
PANEL = dataset_dir('casmi26-natural-product-panel-benchmark', 'panel.parquet')
panel = pd.read_parquet(PANEL / 'panel.parquet')                    # one row per molecule
cand = pd.read_parquet(PANEL / 'pubchem_candidates.parquet')        # one row per PubChem candidate, key `molecule`
```