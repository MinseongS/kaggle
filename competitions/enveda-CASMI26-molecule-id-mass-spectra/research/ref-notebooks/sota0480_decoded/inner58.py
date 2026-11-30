## 6. Versions, sources and licences

| Version | Content | Public MRR@25 |
|---|---|---:|
| 1 | Pipeline of the main notebook (its version 51 method) | 0.450 |
| 2 | Documentation of the data; pipeline code unchanged | — |
| 3 | Pipeline of main notebook version 52 (public MRR@25 0.451) with the spectral-library bonus of Section 2 | 0.451 |
| 4 | Revised text: terms, files and loading code, benchmark limits, licences and credits; formatted tables; pipeline code unchanged | — |
| 5 | Natural-product bonus in the PubChem channel (Section 2) | 0.451 |
| 7 | PubChemLite candidates in the second engine (Section 5) | 0.448 |
| 8 | LOTUS literature prior in the PubChem channel (Sections 2 and 4) | 0.448 |
| 9 | Second-engine trees at depth 6 instead of 7, as in the public PubChemLite notebooks (Section 5) | 0.455 |
| 10 | PubChem-channel prior weight 0.15 instead of 0.25 (Section 2) | 0.455 |
| 12 | Fold-safe FPNet added to the PubChem channel (Section 3) | 0.455 |
| 13 | GLACIER proxies for molecules without an [M+H]+ spectrum (Section 5) | **0.456** |
| 14 | PubChem synonym counts in the PubChem-channel prior (Section 2) | 0.456 |
| 15 | PubChem supplements in the PubChem channel (Section 2); public external reference spectra (Section 4) | 0.456 |
| 16 | GLACIER proxies kept where ICEBERG scores exist; joint ICEBERG and GLACIER re-ordering of proxy-covered lists (Section 5) | — |

| Dataset | Licence | Terms of the parts |
|---|---|---|
| [Public Models and Candidate Sets](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets) | CC BY-NC-SA 4.0 | Dataset-level licence; each copied folder keeps its source licence and notices (`ATTRIBUTION.md`), and competition- and COCONUT-derived files remain non-commercial with attribution. |
| [PubChem Popularity Prior](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior) | Other | PubChem data courtesy of the U.S. National Library of Medicine, reused under the NCBI data-use policy; contributed content keeps its source-specific terms; LOTUS membership CC0, NPAtlas CC BY-NC 4.0. |
| [Natural-Product Panel Benchmark](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-panel-benchmark) | Other | Identifiers, masses and scores derive from the competition training file and follow the competition data terms; no spectra are included. |
| [CASMI26 Fold-Safe FPNet](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet) | Other | The checkpoint derives from the competition training file and follows the competition data terms (non-commercial, with attribution); the training and evaluation scripts are Apache 2.0. |
| [Natural Product Knowledge Table](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-knowledge-table) | Other | LOTUS 2026-04-13 (CC BY 4.0) and NPAtlas (CC BY-NC 4.0: non-commercial use, cited wherever the `npatlas_*` columns are used); PubChem counts. |

| Resource | Contribution |
|---|---|
| [CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra), [metric](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank) | Spectra, submission contract and scoring. |
| [canqiang E006](https://www.kaggle.com/code/canqiang/casmi26-e006-window-40-ice-fallback-true) | Complete inference base of the pipeline. |
| [Ahmed Berat Özer v4n](https://www.kaggle.com/code/ahmedberatozer/casmi26-v4n-inference), [v4m](https://www.kaggle.com/code/ahmedberatozer/casmi26-v4m-inference); [v4b models](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v4b-models), [v3 models](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v3-models), [FPNet full1](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-fpnet-full1), [v2 pool](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v2-pool), [PubChem tier](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-pubchem-tier) | Main-engine family, its code and rankers, the full1 and FPNet A+B fingerprint weights, the candidate pool and the structure-only PubChem index. |
| [Ahmed Berat Özer v7c](https://www.kaggle.com/code/ahmedberatozer/casmi26-v7c-e006-fraggap) | Fragment score where neither forward model has scores; its `frag_rescore.py` is attributed to [Huseyin Emre Aksoy](https://www.kaggle.com/huseyinemreaksoy) (Apache-2.0). |
| [Prvsiyan](https://www.kaggle.com/code/prvsiyan/analog-propagation-casmi-2026-baseline), [megayak](https://www.kaggle.com/code/megayak/casmi26-two-rankers-one-engine), [seyitkaangunes](https://www.kaggle.com/code/seyitkaangunes/casmi26-v4n-engine-fusion-union-lb-0-399) | Analogue propagation, two-ranker scoring and engine fusion. |
| [flexonafft, N1 challenger](https://www.kaggle.com/code/flexonafft/casmi26-closing-the-evidence-gap?scriptVersionId=360486019) | Proxy GLACIER scores kept for molecules with ICEBERG scores, and ICEBERG combined with proxy GLACIER in the final same-formula re-ordering (version 47). |
| [Ranker features](https://www.kaggle.com/datasets/prvsiyan/casmi26-ranker-features), [FP models](https://www.kaggle.com/datasets/prvsiyan/casmi26-fp-models-v2), [COCONUT candidates](https://www.kaggle.com/datasets/prvsiyan/coconut-casmi26-candidates), [ChEBI/LIPID MAPS](https://www.kaggle.com/datasets/prvsiyan/chebi-lipidmaps-casmi26) (prvsiyan); [simulated ranker rows](https://www.kaggle.com/datasets/megayak/casmi26-simulated-ranker-rows) (megayak) | Features, fingerprint weights, candidate catalogues and fitting rows of the second engine. |
| [wangpenghua v21](https://www.kaggle.com/code/wangpenghua/casmi26-v21-v4i-pop), [v29](https://www.kaggle.com/code/wangpenghua/casmi26-v29-fusion-pop-glmh) | Documentation prior and protonated-ion restriction for GLACIER. |
| [Obstacle V1.1](https://www.kaggle.com/code/obstacledeveloper/casmi26-v1-1-metric-audit-and-safe-tail), [Bob V18](https://www.kaggle.com/code/bobthebot369/enveda-casmi-2026-v18-sovereign-zenith), [flexonafft](https://www.kaggle.com/code/flexonafft/casmi26-public-baseline-adaptation-experiments), [samanyu1808](https://www.kaggle.com/code/samanyu1808/casmi26-iceberg-where-glacier-is-blind-lb-0-438) | Inherited ensemble, proposal promotion, identity audit and candidate filling; metric-identity fusion and ICEBERG fallback adopted by E006. |
| [antriksharya](https://www.kaggle.com/code/antriksharya/casmi26-lb-0-443-v7c-engine-2-rank-2-insert), [seyitkaangunes](https://www.kaggle.com/code/seyitkaangunes/casmi26-e006-pubchem-promo-rel-150-lb-0-446) | Rank-2 placement of the second engine's leading structure; promotion threshold Δ > 150. |
| [ghazarosbarseghyan91](https://www.kaggle.com/code/ghazarosbarseghyan91/enveda-v7c-e006-fraggap-evgen-v14seeds), building on [evgendvorkin, version 14](https://www.kaggle.com/code/evgendvorkin/enveda-casmi-2026) | Deeper trees (depth 7) for the second-engine rankers, used in versions 1–8. |
| [sergiomalv](https://www.kaggle.com/datasets/sergiomalv/casmi-chebi-lmsd-structures) | Standardised ChEBI and LIPID MAPS structures (CC BY 4.0). |
| [seyitkaangunes n1a](https://www.kaggle.com/code/seyitkaangunes/casmi26-e006-n1a-cc-by-chebi-lb-0-452) | GLACIER proxy spectra for molecules without an [M+H]+ spectrum (N1A), embedded with its self-checks. |
| [guhongbin v465](https://www.kaggle.com/code/guhongbin/casmi26-v465-v15-pop015) | PubChem-channel prior weight 0.15. |
| [MassBank](https://massbank.eu/), [MoNA](https://mona.fiehnlab.ucdavis.edu/), [GNPS](https://gnps.ucsd.edu/) | Public MS/MS reference spectra (CC BY 4.0 or CC0 1.0 per record), screened against the training file; in the knowledge table's `external_reference_spectra/`. |
| [guhongbin v447](https://www.kaggle.com/code/guhongbin/casmi26-v447-pubchemlite), [ahmedberatozer v14](https://www.kaggle.com/code/ahmedberatozer/casmi26-v14-pubchemlite) | PubChemLite candidates in the second engine of the E006 line (guhongbin); the block used here (ahmedberatozer). |
| [franciscoangulo](https://www.kaggle.com/datasets/franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints), [cosmicbe](https://www.kaggle.com/datasets/cosmicbe/casmi26-pubchemlite), [PubChemLite](https://doi.org/10.1186/s13321-021-00489-0) | PubChemLite CC0 candidate fingerprints (copied), the candidate set they derive from, and PubChemLite itself (Schymanski et al., 2021). |
| [ICEBERG](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-iceberg), [GLACIER](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-glacier) packages; [ms-pred](https://github.com/coleygroup/ms-pred) (Coley group), [ICEBERG paper](https://doi.org/10.1021/acs.analchem.3c04654) | Forward spectrum prediction: models by the ms-pred authors, packaged for Kaggle by Ahmed Berat Özer. |
| [hengck23 DreaMS resource](https://www.kaggle.com/datasets/hengck23/hengck23-dreams-enveda-casmi26), [DreaMS paper](https://www.nature.com/articles/s41587-025-02663-3) | Mass-based candidate filling; the DreaMS spectral representation by its paper's authors. |
| [Metric RDKit wheel](https://www.kaggle.com/datasets/metric/rdkit-2026-3-3-wheel), [simulator wheels](https://www.kaggle.com/datasets/eveliaveldrine/rdkit-wheels) | Molecular normalisation and the simulator environment (RDKit by its developers). |
| [PubChem](https://pubchem.ncbi.nlm.nih.gov/docs/downloads) (Kim et al., [NAR 2025](https://doi.org/10.1093/nar/gkae1059)), [LOTUS](https://doi.org/10.7554/eLife.70780), [NPAtlas](https://doi.org/10.1093/nar/gkab941), [COCONUT](https://coconut.naturalproducts.net/), [ChEBI](https://www.ebi.ac.uk/chebi/), [LIPID MAPS](https://www.lipidmaps.org/) | Primary chemical and natural-product sources. |
| [MetFrag](https://doi.org/10.1186/s13321-016-0115-9), [NPClassifier](https://doi.org/10.1021/acs.jnatprod.1c00399) | Methods behind the fragment score and the class annotations. |

Scores quoted in the titles of linked notebooks are those notebooks' own public scores.