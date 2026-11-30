# 0.464 baseline — candidate-specific PubChem promotion experiment

Only rank-1 PubChem promotion changes: the current post-simulator leader must qualify using its own stored combined score S, popularity prior and raw fingerprint margin against the pool. Evidence is keyed by the retrieval score key and retains the selected SMILES representative. Thresholds remain S > 6 with pop >= 5, OR raw margin > 150. The no-pool-score convention remains 1e9.

Interleaving slots still use the original channel-level margin. Top-25 retention, spectrum/adduct handling, model weights, simulator policies, final fusion and Engine 2 rank-2 placement are unchanged. No new datasets or packages are required; use the same dataset versions and GPU settings as the source notebook, Internet off. Run all cells in order in a fresh Kaggle session and submit `submission.csv`.

The source notebook's visible-placeholder 12-molecule smoke switch is preserved. Hidden scoring runs process the full hidden test. This is submission inference, not a validation/training notebook. `pubchem_promotion_audit.csv` records old/new promotion decisions for eligible rows before final fusion; it does not measure accuracy or final-ranking changes. Existing E004/control outputs are internal fusion controls after this experiment's promotion and are NOT untouched 0.464 predictions.

Local checks: notebook/code syntax and synthetic candidate reorder/gate tests. Full Kaggle GPU inference has not been executed locally. LB improvement is unverified. Original source and attribution follow below.

Source SHA256: `88433de4bf8ea8ac187a662f28ab4455fdd1fdff905db092f2fff4c3dbdec9e5`
