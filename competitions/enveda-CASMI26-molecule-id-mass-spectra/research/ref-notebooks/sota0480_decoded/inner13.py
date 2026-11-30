*Table 2. Caffeine and isocaffeine, two C8H10N4O2 isomers of the pool, with their documentation prior and version-5
source annotations. A flag of 1 marks a deposited substance record, not a verified spectrum; both isomers carry the
spectral-library flag, so the example shows the schema rather than a separation.*

The new columns were evaluated on the panel of Section 3 with the prior alone and no spectral model: the candidates of each molecule were the PubChem structures with exactly the answer's formula, ordered by
`pop + w · signal` for the fixed weights w = 0.10, 0.25 and 0.50. Repeated scored identities count once, with their
best score; tied scores count with their expected reciprocal rank; pool structures are included. Among the 246 molecules whose answer is among these
candidates, 89.8% of the answers carry a spectral-library depositor, against an average of 2.2% of the competing
candidates per molecule; for metabolite and pathway depositors the figures are 86.6% and 1.9%. MRR@25 averages over
all 250 molecules, with zero for the four answers that are missing. Because well-documented compounds already score
high on `pop`, the changes are small (Table 3): at w = 0.50 the spectral-library flag raises MRR@25 from 0.8034 to
0.8086, at w = 0.10 it lowers it by 0.0014. The pipeline uses the flag at w = 0.50, the best of the three weights on this
panel, so the panel gain is an in-sample figure. In ranking code, version 3 of this notebook differs from version 52 of
the main notebook only by this bonus, so their public scores (Section 6) compare the pipeline with and without it.