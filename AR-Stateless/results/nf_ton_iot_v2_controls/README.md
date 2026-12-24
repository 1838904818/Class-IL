# NF-ToN-IoT-v2: AR-Stateless versus its controls

NF-ToN-IoT-v2 was never used in the design, screening or confirmation of AR-Stateless.

**Data.** 87.7% of the official TEST rows duplicate a TRAIN row, so the dataset was rebuilt with
the UNSW-NB15 rule: merge, group identical raw tuples (16.94 M raw rows to 2.48 M groups, no
conflicting labels), keep one row per group, stratified 80/20 split with seed 42. TRAIN has
1,982,355 rows and TEST 495,589; ten classes in five tasks. Backdoor has only 27 TEST rows.
Two byte-rate fields contain finite values far beyond the float32 range; such values are treated
like infinite rates (imputed with the TRAIN median). No such value occurs in the raw inputs of the
other four datasets, so their published arrays are unchanged.

**Registered test:** AR-Stateless > R3-L, final BAcc at the 1% FPR target, one-sided paired t, seeds 10–14.

| 1% target | Final BAcc | Incremental BAcc | Forgetting | Measured TEST FPR |
|---|---|---|---|---|
| AR-Stateless | 56.1 ± 0.5 | 62.7 | 26.0 | 1.04% |
| R3-H | 55.9 ± 0.7 | 61.9 | 26.8 | 1.04% |
| R3-L | 36.7 ± 0.9 | 42.9 | 3.5 | 1.01% |

AR-Stateless is ahead of R3-L on every seed (+19.4 points, p = 3.5e-7, exact sign-flip 1/32): **passed**.
The comparison with the four published methods on this dataset is running.

One file per run with every stage's default and calibrated (1/2/5%) confusion matrices.
Provenance strings were removed; numbers are unchanged.
