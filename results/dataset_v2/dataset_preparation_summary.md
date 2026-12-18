# Dataset V2 preparation summary

Dataset V2 preserves all original training, validation, and test assignments. It adds 871 supplemental images to training only; no supplemental image enters validation or test. Eleven same-class exact-duplicate entries were excluded deterministically. The retained supplemental candidates had no exact SHA-256 matches against the original dataset or the locked 120-image external evaluation set.

| Split | Original | Supplemental | Total |
|---|---:|---:|---:|
| Training | 1,768 | 871 | 2,639 |
| Validation | 379 | 0 | 379 |
| Test | 380 | 0 | 380 |

Supplemental additions by class: cardboard 429, glass 47, metal 90, paper 96, plastic 209, trash 0. The resulting training counts are cardboard 711, glass 397, metal 377, paper 512, plastic 546, and trash 96. The training max-to-min class-count ratio increased from 4.33 to 7.41.

Supplemental labels are provisional. Dataset-level CC BY 4.0 is declared for the Recyclable Waste Image Dataset v1, but individual image rights and photographer notices have not been independently verified. See [data and licensing notes](../../docs/data_and_licensing.md).
