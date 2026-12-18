| corpus | docs | doc pairs scored | TP | FP | FN | TN | precision | recall | F1 | AUC | score gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sample (tuning) | 18 | 105 | 4 | 0 | 0 | 101 | 1.00 | 1.00 | 1.00 | 1.000 | +0.14 |
| dev (tuning) | 39 | 741 | 16 | 0 | 1 | 724 | 1.00 | 0.94 | 0.97 | 0.999 | -0.20 |
| dev2 (tuning) | 25 | 300 | 10 | 0 | 1 | 289 | 1.00 | 0.91 | 0.95 | 1.000 | +0.05 |
| test (held-out test) | 25 | 300 | 11 | 0 | 0 | 289 | 1.00 | 1.00 | 1.00 | 1.000 | +0.28 |
| **all four pooled** | | 1446 | 41 | 0 | 2 | 1403 | 1.00 | 0.95 | 0.98 | | |

- **sample**: recall by type exact_copy 1/1, cross_modal 2/2, paraphrase 1/1
- **dev**: recall by type exact_copy 3/3, partial_copy 2/3, paraphrase_mild 3/3, paraphrase_strong 3/3, cross_modal 5/5; MISSED partial_copy sub_017.pdf~sub_028.pdf at 0.50
- **dev2**: recall by type exact_copy 2/2, partial_copy 2/2, paraphrase_mild 2/2, paraphrase_strong 2/2, cross_modal 2/3; MISSED cross_modal sub_006.docx~sub_023.mp4 at 0.75
- **test**: recall by type exact_copy 2/2, partial_copy 2/2, paraphrase_mild 2/2, paraphrase_strong 2/2, cross_modal 3/3
