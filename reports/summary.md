# Batch summary

18 files: 15 assessed, 3 not assessed (corrupted / empty / silent / unsupported). Risk: 8 high, 0 medium, 7 low.
Match threshold (cosine): 0.75. Peer % describes each row's own document, so a pair can show different percentages.

| Document | Risk | Level | Peer % | External % | AI prob. | Status |
|---|---|---|---|---|---|---|
| case_alpha.pdf | 100.0 | high | 100.0 | 0.0 | 0.00 | ok |
| case_alpha_copy.pdf | 100.0 | high | 100.0 | 0.0 | 0.00 | ok |
| pitch_crossmodal.mp4 | 100.0 | high | 100.0 | 0.0 | 0.00 | ok |
| pitch_wiki_readaloud.mp4 | 100.0 | high | 0.0 | 100.0 | 0.13 | ok |
| urban_agri_reworded.docx | 100.0 | high | 100.0 | 0.0 | 0.00 | ok |
| urban_agri_source.docx | 77.8 | high | 77.8 | 0.0 | 0.00 | ok |
| wiki_copy_vertical_integration.pdf | 75.2 | high | 0.0 | 75.2 | 0.00 | ok |
| wiki_paraphrase_lean.docx | 66.2 | high | 0.0 | 66.2 | 0.00 | ok |
| case_ai_generated.docx | 8.7 | low | 0.0 | 0.0 | 0.12 | ok |
| case_beta.pdf | 0.0 | low | 0.0 | 0.0 | 0.00 | ok |
| case_delta.pdf | 0.0 | low | 0.0 | 0.0 | 0.00 | ok |
| case_epsilon.docx | 0.0 | low | 0.0 | 0.0 | 0.00 | ok |
| case_gamma.pdf | 0.0 | low | 0.0 | 0.0 | 0.00 | ok |
| case_zeta.docx | 0.0 | low | 0.0 | 0.0 | 0.00 | ok |
| pitch_original.mp4 | 0.0 | low | 0.0 | 0.0 | 0.00 | ok |
| corrupt_not_a_docx.docx | n/a | not_assessed | n/a | n/a | n/a | failed |
| empty_zero_byte.pdf | n/a | not_assessed | n/a | n/a | n/a | failed |
| pitch_silent.mp4 | n/a | not_assessed | n/a | n/a | n/a | skipped |

## Matched document pairs (best chunk score)

- case_alpha.pdf ↔ case_alpha_copy.pdf: 1.00
- case_alpha.pdf ↔ pitch_crossmodal.mp4: 0.96
- case_alpha_copy.pdf ↔ pitch_crossmodal.mp4: 0.96
- urban_agri_reworded.docx ↔ urban_agri_source.docx: 0.81

## Pairwise matrix (blank = below threshold)

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1. case_ai_generated.docx |  | · | · | · | · | · | · | · | · | · | · | · | · | · | · |
| 2. case_alpha.pdf | · |  | 1.00 | · | · | · | · | · | 0.96 | · | · | · | · | · | · |
| 3. case_alpha_copy.pdf | · | 1.00 |  | · | · | · | · | · | 0.96 | · | · | · | · | · | · |
| 4. case_beta.pdf | · | · | · |  | · | · | · | · | · | · | · | · | · | · | · |
| 5. case_delta.pdf | · | · | · | · |  | · | · | · | · | · | · | · | · | · | · |
| 6. case_epsilon.docx | · | · | · | · | · |  | · | · | · | · | · | · | · | · | · |
| 7. case_gamma.pdf | · | · | · | · | · | · |  | · | · | · | · | · | · | · | · |
| 8. case_zeta.docx | · | · | · | · | · | · | · |  | · | · | · | · | · | · | · |
| 9. pitch_crossmodal.mp4 | · | 0.96 | 0.96 | · | · | · | · | · |  | · | · | · | · | · | · |
| 10. pitch_original.mp4 | · | · | · | · | · | · | · | · | · |  | · | · | · | · | · |
| 11. pitch_wiki_readaloud.mp4 | · | · | · | · | · | · | · | · | · | · |  | · | · | · | · |
| 12. urban_agri_reworded.docx | · | · | · | · | · | · | · | · | · | · | · |  | 0.81 | · | · |
| 13. urban_agri_source.docx | · | · | · | · | · | · | · | · | · | · | · | 0.81 |  | · | · |
| 14. wiki_copy_vertical_integration.pdf | · | · | · | · | · | · | · | · | · | · | · | · | · |  | · |
| 15. wiki_paraphrase_lean.docx | · | · | · | · | · | · | · | · | · | · | · | · | · | · |  |

## Processing events

| Severity | Count |
|---|---|
| expected | 3 |
