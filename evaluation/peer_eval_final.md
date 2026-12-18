# Peer-similarity evaluation

## sample  (threshold 0.75, template fraction 0.45)
- documents 18, scored pairs 105, true pairs 4
- TP 4  FP 0  FN 0  precision 1.00  recall 1.00  F1 1.00
- AUC 1.000; lowest true pair 0.81, highest innocent pair 0.67, gap +0.14
- recall by type: exact_copy 1/1, cross_modal 2/2, paraphrase 1/1

## dev  (threshold 0.75, template fraction 0.45)
- documents 39, scored pairs 741, true pairs 17
- TP 16  FP 0  FN 1  precision 1.00  recall 0.94  F1 0.97
- AUC 0.999; lowest true pair 0.50, highest innocent pair 0.70, gap -0.20
- recall by type: exact_copy 3/3, partial_copy 2/3, paraphrase_mild 3/3, paraphrase_strong 3/3, cross_modal 5/5
- MISSED (partial_copy) sub_017.pdf ~ sub_028.pdf: 0.50

### HELD-OUT TEST (run once, after settings were frozen on sample+dev)

## test  (threshold 0.75, template fraction 0.45)
- documents 25, scored pairs 300, true pairs 11
- TP 11  FP 0  FN 0  precision 1.00  recall 1.00  F1 1.00
- AUC 1.000; lowest true pair 0.79, highest innocent pair 0.52, gap +0.28
- recall by type: exact_copy 2/2, partial_copy 2/2, paraphrase_mild 2/2, paraphrase_strong 2/2, cross_modal 3/3
