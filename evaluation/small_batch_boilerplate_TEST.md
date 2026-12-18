# Small-batch boilerplate experiment

70 random batches (sizes (5, 6, 8, 10, 12, 15, 18), 10 per size per corpus; corpora test; each batch holds >=1 true pair). Per variant: wrong links (FP) summed over batches, and true pairs kept (TP of all true pairs present). Threshold 0.75.

## All batches

| variant | batches | FP (wrong links) | TP kept | true pairs |
|---|---|---|---|---|
| A no filter | 70 | 740 | 182 | 182 |
| B lexical only (current) | 70 | 191 | 182 | 182 |
| C semantic frac=0.4 thr=0.85 | 70 | 52 | 182 | 182 |

## Tiny batches (size 5-6)

| variant | batches | FP (wrong links) | TP kept | true pairs |
|---|---|---|---|---|
| A no filter | 20 | 46 | 25 | 25 |
| B lexical only (current) | 20 | 46 | 25 | 25 |
| C semantic frac=0.4 thr=0.85 | 20 | 6 | 25 | 25 |

## Medium batches (size 8-12)

| variant | batches | FP (wrong links) | TP kept | true pairs |
|---|---|---|---|---|
| A no filter | 30 | 211 | 61 | 61 |
| B lexical only (current) | 30 | 81 | 61 | 61 |
| C semantic frac=0.4 thr=0.85 | 30 | 26 | 61 | 61 |

## Larger small batches (size 15-18)

| variant | batches | FP (wrong links) | TP kept | true pairs |
|---|---|---|---|---|
| A no filter | 20 | 483 | 96 | 96 |
| B lexical only (current) | 20 | 64 | 96 | 96 |
| C semantic frac=0.4 thr=0.85 | 20 | 20 | 96 | 96 |

## Prompt in < 70% of written docs

| variant | batches | FP (wrong links) | TP kept | true pairs |
|---|---|---|---|---|
| A no filter | 64 | 691 | 171 | 171 |
| B lexical only (current) | 64 | 162 | 171 | 171 |
| C semantic frac=0.4 thr=0.85 | 64 | 52 | 171 | 171 |

## Prompt in >= 70% of written docs

| variant | batches | FP (wrong links) | TP kept | true pairs |
|---|---|---|---|---|
| A no filter | 6 | 49 | 11 | 11 |
| B lexical only (current) | 6 | 29 | 11 | 11 |
| C semantic frac=0.4 thr=0.85 | 6 | 0 | 11 | 11 |
