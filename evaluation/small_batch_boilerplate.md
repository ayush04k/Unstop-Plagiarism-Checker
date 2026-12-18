# Small-batch boilerplate experiment

210 random batches (sizes (5, 6, 8, 10, 12, 15, 18), 10 per size per corpus; corpora sample, dev, dev2; each batch holds >=1 true pair). Per variant: wrong links (FP) summed over batches, and true pairs kept (TP of all true pairs present). Threshold 0.75.

## All batches

| variant | batches | FP (wrong links) | TP kept | true pairs |
|---|---|---|---|---|
| A no filter | 210 | 3928 | 512 | 530 |
| B lexical only (current) | 210 | 581 | 506 | 530 |
| C semantic frac=0.4 thr=0.8 | 210 | 42 | 504 | 530 |
| C semantic frac=0.4 thr=0.85 | 210 | 42 | 504 | 530 |
| C semantic frac=0.4 thr=0.9 | 210 | 88 | 504 | 530 |
| C semantic frac=0.5 thr=0.8 | 210 | 101 | 504 | 530 |
| C semantic frac=0.5 thr=0.85 | 210 | 101 | 504 | 530 |
| C semantic frac=0.5 thr=0.9 | 210 | 182 | 504 | 530 |
| C semantic frac=0.6 thr=0.8 | 210 | 139 | 504 | 530 |
| C semantic frac=0.6 thr=0.85 | 210 | 139 | 504 | 530 |
| C semantic frac=0.6 thr=0.9 | 210 | 256 | 504 | 530 |

## Tiny batches (size 5-6)

| variant | batches | FP (wrong links) | TP kept | true pairs |
|---|---|---|---|---|
| A no filter | 60 | 222 | 78 | 79 |
| B lexical only (current) | 60 | 222 | 78 | 79 |
| C semantic frac=0.4 thr=0.8 | 60 | 11 | 77 | 79 |
| C semantic frac=0.4 thr=0.85 | 60 | 11 | 77 | 79 |
| C semantic frac=0.4 thr=0.9 | 60 | 31 | 77 | 79 |
| C semantic frac=0.5 thr=0.8 | 60 | 11 | 77 | 79 |
| C semantic frac=0.5 thr=0.85 | 60 | 11 | 77 | 79 |
| C semantic frac=0.5 thr=0.9 | 60 | 31 | 77 | 79 |
| C semantic frac=0.6 thr=0.8 | 60 | 14 | 77 | 79 |
| C semantic frac=0.6 thr=0.85 | 60 | 14 | 77 | 79 |
| C semantic frac=0.6 thr=0.9 | 60 | 39 | 77 | 79 |

## Medium batches (size 8-12)

| variant | batches | FP (wrong links) | TP kept | true pairs |
|---|---|---|---|---|
| A no filter | 90 | 1390 | 188 | 197 |
| B lexical only (current) | 90 | 299 | 184 | 197 |
| C semantic frac=0.4 thr=0.8 | 90 | 7 | 183 | 197 |
| C semantic frac=0.4 thr=0.85 | 90 | 7 | 183 | 197 |
| C semantic frac=0.4 thr=0.9 | 90 | 33 | 183 | 197 |
| C semantic frac=0.5 thr=0.8 | 90 | 30 | 183 | 197 |
| C semantic frac=0.5 thr=0.85 | 90 | 30 | 183 | 197 |
| C semantic frac=0.5 thr=0.9 | 90 | 91 | 183 | 197 |
| C semantic frac=0.6 thr=0.8 | 90 | 65 | 183 | 197 |
| C semantic frac=0.6 thr=0.85 | 90 | 65 | 183 | 197 |
| C semantic frac=0.6 thr=0.9 | 90 | 157 | 183 | 197 |

## Larger small batches (size 15-18)

| variant | batches | FP (wrong links) | TP kept | true pairs |
|---|---|---|---|---|
| A no filter | 60 | 2316 | 246 | 254 |
| B lexical only (current) | 60 | 60 | 244 | 254 |
| C semantic frac=0.4 thr=0.8 | 60 | 24 | 244 | 254 |
| C semantic frac=0.4 thr=0.85 | 60 | 24 | 244 | 254 |
| C semantic frac=0.4 thr=0.9 | 60 | 24 | 244 | 254 |
| C semantic frac=0.5 thr=0.8 | 60 | 60 | 244 | 254 |
| C semantic frac=0.5 thr=0.85 | 60 | 60 | 244 | 254 |
| C semantic frac=0.5 thr=0.9 | 60 | 60 | 244 | 254 |
| C semantic frac=0.6 thr=0.8 | 60 | 60 | 244 | 254 |
| C semantic frac=0.6 thr=0.85 | 60 | 60 | 244 | 254 |
| C semantic frac=0.6 thr=0.9 | 60 | 60 | 244 | 254 |

## Prompt in < 70% of written docs

| variant | batches | FP (wrong links) | TP kept | true pairs |
|---|---|---|---|---|
| A no filter | 115 | 1185 | 304 | 321 |
| B lexical only (current) | 115 | 187 | 304 | 321 |
| C semantic frac=0.4 thr=0.8 | 115 | 42 | 304 | 321 |
| C semantic frac=0.4 thr=0.85 | 115 | 42 | 304 | 321 |
| C semantic frac=0.4 thr=0.9 | 115 | 65 | 304 | 321 |
| C semantic frac=0.5 thr=0.8 | 115 | 101 | 304 | 321 |
| C semantic frac=0.5 thr=0.85 | 115 | 101 | 304 | 321 |
| C semantic frac=0.5 thr=0.9 | 115 | 126 | 304 | 321 |
| C semantic frac=0.6 thr=0.8 | 115 | 139 | 304 | 321 |
| C semantic frac=0.6 thr=0.85 | 115 | 139 | 304 | 321 |
| C semantic frac=0.6 thr=0.9 | 115 | 147 | 304 | 321 |

## Prompt in >= 70% of written docs

| variant | batches | FP (wrong links) | TP kept | true pairs |
|---|---|---|---|---|
| A no filter | 95 | 2743 | 208 | 209 |
| B lexical only (current) | 95 | 394 | 202 | 209 |
| C semantic frac=0.4 thr=0.8 | 95 | 0 | 200 | 209 |
| C semantic frac=0.4 thr=0.85 | 95 | 0 | 200 | 209 |
| C semantic frac=0.4 thr=0.9 | 95 | 23 | 200 | 209 |
| C semantic frac=0.5 thr=0.8 | 95 | 0 | 200 | 209 |
| C semantic frac=0.5 thr=0.85 | 95 | 0 | 200 | 209 |
| C semantic frac=0.5 thr=0.9 | 95 | 56 | 200 | 209 |
| C semantic frac=0.6 thr=0.8 | 95 | 0 | 200 | 209 |
| C semantic frac=0.6 thr=0.85 | 95 | 0 | 200 | 209 |
| C semantic frac=0.6 thr=0.9 | 95 | 109 | 200 | 209 |
