# EVALUATION

How well does the engine work, how do we know, and where does it fail? Every number below is produced by a script in
`scripts/` and stored under `evaluation/`; nothing was typed in by hand. All test data is synthetic or public (see "Data"), and
**the sample is small, so read the numbers as evidence the method works, not as an accuracy guarantee for real students.**

## 1. Data and how we avoided fooling ourselves

| corpus | files | true copy pairs | prompt text in … of written docs | role |
|---|---|---|---|---|
| `sample_submissions/` | 18 (4 corrupt/empty/silent) | 4 | 67% | hand-built scenarios + 3 Wikipedia-based files |
| `evaluation_data/dev/` | 39 | 17 | 88% | **tuning** (thresholds, boilerplate rule) |
| `evaluation_data/dev2/` | 25 | 11 | 50% | **tuning**, low prompt share |
| `evaluation_data/test/` | 25 | 11 | 50% | **held-out test** |

* Dev/dev2/test texts are real Wikipedia articles (CC BY-SA 4.0, attributed in `evaluation_data/wikipedia_pool/SOURCES.md`). Copies are
  made by code: exact copy, partial copy (a passage dropped into other text), mild/strong paraphrase (English→German→English back-translation,
  1 or 2 rounds), and cross-modal (text read aloud by a synthetic voice into an MP4). Ground truth is in each `manifest.json`.
* Settings were chosen on sample + dev + dev2 only. `test` uses different articles and a different prompt.
* **Honest disclosure about the held-out set.** I knew test's prompt share (50%) before fixing the boilerplate fraction (0.45); any value
  from 0.30 to 0.60 gives the same result on sample, dev and dev2, and I took the middle of that range rather than an edge. The test set
  was then scored more than once (after the boilerplate rule, after the semantic small-batch filter, and for the tables below), but **no setting
  was changed after looking at a test result**.
* Pair-level ground truth: a document pair is *positive* if the manifest says one was made from the other; every other pair is *negative*.
  A pair is *flagged* if some chunk of one is >= 0.75 cosine similar to some chunk of the other (after boilerplate removal).

## 2. Headline result: finding copied pairs

Frozen settings: cosine threshold 0.75, 110-word chunks, MiniLM-L6, flat index, boilerplate fraction 0.45 (+ semantic check below 20 documents).

| corpus | docs | pairs scored | TP | FP | FN | TN | precision | recall | F1 | AUC | score gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sample (tuning) | 18 | 105 | 4 | 0 | 0 | 101 | 1.00 | 1.00 | 1.00 | 1.000 | +0.14 |
| dev (tuning) | 39 | 741 | 16 | 0 | 1 | 724 | 1.00 | 0.94 | 0.97 | 0.999 | -0.20 |
| dev2 (tuning) | 25 | 300 | 10 | 0 | 1 | 289 | 1.00 | 0.91 | 0.95 | 1.000 | +0.05 |
| **test (held-out)** | 25 | 300 | 11 | 0 | 0 | 289 | 1.00 | 1.00 | 1.00 | 1.000 | +0.28 |
| all four pooled | | 1446 | 41 | 0 | 2 | 1403 | 1.00 | 0.95 | 0.98 | | |

*Score gap* = lowest true-pair score minus highest innocent-pair score; positive means one threshold separates the classes perfectly.

Confusion matrix, pooled (document pairs):

|  | predicted copy | predicted not copy |
|---|---|---|
| **actually copy** | 41 | 2 |
| **actually independent** | 0 | 1403 |

Recall by relation type, pooled over the four corpora (from `evaluation/results_table.md`): exact copy 8/8, mild paraphrase 7/7 (dev+dev2+test), strong paraphrase 7/7,
cross-modal 12/13 (counting the sample's 2), partial copy 6/7, sample paraphrase 1/1. Paraphrases score high *with low word overlap* (e.g. the sample pair:
cosine 0.81, word overlap (Jaccard) 0.16), which is exactly what lexical matching would miss.

**Caveats that matter:** (1) only 43 true pairs in total, so one more miss would move recall by ~2 points; (2) the "independent" documents are different
Wikipedia articles, which is easier than real students answering the *same* question (the sample's case answers do cover that harder situation:
6 independent answers to one prompt, highest innocent score 0.67); (3) speech is synthetic, so real accents/noise will do worse.

## 3. The five scenarios from the brief

| # | Scenario | What happened (sample set, final run) |
|---|---|---|
| 1 | Cross-modal duplication | `pitch_crossmodal.mp4` matches `case_alpha.pdf` **and** its copy at cosine 0.96, video 00:00:01-00:00:27 ↔ page 2. Both are listed in the report (`multimodal_matches` has `matched_timestamp`). |
| 2 | Paraphrase | `urban_agri_reworded.docx` ↔ source: cosine 0.81, word overlap 0.16 → flagged. Across dev/dev2/test, 14/14 paraphrase pairs (mild and strong) are found. |
| 3 | Corrupted / empty / silent | `corrupt_not_a_docx.docx`, `empty_zero_byte.pdf`, `pitch_silent.mp4` give *not assessed* reports with a reason (not a crash, not a fake "0% = clean"). 0 unexpected exceptions in the run. |
| 4 | Benign boilerplate | The 150-word case prompt sits in 8 of the 12 written documents. Without the filter, independent answers score 45-57% peer similarity; with it, **0%** (`case_beta`, `gamma`, `delta`, `epsilon`, `zeta`), and the reports show the discounted words (153 words, ~43-47% of each text). |
| 5 | Multi-document stress run | 18 files in one run, `summary.md` has the risk table, all matched pairs and a pairwise matrix. 8 high / 0 medium / 7 low / 3 not assessed. |

Document-level view of the sample (what the reports say): the 8 "high" documents are `case_alpha`, `case_alpha_copy`, `pitch_crossmodal`, `urban_agri_reworded`,
`urban_agri_source` (the original is also flagged, see trade-offs), and the three Wikipedia-based files (flagged by *external* similarity: 75%, 66%, 100%).
The one expected detection we **miss** is the AI-written answer (`case_ai_generated.docx`, AI probability 0.12, risk 8.7 → low); see failure analysis 3.

## 4. Failure analyses

**1. A partial copy diluted by unrelated text (dev, `sub_017.pdf` ~ `sub_028.pdf`, best score 0.50, missed).**
The copied passage is only part of each chunk (about three sentences on price elasticity); the rest of each chunk is different text (for example, sentences about bridges in one of them).
A chunk is compared as a whole, so a partly shared chunk gets a cosine of only 0.50. Same family of problem on the other side: a long document with a short
copied passage gets a *low peer %* even though the passage is plagiarised. Why we accept it: smaller chunks (40-60 words) localise better but make unrelated
text look similar (tuning table: margin falls to +0.01 at 40 words). Fix if needed: a second pass that scores sentence windows only around high-scoring chunks.

**2. Speech-recognition errors push a real cross-modal pair just under the threshold (dev2, `sub_006.docx` ~ `sub_023.mp4`, score 0.7494 vs 0.75).**
Whisper wrote "can whip" for CONWIP, "Tair" for Tayur and "Liber Poulos" for Liberopoulos, and the document chunk also holds three source sentences the
speaker never read. Misses by a hair like this show why the threshold sits in the middle of the gap rather than at the edge. Earlier ASR test: `tiny/base/small`
word-error rate on two clips was 1.4/0.0/0.0% and 4.9/6.6/1.6%; all three heard "borrow drills" as "sparrow drills". Digits and punctuation also differ
("push bike", "one billion"), so the pipeline compares *meaning*, not strings.

**3. The AI-generation estimator does not detect text from newer models** (`evaluation/ai_detector.md`).
On held-out public human-vs-ChatGPT data (HC3, 2022) it scores AUC 0.994, accuracy 96.5% (6 of 158 human texts wrongly flagged; 0 of 176 Wikipedia windows flagged).
But the Claude-written sample answer gets only 0.12: newer models do not write the long, very predictable sentences the classifier learned. Removing the
sentence-length features changed it to 0.17, so it is a limit of the training data, not one bad feature, and I did not tune further on a single document.
The estimator is therefore reported as a weak signal weighted x0.7 in the risk score, and every report says a low score does not prove human authorship.

**4. Small batches cannot tell a shared prompt from copying** (found by an end-to-end test).
Below 8 written documents the lexical boilerplate filter is off (3 students copying the same passage would otherwise look like "template"). Result: false matches through the prompt.
The semantic filter (section 5.5) fixes most of this, but a passage shared by >= 3 documents in a small batch is still discounted, so real 3-way copying in a batch of 5-6 can be hidden.

## 5. Trade-off analysis (what we chose and what it cost)

**5.1 Similarity threshold 0.75 (the brief suggests > 0.80).** Sweep on the sample: F1 = 1.0 from 0.70 to 0.80, then recall drops at 0.85 (the paraphrase pair scores 0.81,
the strongest innocent pair 0.67). On dev the same plateau holds (0.70-0.80). 0.80 gave the same result on the sample and dev (I did not sweep it on dev2 or test) but leaves only 0.01 of margin on the sample's paraphrase pair, and failure analysis 2
shows real pairs land near the line, so I used the middle of the gap. Cost: on real data with higher innocent-pair scores, 0.75 will produce more false alarms than 0.80.

**5.2 Chunk size 110 words (about 150 tokens; the brief mentions 200-400 tokens).** Margin on the sample: 40 words +0.01, 60 +0.04, 80 +0.11, **110 +0.14**, 160 +0.17, 250 +0.17 (but
250-word chunks exceed the model's 256-token window and get silently cut; the pipeline records every truncation). Smaller chunks give exact page/timestamp
pointers and avoid truncation; 160 words would have been slightly more separable. This was chosen and checked on the sample only; I did not re-run the chunk-size sweep on dev/dev2.

**5.3 Embedding model.** MiniLM-L6 (22M parameters): margin +0.14 in 0.8 s; bge-small: +0.05 (scores bunch together, innocent pairs up to 0.86) in 6.2 s; mpnet-base (110M): +0.12 in 8.3 s.
A bigger model was not better here and is 8-10x slower, so MiniLM. (Sample only, 4 positives.)

**5.4 Whisper size.** `small` is the default (about 0.2x real time on this 2-core CPU, WER 1.6% on the clean clip); `tiny/base` are faster but less accurate on names. Selectable with `--whisper_model`.

**5.5 Boilerplate rule.** *Fraction rule* (your suggestion): text is template if it appears in >= 45% of the written documents (and >= 5). Sweep on sample + dev at threshold 0.75:
fractions 0.3-0.6 give 0 wrong links; 0.7-0.8 give 27 wrong links on the sample (the prompt is in only 67% of its files), and 0.9 gives 426 on dev. A fixed 75-80% rule is unsafe when
not everyone quotes the prompt. *Semantic rule for small batches* (< 20 documents): a sentence is template if a sentence with the same meaning (cosine >= 0.85) occurs in >= max(3, 40%) of the
written documents. On 210 random small batches from the tuning corpora (each with >= 1 true pair), wrong links were: no filter 3,928; lexical filter 581; semantic **42**, while true pairs kept were 504 of 530 vs 512 with no
filter. On 70 batches from the held-out test: 740 → 191 → **52**, true pairs kept 182/182 (`evaluation/small_batch_boilerplate*.md`). Cost: a passage genuinely copied by 3+ documents in a small batch is discounted too.

**5.6 Reporting a pair's original as risky.** Peer % is per document: if B copies A, B is 100% matched, A about as much (or less). Both show a high score and name each other, so a human reviewer decides who copied. Choosing
"max of the two directions" would be wrong in another way (it would blame short documents for long ones), and picking an "original" automatically needs authorship information we do not have.

**5.7 False positives vs false negatives.** The pipeline prefers a missed borderline copy (reviewed as low/medium) to accusing someone: unreadable files are *not assessed* rather than guessed, boilerplate is discounted
rather than counted, and every match shows the exact text so a person can verify it.

**5.8 Exact vs approximate search.** Flat (exact) is the default. At 100,000 vectors on this machine: flat 1,820 queries/s, HNSW 6,607 queries/s but 14.5 s to build and approximate. See the scaling brief in `README.md`.

## 6. External similarity (published sources)

Offline library (`reference_kb/`, 9 Wikipedia snapshots + 3 synthetic articles) on the sample: the Wikipedia copy scores 75% (best chunk cosine 1.00), the read-aloud video 100%, the Wikipedia paraphrase 66%
(0.82), all other documents 0%. Live path: a passage copied from a Wikipedia article **not** in the library scores 90% via the live API (0% offline); an original paragraph scores 0%.
Reliability of the online path: in two real runs arXiv timed out once and returned HTTP 429 once; both were logged as *recovered*, the source was skipped for the rest of the run, and Wikipedia/OpenAlex/offline results were still produced. A cold
online run takes 2-3 minutes on 18 files (`--offline` or a smaller `--online_budget_s` is faster). **Not measured:** precision of external matching on real, non-copied student text against the live APIs (no labelled data).

## 7. Robustness evidence

* 51 automated tests (`pytest`), including malformed inputs, self-match exclusion, header/footer stripping, failing external sources, report schema and the command-line run; 0 unexpected exceptions in the final runs.
* Every exception (expected rejections, recovered fallbacks, unexpected errors) is written to `exceptions.jsonl` with a full traceback and shown in `summary.md`.
  The sample run records 3 *expected* rejections (the bad files) and some *recovered* events (online source failures, text truncation notices) and 0 *unexpected*.

## 8. What is not evaluated

Real student documents; scanned PDFs (no OCR); non-English text; heavy accents or noisy audio; videos longer than 90 s (rejected by design); authorship verification; AI text from models newer than 2022-era ChatGPT;
very large batches (throughput is estimated from small measurements in `README.md`, not run at 10,000 files).
