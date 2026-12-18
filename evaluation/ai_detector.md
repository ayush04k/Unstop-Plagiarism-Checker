# AI-generation estimator evaluation

Model: distilgpt2 features (9) + logistic regression. Train 636 samples, held-out test 316 (split by question).

- **Held-out test** (n=316): AUC 0.994, accuracy 0.965, human flagged as AI (FP) 6/158, AI missed (FN) 5/158
- coefficients (standardised): mean_logprob +1.38, std_logprob -2.26, frac_top1 +1.59, frac_top10 +1.57, frac_rank_100plus +0.92, sentence_logprob_std -0.10, type_token_ratio -0.11, mean_sentence_len +0.95, std_sentence_len -0.48
- **test subset wiki_csai** (n=144): AUC 0.988, accuracy 0.958, human flagged as AI (FP) 4/72, AI missed (FN) 2/72
- **test subset finance** (n=172): AUC 0.998, accuracy 0.971, human flagged as AI (FP) 2/86, AI missed (FN) 3/86
- threshold 0.3: precision 0.95, recall 0.98, human flagged 8/158
- threshold 0.5: precision 0.96, recall 0.97, human flagged 6/158
- threshold 0.7: precision 0.99, recall 0.95, human flagged 2/158
- threshold 0.9: precision 0.99, recall 0.89, human flagged 1/158

Out-of-domain check A, Wikipedia windows (all human): 176 windows, mean P(AI) 0.016, flagged >=0.5: 0 (0.0%)

## Failure analysis: modern-model text (out-of-distribution)
The calibration data is ChatGPT (GPT-3.5, Dec 2022). `sample_submissions/case_ai_generated.docx` was written by Claude (a newer model) in the
generic "business consultant" style and scores only P(AI) = 0.12 (a human-written synthetic answer scores 0.00; Wikipedia 0.00-0.02).
Diagnosis: ChatGPT-3.5 answers averaged 32-word sentences and highly predictable words (mean log-prob -2.5); the Claude text has 18-word
sentences and mean log-prob -3.2, sitting between the two training classes. Dropping the surface features (sentence length, type-token
ratio) only moved it to 0.17, so this is a genuine limit of a small predictability-based detector, not a bug in one feature.
I did not keep tuning on this one document (that would overfit to it). Consequence: the estimator is reported as a weak signal; a high
score is meaningful, a low score is NOT evidence of human authorship.
