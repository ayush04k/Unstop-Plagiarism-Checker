# Learning Log

One entry per step: what was done, why, what the alternatives were, and the question an interviewer is likely to ask.

## Step 0: Environment and de-risking

**What:** Created the project skeleton, installed a CPU-only stack, and ran a 3-link smoke test:
text -> speech (Piper) -> MP4 -> transcript with timestamps (faster-whisper tiny). Also loaded MiniLM.

**Why de-risk first:** Scenario 1 (cross-modal) depends on the longest chain in the project. If any link breaks
(TTS, ffmpeg muxing, ASR), everything downstream is blocked. Test the riskiest assumption before building around it.

**Decisions and alternatives:**
| Choice | Picked | Alternatives | Why |
|---|---|---|---|
| ASR | faster-whisper `tiny`/`base`, int8 | openai-whisper, Vosk | ~4x faster on CPU, lower RAM, no torch needed for ASR, gives segment timestamps (needed for Task 4). Brief allows "Whisper or equivalent". |
| Embeddings | all-MiniLM-L6-v2 (384-d) | bge-small, mpnet-base | Named in brief, 22M params, fast on CPU. Trade-off discussed in EVALUATION.md. |
| Index | FAISS (flat inner product) | Chroma, NumPy matrix | See Task 2. |
| TTS (dataset only) | Piper | espeak, pyttsx3, cloud TTS | Offline, natural enough for Whisper to transcribe well, reproducible. |

**Gotcha found:** `av` 19 is incompatible with faster-whisper 1.2.1 (`metadata_errors` kwarg). Pinned `av>=14,<16`.
Lesson: pin versions you've actually tested; record why.

**Observation to remember:** MiniLM cosine for "The cat sat on the mat." vs "A feline rested on the rug." was only 0.56.
Short sentences paraphrase to lower scores than the brief's >0.80 example. This will shape chunking (Task 1) and thresholds (Task 2/4).

**Likely interview question:** "Why did you test TTS->ASR before writing any pipeline code?" (De-risk the riskiest dependency first.)

## Dataset: synthetic ground truth (15 files)

**What:** `scripts/build_dataset.py` generates 6 PDF, 6 DOCX, 3 MP4 + `dataset_manifest.json` + a 3-article local reference KB.
All prose is original/synthetic, so there are no copyright or privacy issues (brief section 7).

**Design logic (every file has a purpose):**
| Scenario / requirement | Files |
|---|---|
| Exact copy pair | `case_alpha.pdf` <-> `case_alpha_copy.pdf` |
| Cross-modal (MP4 reads a PDF paragraph) | `pitch_crossmodal.mp4` reads alpha page 2 para 1 |
| Paraphrase (low word overlap) | `urban_agri_source.docx` <-> `urban_agri_reworded.docx` (Jaccard 0.198) |
| Benign boilerplate (Scenario 4) | all `case_*` files repeat the same 150-word case prompt, with different original answers |
| External copy | `case_delta.pdf` copies one paragraph from `reference_kb/supply_chain_resilience.txt` |
| LLM-generated | `case_ai_generated.docx` (written by Claude in chatbot register) |
| Original, independent | `case_beta`, `case_gamma`, `case_epsilon`, `case_zeta`, `pitch_original` |
| Degraded (Scenario 3) | zero-byte PDF, text-file-as-.docx, MP4 with no audio stream |

**Key design choices you should be able to defend:**
- *Same-case answers on purpose.* Five answers to the same case share vocabulary and topic. That is a realistic false-positive
  trap: topical similarity != plagiarism. If the pipeline flags alpha vs beta, it is wrong.
- *Explicit page breaks* in PDF and DOCX, so page numbers are known exactly (DOCX has no fixed pagination otherwise).
- *Running headers/footers injected* ("Page n | Confidential"), which the extractor must strip (Task 1).
- *Manifest is the evaluation oracle.* Precision/recall in EVALUATION.md are computed against it.
- *Honest limit:* TTS speech is cleaner than real student audio, so ASR results here are optimistic.

**Findings from verifying the dataset (not assumed):**
1. Paraphrase pair Jaccard = 0.198 (vs 0.138 for two different answers to the same case). Good: lexical overlap is low but arguments match.
2. Whisper-tiny made a real error: "borrow drills" -> "sparrow drills". Keep as a failure-analysis case.
3. Whisper normalises numbers: spoken "two percentage points / eighteen months" -> "2 percentage points / 18 months".
   Lesson: text normalisation must treat digits and number words consistently (or rely on embeddings), else exact-match checks miss.
4. **faster-whisper crashes (`IndexError`) on a video with no audio stream.** It does not return empty. So we must probe
   for an audio stream *before* transcribing. This is the Scenario 3 requirement in practice.
5. Whisper segment timestamps are coarse (first segment began at 0.0s although speech began at 1.5s).
   Consider `word_timestamps=True` for tighter video locations, at some cost.

**Process lesson:** I forgot to install `reportlab` in the venv although it was in requirements.txt. Always run from a clean
venv from requirements.txt before claiming the setup works (I will do that at the end).

**Likely interview questions:** "How do you know your ground truth is right?" (I verified the properties I rely on: lexical overlap,
transcript content, audio streams.) "Why are all answers about the same case?" (to create the boilerplate false-positive trap.)

## Task 1: Multimodal ingestion and normalisation

**Pipeline:** file -> `ingest_file()` -> sniff type (extension + magic bytes) -> extractor -> `Unit`s (sentence / speech segment
with page or timestamp) -> `chunk_units()` -> `Chunk`s. Output is always an `ExtractedDocument`; the function never raises.

**Design decisions (defend these):**
1. **Units then chunks.** Provenance (page, time) is attached at the smallest unit and carried upward, so every chunk can cite
   an exact page or `HH:MM:SS - HH:MM:SS`. Chunks never cross page boundaries, so each has exactly one page number.
2. **Chunk size 110 words (~150 word-pieces), 1-sentence overlap.** The brief says "e.g. 200-400 tokens". MiniLM truncates at
   256 word-pieces, and big chunks dilute a copied paragraph with unrelated neighbours (cosine drops). Documented as an
   assumption; Task 2 evaluates chunk size empirically instead of trusting this guess.
3. **Header/footer removal by repetition**, not by position alone: first/last 2 lines per page, digits masked, removed if on
   >=60% of pages. Limit: needs >=2 pages (single page only loses bare page numbers).
4. **Magic-byte check** before parsing: extensions lie. Gives clear errors ("not a zip container") instead of stack traces.
5. **failed vs skipped.** Corrupt/empty = `failed` (re-submit); silent video = `skipped` (nothing to compare). Reviewers need both.
6. **Probe audio before Whisper** (faster-whisper crashes on no-audio-stream) and **VAD filter on** (Whisper hallucinates text on silence;
   VAD also gave accurate start times: 00:00:01 instead of 00:00:00).
7. **DOCX page numbers are derived**, trust order: Word's own `lastRenderedPageBreak` > explicit page breaks > 450-words/page estimate (flagged).
8. **Catch-all `except Exception`** at the top of `ingest_file` only: expected problems have typed exceptions; the catch-all is a safety net
   so one unforeseen bug cannot abort a 10,000-file batch (logged with traceback).

**Results on the 15-file dataset:** 12 usable, 2 failed (0-byte PDF, fake DOCX), 1 skipped (silent MP4). 17/17 tests pass.

**Observed / to evaluate later:**
- The first 2 chunks of every `case_*` file are the shared case prompt, which is exactly the boilerplate Task 4 must discount.
- The cross-modal video chunk (73 words) vs the PDF chunk containing that paragraph (100 words; 30 extra unrelated words): the extra words
  will lower cosine similarity. Measure in Task 2.
- Whisper `tiny` and `base` both mis-hear "borrow drills" (-> "sparrow drills"); each makes different other errors. Bigger != strictly better.
- Time: transcribing a 28 s clip takes ~2.6 s (base, CPU int8).

**Known limitations (for EVALUATION.md):** scanned PDFs (no OCR); multi-column PDFs read in pypdf's order; sentence splitter is rule-based;
speech here is clean synthetic English; no speaker/accent variation.

**Likely interview questions:**
- "Why not just split every 300 tokens?" (loses sentence boundaries and provenance; mid-sentence cuts hurt embeddings.)
- "What happens to a 5,000-page PDF?" (memory: pages are processed once; mention streaming/parallelism in Task 5.)
- "Why probe the audio stream yourself?" (library crashes; found by testing, not assumption.)

## Q&A checkpoint after Task 1 (decisions the user questioned)

**Catch-all `except Exception` ("safety net").** Expected problems have typed exceptions (ExtractionError, SkipFile) with precise messages.
The single broad catch is only for *unanticipated* bugs so one bad file cannot kill a 10,000-file batch. Risk: it can disguise a code bug as
"a bad file". Mitigation: full traceback is logged and the report says "unexpected error: <Type>". Possible improvement: `--strict` flag that re-raises
(for development/tests). Rule of thumb: catch broadly in exactly one place, never swallow silently.

**Whisper default model - evidence (2 clips, 135 words; small sample, treat as indicative only):**
| model | crossmodal WER | original WER | time (28 s / 20 s clip) |
|---|---|---|---|
| tiny  | 1.4% | 4.9% | 3.5 s / 1.3 s |
| base  | 0.0% | 6.6% | 2.5 s / 2.2 s |
| small | 0.0% | 1.6% | 6.4 s / 5.4 s |
Conclusion: base is NOT demonstrably better than tiny; small is the most accurate and ~2.5x slower than base. Default stays `base`
(brief-suggested, low RAM) with `--whisper_model small` as the accuracy option. Re-test on more data before claiming more.
(Note: WER computed after mapping spoken numbers to digits, because Whisper outputs digits.)

**External similarity.** The brief explicitly allows a local reference knowledge base *or* a free search API with fallback mocks. A "model" cannot
search the web by itself; it needs an index/API to retrieve candidate sources, then an embedding model compares text. Plan: pluggable reference
source: offline local KB (default, reproducible) + optional Wikipedia API connector (free, no key; verified reachable) with the KB as fallback.

**Dataset sourcing.** Brief section 7: "No pre-packaged dataset is provided. You must construct..." and "Use synthetic case studies, public Wikipedia
summaries, or open domain texts." Synthetic is explicitly allowed. Kaggle data is not required and risks licence/privacy violations; also it would
lack our crafted ground truth (cross-modal pair, etc.).

## Revisions after the Task 1 Q&A (user decisions)

**1. Catch-all kept, made "bulletproof", no `--strict` flag.** Instead of a flag, every caught exception goes to a ledger:
`integrity/error_tracking.py` -> `logs/exceptions.jsonl` (full traceback, cause chain, doc id, stage, run id).
Severities: `expected` (the file is bad by design), `recovered` (run continued with partial data, e.g. one unreadable PDF page),
`unexpected` (a bug / unforeseen case: the number that must reach 0 before submission).
Tooling: `python scripts/exception_report.py [--latest] [--details]` (exit code 1 if anything unexpected);
pytest prints a ledger summary after every test run.
Three layers protect against false positives (good files wrongly rejected):
 (a) `test_no_good_file_is_reported_as_failed_or_skipped` - manifest-driven, only files labelled `degraded` may be unusable;
 (b) `test_sample_run_produces_no_unexpected_exceptions` - a hidden bug cannot masquerade as a bad file;
 (c) `test_every_rejected_file_appears_in_the_ledger` - nothing is rejected without a record.
The tracker itself can never raise (a failing disk write only prints to stderr).
**Bug found by my own tests:** pre-check rejections (empty / wrong magic bytes / unsupported / oversize) were plain `if` branches, so they
never reached the ledger. They now `raise` typed exceptions into the single handler. Lesson: a failing test that exposes a design gap is
the test doing its job.
Other hardening: magic-byte check reads 1 KB instead of the whole file; size limit (500 MB) and video-length limit (900 s);
Whisper model-load failure reported as its own clear error; `OSError` (permission, vanished file) classified as environment, not bug.

**2. Whisper default = `small`.** Config + CLI default changed; `scripts/download_models.py` pre-fetches models. Cost: tests went from ~8 s to ~31 s.

**3. External search = online APIs with offline fallback (to be built in Task 3).** Evidence already gathered: Wikipedia rate-limited the
sandbox with HTTP 429 + `Retry-After` while fetching snapshots. So the connector needs: obey Retry-After, timeouts, caching, and
fallback to the offline library, with every fallback recorded in the ledger as `recovered`. Candidate free APIs to evaluate: Wikipedia
(MediaWiki), arXiv, OpenAlex, others that need no key.

**4. Real data added (Wikipedia, CC BY-SA 4.0).**
- `scripts/fetch_wikipedia_kb.py` -> `reference_kb/wikipedia/*.txt` (9 article snapshots with URL + revision id) + `reference_kb/SOURCES.md`.
  These snapshots are the OFFLINE fallback reference library.
- 3 new submissions: `wiki_copy_vertical_integration.pdf` (two Wikipedia paragraphs pasted verbatim + own commentary),
  `wiki_paraphrase_lean.docx` (own reworded version of the "Lean manufacturing" lead), `pitch_wiki_readaloud.mp4` (Wikipedia "Bicycle" lead read aloud).
  Verbatim/spoken passages are read from the snapshot by code, never retyped, so ground truth is exact.
- Dataset is now 18 submissions (brief: 10-15 for the dataset, 10-20 for the Scenario 5 stress test): deliberate, documented deviation.
- "Just-in-time manufacturing" redirected to "Lean manufacturing" on Wikipedia, so the snapshot and the submission use that title.

**Observed:** Whisper-small transcribes the Wikipedia reading almost perfectly but changes punctuation/number style ("push-bike" -> "push bike",
"1 billion" -> "one billion"; tiny wrote digits). Matching must not depend on exact punctuation or digit-vs-word form: another reason
Task 2 relies on embeddings, and a normalisation step for the exact-overlap checks.

**Likely interview questions:** "How do you know your error handling does not hide bugs?" (ledger + three guard tests + zero-unexpected gate.)
"What did you do when Wikipedia returned 429?" (obeyed Retry-After, backed off, snapshotted for offline use.)
"Is CC BY-SA text OK in your repo?" (yes with attribution; SOURCES.md; brief explicitly allows public Wikipedia summaries.)

## Task 2: Embeddings, vector index, internal peer similarity

**Pipeline:** chunks -> `Embedder` (MiniLM, unit vectors) -> `VectorIndex` (FAISS flat) -> for each chunk, search the whole corpus, DROP hits from
its own document, keep the best remaining hit -> chunk "matched" if cosine >= 0.75 -> peer % = matched words / total words x 100.

**Key concepts**
- *Embedding + cosine:* text -> 384 numbers; with unit-length vectors, dot product == cosine similarity. Similar meaning => similar direction.
- *Self-match exclusion:* a chunk always finds itself (score 1.0) and its overlapping neighbours (high). We discard every hit whose `doc_id` equals the query's.
  We ask the index for `top_k + (max chunks per doc)` neighbours so enough other-document hits survive the filter.
- *Flat vs HNSW:* flat compares against every vector (exact, O(n)); HNSW walks a layered neighbour graph (approximate, ~O(log n)). Both implemented; flat is used
  here because 39 chunks need no approximation. A NumPy fallback exists in case FAISS cannot be installed (e.g. some Windows setups). Test: backends agree.
- *Cross-modal matching is free:* video transcript chunks and PDF chunks live in the same vector space, so no special code is needed.

**Problem found with real numbers: boilerplate.** Without a template filter, independent answers scored 45-57% "peer similarity" purely from the shared case prompt
(35-48% of each document). Solution: `boilerplate.py` removes text found in >= 4 different documents before chunking.
**Bug in my first version, found by looking at the output:** I fingerprinted whole sentences; the PDF extractor merges the prompt's title line and first paragraph into one
sentence while the DOCX extractor keeps them as two, so the DOCX copies were counted in only 3 documents (< 4) and survived -> false matches 0.91-0.96 between independent
DOCX files. Fix: fingerprint overlapping 6-word sequences (shingles); a sentence is boilerplate if >= 60% of its shingles are common. Lesson: never trust a boolean
"it works"; read the per-document table.

**Evidence (evaluation/peer_tuning.md; ground truth = 4 true peer pairs, 101 negatives):**
| decision | finding |
|---|---|
| chunk size | AUC 1.0 for all sizes, but margin (lowest true match - highest innocent pair): 40w +0.01, 60w +0.04, 80w +0.11, **110w +0.14**, 160w +0.17. Kept 110 (more precise citations, headroom under the 256-token limit). |
| threshold | innocent pairs <= 0.67; weakest true match (paraphrase) 0.81. Perfect F1 for 0.70-0.80. Chose **0.75** (middle of the gap). Brief's 0.80 sits at the edge. |
| model | MiniLM margin +0.14 (0.8 s); bge-small +0.05 (scores compressed: innocents reach 0.86, so 0.8 would flag everything); mpnet +0.12 but ~10x slower. Thresholds are model-specific. |
Caveat to state in EVALUATION.md: only 4 positive pairs, so the margins are indicative and could overfit; synthetic text is cleaner than real submissions.

**Final results (threshold 0.75):** copies 100%, cross-modal video 100% (cos 0.96, matched PDF page 2 + video 00:00:01-00:00:27), paraphrase pair 78-100% (cos 0.81),
all 6 independent case answers 0%, Wikipedia-based files 0% (correct: they copy an EXTERNAL source, handled in Task 3). 36 tests pass, 0 unexpected exceptions.

**Observations / known limitations**
- Peer % is asymmetric (reworded 100% vs source 77.8%) because it measures coverage of THIS document's chunks, and chunk boundaries differ.
- The video matched `case_alpha_copy.pdf` as best hit although `case_alpha.pdf` has identical text (a tie). Task 4 must list all documents above threshold, not just the top one.
- Filter limitation: a passage copied by >= 4 students would be discounted as "boilerplate"; reworded boilerplate is not detected.
- The truncation check never fired because pages are short (chunks never cross pages). With long pages, 250-word chunks WOULD exceed the 256-token limit.

**Likely interview questions:** "Why exclude self-matches by doc id rather than by index?" "Why is 0.80 not your threshold?" "How does your boilerplate filter fail?"
"What changes at 10,000 documents?" (HNSW/IVF-PQ index, MinHash for the template counter, sharding by challenge.)

## Task 2b — Firming up the tuning (dev/test split) and a percentage boilerplate rule

**Threshold** = the cosine-similarity cutoff above which two chunks count as "matched". 0.75 sits between the highest innocent pair (<=0.67 on the sample) and the weakest real match (0.81).

**Peer %** = share of THIS document's words sitting in chunks that closely match some other document. Per-document and deliberately asymmetric: if B is a copy of half of A, B is 100% matched, A about 50%. Taking max(A,B) would accuse the source of copying.

**Overfitting guard.** Settings are chosen on `sample` + `dev` only. `test` (25 docs, 11 true pairs, prompt in 50% of files) was evaluated once, after freezing settings.

**Boilerplate as a percentage** (your idea): a passage is template text if it appears in >= `template_min_fraction` of written documents (and >= 5 docs; filter off under 8 written docs).
Sweep at threshold 0.75 (innocent pairs wrongly linked):
- fraction 0.3-0.6: 0 false positives on sample and dev
- fraction 0.7-0.8: 27 false positives on sample (prompt in only 67% of its files)
- fraction 0.9: 426 false positives on dev
Chosen: 0.45 (middle of the plateau). Honest note: a 75-80% rule is unsafe when only two-thirds of students quote the prompt.

**Results (threshold 0.75, flat FAISS, MiniLM):** sample 4/4, 0 FP; dev 16/17, 0 FP (missed one partial copy at 0.50); held-out test 11/11, 0 FP. Files: evaluation/peer_eval_final.md.
Caveat: positives are few and synthetic, so perfect scores are not proof of real-world accuracy.

## Task 3 — External similarity and AI-likelihood

**External similarity (`integrity/external.py`).** "Is this copied from something published outside the batch?"
- Reference text comes from (1) the OFFLINE library `reference_kb/` (always searched, so results reproduce without internet) and (2) ONLINE free no-key APIs: Wikipedia, arXiv, OpenAlex.
- Online flow: pick 3 chunks per document, build a 5-keyword query (3 if that finds nothing), fetch the top hits, chunk them like student text, embed, compare with cosine >= 0.75. external % = matched words / document words.
- Failures (timeout, 429, bad XML/JSON) are recorded in the exception ledger as RECOVERED; a failing source is skipped for the rest of the run; the offline library still answers. Retry-After is honoured; arXiv is called at most every 3 s; responses are cached in `.cache/external/`.
- Checks: sample set offline: wiki copy 75.2%, read-aloud video 100%, Wikipedia paraphrase 66.2%, everything else 0%. Online proof: a passage copied from a Wikipedia article NOT in our library scores 90.1% via the live API (0% offline); an original paragraph scores 0%.
- Real run on 14 documents took 15 min cold (arXiv rate limit + timeout). Cost note for the scaling brief: online search is the throughput bottleneck, so cache and limit probes.

**AI estimator (`integrity/ai_detect.py`).** distilgpt2 reads text and measures how predictable each word is (AI text is more predictable); 9 summary numbers feed a logistic regression trained on public HC3 (human vs ChatGPT, CC BY-SA, split by question). Held-out HC3: AUC 0.994, accuracy 96.5%, 6/158 humans flagged. Wikipedia windows: 0/176 flagged.
**Honest failure:** the Claude-written sample scores only 0.12 (calibration is 2022 ChatGPT; modern text differs). Low score != human. Details in evaluation/ai_detector.md.

## Task 4 — Reports and the one-command pipeline

`python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports` runs five stages (ingest -> boilerplate -> peer -> external -> AI) and writes, per file, `<name>.json` + `<name>.md`, plus `summary.md/json/csv`.
- **Risk score** (0-100) = the strongest single signal: max(peer %, external %, 0.7 x AI probability x 100; halved again for very short documents). Bands: <20 low, 20-50 medium, >=50 high. Why "max" not "average": a document copied 100% must be high risk even if it does not look AI-written. Why 0.7 on AI: it is the weakest, least-verified signal.
- **Every match above threshold is listed**, not only the best (the video matches both case_alpha.pdf and its copy at 0.96). Found by checking the summary: it first listed only the top hit per chunk.
- **Not assessed != clean.** Corrupt/empty/silent files get risk `null` and an explanation saying so.
- **Online budget:** online search stops after 180 s per run and the offline library answers the rest (logged as RECOVERED). Full online run on the sample: 131 s.
- **Known limitation found by a test:** in batches with fewer than 8 written documents the boilerplate filter is off, so a shared prompt page can produce false matches.

## Task 3b/4b — Semantic boilerplate check for small batches (your idea) and a second tuning set

You asked: can a *meaning*-based check decide boilerplate in small batches (< 20 documents)? Yes, with one caution: meaning alone cannot separate a shared prompt from a copied passage (both are "the same meaning in several files"); what separates them is HOW MANY documents share it. So the check counts, per sentence, how many other documents contain a sentence with the same meaning (cosine >= 0.85); it is template if that is >= max(3, 40% of written docs).
- Built dev2 (25 docs, prompt in only 50%) so the rule is tested where the prompt is NOT in most files. Test set stayed untouched until the settings were frozen.
- 210 random small batches (sizes 5-18, each with >= 1 true pair) from sample/dev/dev2: wrong links: no filter 3,928; lexical filter 581; semantic 42; true pairs kept 504/530 (no filter 512). Held-out test, 70 batches: 740 -> 191 -> 52, true pairs 182/182.
- Fraction 0.4 beat 0.5/0.6 where the prompt is in < 70% of files; threshold 0.80 and 0.85 tied (kept 0.85).
- Limit: text really copied by 3+ documents in a small batch is also discounted.

## Task 5 — Documentation and delivery
README.md (setup, methodology, Assumptions, 10,000-file scaling brief, AI-use disclosure), EVALUATION.md (confusion matrix, 4 failure analyses, trade-offs), setup.sh and requirements split into runtime / dev. Clean-install check: a fresh venv built from setup.sh ran the pipeline on the sample set with identical results (models were already in the download cache, so the model download itself was not re-tested from empty).
