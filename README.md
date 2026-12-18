# Submission Integrity & Plagiarism Detection Engine

Checks a folder of student submissions (**PDF, DOCX and MP4 video**) for

* **peer similarity**: copying between submissions in the same batch, including across formats (a video that reads out a PDF) and paraphrased copies;
* **external similarity**: text copied from published sources (offline reference library + free online APIs);
* **AI-generation likelihood**: a statistical estimate (weak signal, see limits);

and writes a JSON and a Markdown report per file, with the exact matching passages, page numbers / video timestamps and scores, plus a batch summary.

```
python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports
```

## 1. Setup (single command)

```bash
bash setup.sh          # Linux / macOS / WSL / Git-Bash: creates .venv, installs CPU-only packages, downloads the 3 small models (about 1 GB)
```
**Always run the tool with the project's environment active**, otherwise Python cannot find the installed packages (error such as `No module named 'av'`): `source .venv/bin/activate` (Linux/macOS), `source .venv/Scripts/activate` (Git-Bash on Windows) or `.venv\Scripts\Activate.ps1` (PowerShell); or call `.venv/Scripts/python run_integrity_check.py ...` directly.
Windows PowerShell equivalent: `python -m venv .venv; .venv\Scripts\Activate.ps1; pip install torch --index-url https://download.pytorch.org/whl/cpu; pip install -r requirements.txt; python scripts/download_models.py`.

Needs Python 3.9+ (developed and tested on 3.13), about 3 GB of disk, **no GPU and no paid API**. `ffmpeg` is not required (video audio is read with PyAV).
`requirements-dev.txt` adds what is only needed to rebuild the synthetic data, retrain the AI estimator and run the tests (`pytest`).

## 2. Using it

```
python run_integrity_check.py --input_dir DIR [--output_dir ./reports]
        [--whisper_model tiny|base|small|medium]   speech model, default small
        [--embedding_model NAME]                    default sentence-transformers/all-MiniLM-L6-v2
        [--threshold 0.75] [--index flat|hnsw]
        [--offline]                                 use only the offline reference library (no network)
        [--online_budget_s 180]                     max seconds spent on online reference search per run
```
Open `reports/summary.md` first. Per file you get `<file>.json` and `<file>.md`; `summary.json/.csv` hold the batch table; `exceptions.jsonl` lists every error or fallback (with traceback).
A run on the 18 sample files takes about 30-45 s offline and 2-3 min with the online sources (first run; responses are cached).
Output example (abridged) of `pitch_crossmodal.mp4.json`:

```json
{ "document_id": "pitch_crossmodal.mp4", "total_integrity_risk": 100.0, "risk_level": "high",
  "scores": {"peer_similarity_percentage": 100.0, "external_similarity_percentage": 0.0, "ai_generated_probability": 0.0},
  "peer_matches":       [{"location": "00:00:01 - 00:00:27", "matched_document_id": "case_alpha.pdf", "matched_location": "page 2",
                          "similarity_score": 0.9597, "lexical_overlap_jaccard": 0.5, "text": "...", "matched_text": "..."}],
  "multimodal_matches": [{"...": "same entries that involve a video, with matched_timestamp / this_timestamp"}],
  "explanations": ["Overall integrity risk 100.0/100 (high); ...", "Cross-format match: ..."] }
```
The top-level keys follow the assessment brief; the fields inside the match entries, `external_matches`, `boilerplate` and `status` are my design. Files that cannot be read get `"total_integrity_risk": null, "risk_level": "not_assessed"` and an explanation: *not assessed* never means *clean*.

## 3. How it works (and why)

1. **Ingest** (`integrity/extractors`, `ingest.py`): PDF text per page (pypdf), DOCX paragraphs/tables (page numbers from Word's own page-break marks, else estimated at 450 words/page and marked *estimated*), MP4 audio → **faster-whisper** (`small`, int8, silence filter) with timestamps. Repeated headers/footers are removed. Corrupt, empty, wrong-type, oversize (>500 MB), too-long (>90 s) or silent files become *skipped/failed with a reason*; nothing raises out of this stage.
2. **Chunk**: sentences are grouped into ~110-word chunks with one sentence of overlap; every chunk keeps its page or start/end time, so every match can be shown *where it came from*.
3. **Boilerplate filter** (`boilerplate.py`): the assigned case prompt appears in everyone's file, so it is not copying. A sentence is discounted if it appears (word-for-word, via 6-word sequences) in ≥ 45% of the written documents (and ≥ 5), or, for batches under 20 documents, if a sentence with the same *meaning* (embedding cosine ≥ 0.85) appears in ≥ 40% (and ≥ 3). Discounted text is listed in each report, not hidden.
4. **Embed + index** (`embedding.py`, `vector_index.py`): MiniLM-L6 sentence embeddings (384-d, normalised) in one FAISS index (exact `IndexFlatIP`, HNSW optional, NumPy fallback). PDF, DOCX and video chunks live in the same space, which is what makes cross-modal and paraphrase detection work.
5. **Peer similarity** (`peer.py`): each chunk queries the index, **hits from its own document are excluded (self-match exclusion)**, and a chunk counts as matched when its best hit in *another* document has cosine ≥ 0.75. Peer % = matched words ÷ the document's words. It is deliberately per document: it answers "how much of *this* file appears elsewhere", so a copy and its source can show different percentages.
6. **External similarity** (`external.py`): the same embedding match against reference passages from (a) `reference_kb/` (always searched: 9 Wikipedia snapshots + 3 synthetic articles, attributed in `reference_kb/SOURCES.md`) and (b) Wikipedia, OpenAlex and arXiv search APIs (free, no key). Any failure is recorded and skipped; the offline library still answers.
7. **AI estimate** (`ai_detect.py`): distilgpt2 measures how predictable the wording is; a small classifier trained on public human-vs-ChatGPT text (HC3) turns that into a probability per ~180-word window.
8. **Risk + reports** (`reporting.py`): `total_integrity_risk` = strongest of {peer %, external %, 0.7 × AI probability × 100} (AI is weaker evidence, and halved again for very short documents). Bands: < 20 low, 20-50 medium, ≥ 50 high. Every match above the threshold is listed, not only the best one (for example the video matches both `case_alpha.pdf` and its copy).

Each stage is wrapped so one bad file or failed stage cannot stop the batch; a broad catch-all records **every** exception (type, stage, document, full traceback) in the ledger, split into *expected* (a bad input we rejected), *recovered* (a fallback worked) and *unexpected* (a bug; the run prints a warning).

## 4. Results in one paragraph

On 1,446 document pairs across four corpora (including a held-out test set) the engine found 41 of 43 true copy pairs with 0 wrong links; all five scenarios in the brief behave as intended on the sample set. The weak points are an AI-text detector that misses text from newer models, partial copies hidden inside long chunks, and small batches (see `EVALUATION.md` for tables, four failure analyses and trade-offs).

## 5. Assumptions

* **Sample size.** `sample_submissions/` has 18 files, not the suggested 10-15: three Wikipedia-based files were added for realism and three bad files (corrupt, empty, silent) for scenario 3. Ground truth: `sample_submissions/dataset_manifest.json`.
* **Synthetic data.** The sample texts are synthetic or Wikipedia (CC BY-SA 4.0); no real student data is used. Speech was generated with Piper TTS, which is cleaner than real accents or noise. `case_ai_generated.docx` was written by Claude.
* **Chunk size** is 110 words (about 150 tokens), below the brief's 200-400 tokens: smaller chunks point to the exact page/second and avoid the embedding model's silent 256-token cut-off; the cost is slightly less separation (evaluation section 5.2).
* **Threshold** is 0.75 cosine, not "> 0.80": chosen in the middle of the gap between innocent pairs (≤ 0.67 on the sample) and the weakest real paraphrase (0.81), then checked on three more corpora.
* **Peer %** is per document (see above); "matched" means best-hit cosine ≥ threshold; a pair is listed once per direction.
* **Boilerplate** is defined by share of documents (≥ 45% written documents, ≥ 5 docs, or the semantic rule for < 20 documents), measured over PDF/DOCX only (a transcript cannot reproduce a formatted header). Consequence: text genuinely copied by many students is also discounted, and a passage shared by ≥ 3 documents in a small batch can hide real group copying.
* **Languages and formats:** English only; PDFs must contain a text layer (no OCR, scans are reported as having no text); DOCX page numbers are estimates unless Word saved page-break markers; videos ≤ 90 s and ≤ 500 MB, one language, `small` Whisper on CPU.
* **External similarity** covers only the offline library and the three free APIs, not the whole web, paywalled or unindexed sources. The offline snapshots are from 2026-12-17 and cover only the sample's topics, so their value on other subjects is low and the online sources matter.
* **Risk score** (0-100, bands 20/50) is a transparent heuristic for triage, not a calibrated probability, and not evidence of misconduct. A human decides.
* **AI estimator** was trained on 2022-era ChatGPT text; low scores do not prove human authorship.
* Tested on Python 3.13, CPU only (2 cores). Other versions, GPU use and Windows were not tested here (the author's Windows machine is the target for the copy of this repo; `setup.sh` has a PowerShell equivalent above).

## 6. Scaling to 10,000 files

**Assumed workload** (my assumption, not given in the brief): 7,000 documents of about 4,000 words (~36 chunks each) plus 3,000 videos of about 5 minutes (~750 spoken words, ~7 chunks) → **about 273,000 chunks** and **900,000 seconds of audio**. The current 90-second video limit would be raised.

**Measured here (2 CPU cores, no GPU):** Whisper `small` int8 ≈ 0.2× real time; MiniLM embedding ≈ 62 chunks/s; AI estimator ≈ 0.68 s per 180-word window; FAISS flat search over 100,000 vectors ≈ 1,820 queries/s (HNSW ≈ 6,600 queries/s, 14.5 s to build, approximate). GPU figures below are typical ratios, **not measured**.

| stage | work at 10,000 files | 2-core CPU (measured rate) | with GPU / many workers | verdict |
|---|---|---|---|---|
| Speech-to-text | 900,000 s of audio | ≈ 50 hours | roughly 10-30× real time on one GPU → 8-25 GPU-hours; 4 GPUs ≈ 2-6 h | **the main cost**: batch on GPU workers, keep `small` (or `base` if names matter less) |
| Embedding | 273,000 chunks | ≈ 73 min | minutes on a GPU | cheap; batch it |
| AI estimator | ~167,000 windows | ≈ 31 hours (13 LM passes per window because of the sentence-level feature) | batched on GPU, or score ≤ 5 windows per document, or drop the sentence-level feature | **second most expensive**; sample windows and skip files already flagged for copying |
| Peer search | 273,000 queries over 273,000 vectors, ~420 MB | ≈ 7 min with exact flat search | | fits in RAM; exact search is enough |
| Boilerplate counting | ~30 M 6-word sequences | a Python counter needs several GB | MinHash/LSH or a count-min sketch | replace exact counter (the semantic mode only runs below 20 documents) |
| Online reference search | the sample took ≈ 1 min per document | ≈ 7 days single-threaded and rate-limited by the APIs | | **does not scale**: see below |

**GPU vs CPU.** Use CPU workers for parsing PDFs/DOCX (many small independent jobs) and GPU workers for Whisper and for embedding/AI scoring in large batches. Everything except the final matching is embarrassingly parallel per file.

**Async queues.** Split the pipeline into queue-connected stages: `uploaded → parse (CPU) → transcribe (GPU) → chunk/embed (GPU) → index → match → report`. Use a broker (SQS/RabbitMQ/Redis streams), object storage for files, a database for results, jobs keyed by file hash (idempotent retries and free de-duplication of identical uploads), retry with back-off and a dead-letter queue (the exception ledger becomes structured logs and metrics), backpressure so the GPU pool never starves or floods. New submissions are matched incrementally (query the index, then insert) rather than recomputing all pairs.

**Flat vs HNSW.** At 273,000 vectors exact flat search takes minutes and fits in memory, so keep it: it is exact, simple, and what the evaluation used. Move to **HNSW** (M≈32, efSearch ≥ the neighbours you ask for) at roughly 1-2 million chunks (≈ 40-70k documents) or when matching must be interactive; use IVF-PQ or a managed vector database well beyond that. One code detail to change first: self-match exclusion currently asks for `top_k + (longest document's chunks)` neighbours, which grows with document length; at scale exclude the document inside the index (per-document filter or search by document batches).

**Cost and throughput bottlenecks.** In order: (1) Whisper GPU-hours, (2) the AI estimator, (3) external search (live APIs are slow and rate-limited: build a local embedded index of reference corpora and call the APIs only for the few documents whose risk is already medium/high, with caching), (4) memory for the boilerplate counter. Storage is small (vectors ≈ 0.4 GB, transcripts a few GB). Human review time, not compute, is the real limit: use the risk bands so reviewers open the high band first.

## 7. Layout

```
run_integrity_check.py     command-line entry point          setup.sh, requirements*.txt
integrity/                 package: config, extractors/, ingest, chunking, boilerplate, embedding, vector_index, peer,
                           external, ai_detect, reporting, pipeline, error_tracking, evaluation, tests/
sample_submissions/        18 sample files + dataset_manifest.json (ground truth)
reference_kb/              offline reference library (Wikipedia snapshots + synthetic) + SOURCES.md
evaluation_data/           dev / dev2 / test corpora, Wikipedia pool, AI-text calibration data (each with SOURCES.md)
evaluation/                generated result files (tuning tables, results_table.md, ai_detector.md, small-batch study)
scripts/                   dataset builders, model download, tuning and evaluation scripts
reports/                   reports for the sample set (generated)          LEARNING_LOG.md   step-by-step notes
```
Tests: `pip install -r requirements-dev.txt && pytest -q` (51 tests, ≈ 35 s). Reproduce the evaluation: `python scripts/make_evaluation_tables.py`, `python scripts/evaluate_peer.py`, `python scripts/eval_small_batches.py`.
To rebuild the AI-estimator calibration set, download the HC3 subsets first (about 15 MB, not committed):
`mkdir -p evaluation_data/ai_text/.raw && for f in wiki_csai finance; do curl -sL -o evaluation_data/ai_text/.raw/$f.jsonl https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/$f.jsonl; done`
then `python scripts/prepare_ai_calibration.py` and `python scripts/train_ai_detector.py`. The committed `integrity/ai_weights.json` is the result, so this is only needed to retrain.

## 8. Use of AI assistants (disclosure)

This project was built with **Claude (Anthropic)** as an AI coding assistant, working step by step with the author. Claude wrote the code, tests, data-generation scripts and drafts of these documents and ran the experiments; the author set the goals, made the design decisions (for example: small CPU-friendly models, the exception-tracking rules, Whisper `small` as default, 90-second video limit, online sources plus an offline fallback, the share-based boilerplate rule and the small-batch semantic check, keeping AI-detector weakness as a documented limitation) and reviewed the work. `sample_submissions/case_ai_generated.docx` was written by Claude on purpose, as the AI-text test case. The synthetic speech uses Piper voices; the paraphrases use Helsinki-NLP translation models.

## 9. Data, models and licences

Wikipedia text (reference library, evaluation corpora): CC BY-SA 4.0, attribution in `reference_kb/SOURCES.md` and `evaluation_data/wikipedia_pool/SOURCES.md`. HC3 human-vs-ChatGPT sample (AI-estimator calibration): CC BY-SA 4.0, `evaluation_data/ai_text/SOURCES.md`. Models (all-MiniLM-L6-v2, distilgpt2, Whisper via faster-whisper, Piper voices, Helsinki-NLP opus-mt) are downloaded from their publishers; check each model card for its licence before reuse.
