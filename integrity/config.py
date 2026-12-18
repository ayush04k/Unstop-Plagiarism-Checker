"""Central, documented settings. Every number here is a decision you may be asked to defend."""
from dataclasses import dataclass, field


@dataclass
class IngestConfig:
    # --- chunking -----------------------------------------------------------------------
    # all-MiniLM-L6-v2 silently truncates input at 256 word-pieces (~190 English words), so
    # anything longer would be partly ignored by the embedder. We stay well below that and
    # keep chunks small enough that a single copied paragraph is not diluted by neighbours.
    max_words: int = 110          # ~150 word-pieces. Brief suggests 200-400 tokens: see README assumption
    overlap_units: int = 1        # sentences (or speech segments) shared with the next chunk
    min_words: int = 12           # a trailing chunk shorter than this is merged into the previous one
    drop_below_words: int = 5     # chunks this short carry no signal (titles, stray labels)

    # --- cleaning -----------------------------------------------------------------------
    header_footer_min_ratio: float = 0.6   # a line at a page edge on >=60% of pages is a running header/footer
    header_footer_edge_lines: int = 2      # only look at the first/last N lines of each page

    # --- DOCX ---------------------------------------------------------------------------
    words_per_page_estimate: int = 450     # only used when a DOCX has no page-break information

    # --- video / ASR --------------------------------------------------------------------
    whisper_model: str = "small"           # most accurate of the CPU-friendly sizes in our test (WER 0-1.6%); ~2.5x slower than base
    whisper_compute_type: str = "int8"     # int8 on CPU: low RAM, ~same accuracy
    min_transcript_words: int = 5          # fewer than this => treat as "no intelligible speech"
    max_no_speech_prob: float = 0.6        # drop segments Whisper itself thinks are not speech

    # --- safety limits (the prototype targets short clips; these stop pathological inputs) ----------
    max_file_mb: int = 500                 # larger files are skipped with a clear reason
    max_video_seconds: int = 90            # brief: clips are 10-60 s, "hours of video" are out of scope; 90 s leaves margin


@dataclass
class MatchConfig:
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"   # 22M params, 384-d, CPU-friendly
    batch_size: int = 32
    index_type: str = "flat"          # "flat" = exact search; "hnsw" = approximate, for large corpora (Task 5)
    top_k: int = 5                    # candidate matches kept per chunk (other documents only)
    similarity_threshold: float = 0.75   # cosine >= this counts as "matched". Brief suggests >0.80; evaluation/peer_tuning.md shows
                                      # innocent pairs <= 0.67 and the paraphrase pair = 0.81, so 0.75 is the middle of the gap
    # Boilerplate = text present in a large SHARE of the batch (a count like "4 documents" does not scale: at 10,000
    # submissions any passage copied by 4 students would be discarded). Three guards:
    template_min_fraction: float = 0.45   # plateau 0.30-0.60 on dev+sample; 0.70+ fails when a prompt appears in <70% of files
    template_min_docs: int = 5            # ...and at least this many documents, so small groups of copiers are never "template"
    template_min_batch: int = 8           # with fewer written documents the filter is off: copying cannot be told from boilerplate
    template_shingle_words: int = 6   # boilerplate is detected on overlapping 6-word sequences, not whole sentences,
                                      # because PDF/DOCX/video split the same text into different "sentences"
    template_unit_overlap: float = 0.6   # a sentence is boilerplate if >= 60% of its 6-word sequences are common
    # Semantic boilerplate check for SMALL batches (and for reworded templates): a sentence is template text if a sentence with
    # the same MEANING (cosine >= threshold) occurs in enough OTHER written documents. Only used below `semantic_max_batch`.
    template_semantic: bool = True
    template_semantic_max_batch: int = 20
    template_semantic_threshold: float = 0.85
    template_semantic_fraction: float = 0.4   # 0.4 won on small-batch tests (evaluation/small_batch_boilerplate.md); 0.5/0.6 leave more wrong links
    template_semantic_min_docs: int = 3
    template_semantic_min_words: int = 6      # shorter sentences (headings, 'References') are too generic to judge by meaning


@dataclass
class ExternalConfig:
    """External-similarity settings. The offline reference library is always used; online sources are optional."""
    online: bool = True                                   # False = offline library only (reproducible, no network)
    max_online_seconds: float = 180.0                     # total online-search budget per run; afterwards the offline library answers alone
    sources: tuple = ("wikipedia", "openalex", "arxiv")   # free, no API key, no payment
    similarity_threshold: float = 0.75                    # same cosine cutoff as peer matching (see peer_tuning.md)
    queries_per_doc: int = 3                              # chunks per document used as search probes
    query_word_counts: tuple = (5, 3)                     # try a specific 5-keyword query, then a looser 3-keyword one
    hits_per_query: int = 3
    max_words_per_page: int = 4000
    timeout_s: float = 12.0
    retries: int = 3
    max_backoff_s: float = 30.0
    default_interval_s: float = 0.5                       # minimum gap between calls to the same host
    min_interval_s: dict = field(default_factory=lambda: {"export.arxiv.org": 3.0})   # arXiv asks for >= 3 s
    stop_source_after_failure: bool = True                # a down source is skipped for the rest of the run
    cache_dir: str = ".cache/external"


@dataclass
class AIConfig:
    """AI-generation estimator settings."""
    lm_name: str = "distilgpt2"          # small causal LM (~330 MB); measures how predictable each word is
    window_words: int = 180              # text is scored in windows of about this many words (matches calibration data)
    min_words: int = 60                  # shorter documents get no estimate (too little evidence)
    max_tokens: int = 256
    weights_file: str = "integrity/ai_weights.json"   # produced by scripts/train_ai_detector.py
