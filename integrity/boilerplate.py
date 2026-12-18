"""Discount shared boilerplate (assigned case prompts, institutional headers, standard disclaimers).

Idea: text that appears word-for-word in a large SHARE of the submissions was almost certainly handed to everybody
(the case brief), not copied from a peer. Plagiarism is typically between a few documents.
We measure, over overlapping 6-word sequences ("shingles"), the share of written documents each occurs in. A
sentence whose sequences are mostly (>= 60%) found in >= `min_docs` documents is removed BEFORE chunking, so
it can neither inflate peer similarity nor be blamed on a student. Shingles (not whole sentences) are used
because the same text is split into different "sentences" by the PDF, DOCX and video extractors; this was a
real bug in the first version. Removed sentences are kept on the document so reports can show what was discounted.

Cheap and scalable: one pass and one counter. At 10,000 documents swap the exact counter for MinHash/LSH.

Known trade-off (documented in EVALUATION.md): a passage copied by >= min_docs students would be discounted
too, and reworded boilerplate is not detected.
"""
import math
import re
import numpy as np
from collections import Counter
from dataclasses import replace
from typing import List, Set

from .chunking import chunk_units
from .config import IngestConfig, MatchConfig
from .models import ExtractedDocument

_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")


def sentence_key(text: str) -> str:
    """Case/punctuation-insensitive fingerprint, so trivial formatting differences do not hide a repeat."""
    return re.sub(r"\s+", " ", _NON_ALNUM.sub(" ", text.lower())).strip()


def _shingles(words: List[str], k: int) -> Set[str]:
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


class TemplateModel:
    """What counts as boilerplate in this batch: word-sequences / short sentences present in a large SHARE of documents.

    The share is measured over WRITTEN documents (PDF/DOCX), because a spoken transcript cannot reproduce a
    formatted header and would unfairly dilute the percentage. A passage is boilerplate when it occurs in at least
    max(template_min_docs, ceil(template_min_fraction x number_of_written_documents)) of them.
    """

    def __init__(self, docs: List[ExtractedDocument], cfg: MatchConfig, embedder=None):
        self.semantic_flags: Set[tuple] = set()      # (doc_id, unit index) judged template by MEANING
        self.k, self.overlap = cfg.template_shingle_words, cfg.template_unit_overlap
        written = [d for d in docs if d.usable and d.kind in ("pdf", "docx")]
        self.n_written = len(written)
        self.active = self.n_written >= cfg.template_min_batch
        self.min_docs_required = max(cfg.template_min_docs, math.ceil(cfg.template_min_fraction * self.n_written))
        self.common_shingles: Set[str] = set()
        self.common_short: Set[str] = set()
        if embedder is not None and cfg.template_semantic and 2 <= self.n_written < cfg.template_semantic_max_batch:
            self._semantic(written, cfg, embedder)
        if not self.active:
            return
        shingle_counts: Counter = Counter()
        key_counts: Counter = Counter()
        for doc in written:
            doc_shingles: Set[str] = set()
            doc_keys: Set[str] = set()
            for unit in doc.units:
                words = sentence_key(unit.text).split()
                if len(words) >= self.k:
                    doc_shingles |= _shingles(words, self.k)
                elif words:
                    doc_keys.add(" ".join(words))
            shingle_counts.update(doc_shingles)
            key_counts.update(doc_keys)
        self.common_shingles = {s for s, n in shingle_counts.items() if n >= self.min_docs_required}
        self.common_short = {s for s, n in key_counts.items() if n >= self.min_docs_required}

    def _semantic(self, written: List[ExtractedDocument], cfg: MatchConfig, embedder) -> None:
        """Flag sentences whose MEANING (embedding cosine >= threshold) appears in >= required OTHER-plus-own documents."""
        refs = [(d.doc_id, i, u.text) for d in written for i, u in enumerate(d.units) if len(u.text.split()) >= cfg.template_semantic_min_words]
        if len(refs) < 2:
            return
        vecs = embedder.encode([t for _, _, t in refs])
        doc_ids = [r[0] for r in refs]
        names = sorted(set(doc_ids))
        owner = np.array([names.index(x) for x in doc_ids])
        sims = vecs @ vecs.T
        counts = np.zeros(len(refs), dtype=int)
        for di in range(len(names)):
            best = sims[:, owner == di].max(axis=1)                  # best match of every sentence inside document di
            counts += ((best >= cfg.template_semantic_threshold) & (owner != di)).astype(int)
        required = max(cfg.template_semantic_min_docs, math.ceil(cfg.template_semantic_fraction * self.n_written))
        for (doc_id, i, _), c in zip(refs, counts):
            if c + 1 >= required:                                    # +1 = the document itself
                self.semantic_flags.add((doc_id, i))

    def is_template_unit(self, doc_id: str, index: int, text: str) -> bool:
        return (doc_id, index) in self.semantic_flags or self.is_template(text)

    def is_template(self, text: str) -> bool:
        words = sentence_key(text).split()
        if len(words) < self.k:
            return " ".join(words) in self.common_short
        grams = _shingles(words, self.k)
        return len(grams & self.common_shingles) / len(grams) >= self.overlap

    def __bool__(self) -> bool:
        return bool(self.common_shingles or self.common_short or self.semantic_flags)


def apply_template_filter(docs: List[ExtractedDocument], match_cfg: MatchConfig,
                          ingest_cfg: IngestConfig, embedder=None) -> List[ExtractedDocument]:
    """Return NEW documents with template sentences removed and chunks rebuilt (inputs are not modified).
    Pass an embedder to enable the semantic check for small batches."""
    model = TemplateModel(docs, match_cfg, embedder)
    out: List[ExtractedDocument] = []
    for doc in docs:
        if not doc.usable or not model:
            out.append(doc)
            continue
        kept, removed = [], []
        for i, unit in enumerate(doc.units):
            (removed if model.is_template_unit(doc.doc_id, i, unit.text) else kept).append(unit)
        chunks = chunk_units(doc.doc_id, doc.kind, kept, ingest_cfg)
        stats = {**doc.stats,
                 "template_words_removed": sum(len(u.text.split()) for u in removed),
                 "n_chunks_after_template_filter": len(chunks)}
        out.append(replace(doc, chunks=chunks, stats=stats, template_sentences=[u.text for u in removed]))
    return out


def template_share(doc: ExtractedDocument) -> float:
    """Fraction of the document's words that were discounted as boilerplate (0..1)."""
    removed = doc.stats.get("template_words_removed", 0)
    kept = sum(c.n_words for c in doc.chunks)       # chunk overlap makes this a slight over-count; fine for a ratio
    return removed / (removed + kept) if removed + kept else 0.0
