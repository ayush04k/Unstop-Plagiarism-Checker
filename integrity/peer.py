"""Internal peer-to-peer similarity: compare every document with every OTHER document in the batch.

Algorithm (per document D):
  1. Every chunk of D is used as a query against ONE index that contains the chunks of ALL documents.
  2. Hits belonging to D itself are discarded (self-match exclusion: a chunk always finds itself with
     score 1.0, and overlapping neighbours inside D also score high; neither is plagiarism).
  3. A chunk is "matched" if its best hit in another document has cosine >= threshold.
  4. Peer similarity % = words in matched chunks / words in all chunks of D x 100.
     ("what share of this submission has a close counterpart in someone else's submission?")
Matches are found across formats automatically: PDF, DOCX and transcribed-video chunks share one vector space.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import MatchConfig
from .embedding import Embedder
from .models import Chunk, ExtractedDocument
from .vector_index import VectorIndex


@dataclass
class PeerMatch:
    query_chunk: Chunk
    matched_chunk: Chunk
    score: float

    @property
    def is_cross_modal(self) -> bool:
        return (self.query_chunk.modality == "video") != (self.matched_chunk.modality == "video")


@dataclass
class DocPeerResult:
    doc_id: str
    peer_similarity_percentage: float = 0.0
    max_score: float = 0.0
    scored_words: int = 0
    matched_words: int = 0
    matches: List[PeerMatch] = field(default_factory=list)          # best hit per matched query chunk
    top_hits: Dict[str, List[PeerMatch]] = field(default_factory=dict)  # chunk_id -> top-k other-doc hits
    matched_docs: Dict[str, float] = field(default_factory=dict)    # other doc -> best score among matches


@dataclass
class PeerAnalysis:
    results: Dict[str, DocPeerResult]
    chunks: List[Chunk]
    vectors: np.ndarray
    index_backend: str


def compute_peer_similarity(docs: List[ExtractedDocument], embedder: Embedder, cfg: MatchConfig) -> PeerAnalysis:
    usable = [d for d in docs if d.usable]
    chunks: List[Chunk] = [c for d in usable for c in d.chunks]
    results = {d.doc_id: DocPeerResult(d.doc_id, scored_words=sum(c.n_words for c in d.chunks)) for d in usable}
    # documents that became empty after boilerplate removal still get a (zero) result
    for d in docs:
        results.setdefault(d.doc_id, DocPeerResult(d.doc_id))
    if not chunks:
        return PeerAnalysis(results, [], np.zeros((0, 0), "float32"), "none")

    vectors = embedder.encode([c.text for c in chunks])
    index = VectorIndex(vectors.shape[1], cfg.index_type)
    index.add(vectors)

    # Ask for enough neighbours that, even if every chunk of the query's own document ranks first, we still
    # have top_k hits from OTHER documents left after exclusion.
    own_max = max(len(d.chunks) for d in usable)
    scores, ids = index.search(vectors, cfg.top_k + own_max)

    for qi, query in enumerate(chunks):
        res = results[query.doc_id]
        hits: List[PeerMatch] = []
        for score, j in zip(scores[qi], ids[qi]):
            if j < 0:
                continue
            other = chunks[j]
            if other.doc_id == query.doc_id:          # SELF-MATCH EXCLUSION
                continue
            hits.append(PeerMatch(query, other, float(score)))
            if len(hits) == cfg.top_k:
                break
        res.top_hits[query.chunk_id] = hits
        if hits and hits[0].score >= cfg.similarity_threshold:
            res.matches.append(hits[0])
            res.matched_words += query.n_words
            for h in hits:                             # EVERY other document above threshold (ties included), not only the top one
                if h.score >= cfg.similarity_threshold:
                    d = h.matched_chunk.doc_id
                    res.matched_docs[d] = max(res.matched_docs.get(d, 0.0), h.score)
        if hits:
            res.max_score = max(res.max_score, hits[0].score)

    for res in results.values():
        if res.scored_words:
            res.peer_similarity_percentage = round(100.0 * res.matched_words / res.scored_words, 1)
    return PeerAnalysis(results, chunks, vectors, index.backend)


def pairwise_doc_scores(chunks: List[Chunk], vectors: np.ndarray) -> Dict[Tuple[str, str], float]:
    """Analysis helper (tuning/evaluation only, O(n^2)): max chunk-to-chunk cosine for every document pair."""
    sims = vectors @ vectors.T
    by_doc: Dict[str, List[int]] = {}
    for i, c in enumerate(chunks):
        by_doc.setdefault(c.doc_id, []).append(i)
    names = sorted(by_doc)
    out: Dict[Tuple[str, str], float] = {}
    for ai, a in enumerate(names):
        for b in names[ai + 1:]:
            out[(a, b)] = float(sims[np.ix_(by_doc[a], by_doc[b])].max())
    return out
