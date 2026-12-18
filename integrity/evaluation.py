"""Evaluation helpers: load a labelled corpus, score all document pairs, compute precision/recall.

A "pair" is flagged when the highest chunk-to-chunk cosine between the two documents (after boilerplate removal)
is >= threshold. Ground truth pairs come from each corpus manifest; every other pair of usable documents is a
negative. This pair-level view is the most direct measure of "did we link the right documents".
"""
import json
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from .boilerplate import apply_template_filter
from .config import IngestConfig, MatchConfig
from .embedding import Embedder
from .ingest import ingest_directory
from .models import ExtractedDocument
from .peer import pairwise_doc_scores

ROOT = Path(__file__).resolve().parent.parent
CORPORA = {
    "sample": (ROOT / "sample_submissions", "dataset_manifest.json"),
    "dev": (ROOT / "evaluation_data" / "dev", "manifest.json"),
    "dev2": (ROOT / "evaluation_data" / "dev2", "manifest.json"),   # second tuning set, LOW prompt share (50%)
    "test": (ROOT / "evaluation_data" / "test", "manifest.json"),
}
CACHE = ROOT / ".cache"

Pair = Tuple[str, str]


@dataclass
class Corpus:
    name: str
    docs: List[ExtractedDocument]
    positives: Dict[Pair, str]                      # pair -> relation type
    manifest: dict = field(default_factory=dict)


def load_corpus(name: str, ingest_cfg: IngestConfig = None) -> Corpus:
    directory, manifest_name = CORPORA[name]
    manifest = json.loads((directory / manifest_name).read_text(encoding="utf-8"))
    CACHE.mkdir(exist_ok=True)
    cache_file = CACHE / f"ingested_{name}.pkl"
    newest = max(p.stat().st_mtime for p in directory.iterdir())
    if cache_file.exists() and cache_file.stat().st_mtime > newest:
        docs = pickle.load(open(cache_file, "rb"))
    else:
        docs = ingest_directory(directory, ingest_cfg or IngestConfig())
        pickle.dump(docs, open(cache_file, "wb"))
    positives = {tuple(sorted((p["a"], p["b"]))): p["type"] for p in manifest["true_pairs"] if p["expected_match"]}
    return Corpus(name, docs, positives, manifest)


def score_pairs(corpus: Corpus, embedder: Embedder, match_cfg: MatchConfig, ingest_cfg: IngestConfig) -> Dict[Pair, float]:
    filtered = apply_template_filter(corpus.docs, match_cfg, ingest_cfg, embedder=embedder)
    usable = [d for d in filtered if d.usable and d.chunks]
    chunks = [c for d in usable for c in d.chunks]
    vectors = embedder.encode([c.text for c in chunks])
    return pairwise_doc_scores(chunks, vectors)


@dataclass
class Metrics:
    tp: int
    fp: int
    fn: int
    recall_by_type: Dict[str, Tuple[int, int]]      # type -> (found, total)
    false_positives: List[Tuple[Pair, float]]
    missed: List[Tuple[Pair, float, str]]

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def metrics_at(scores: Dict[Pair, float], positives: Dict[Pair, str], threshold: float) -> Metrics:
    predicted = {k for k, s in scores.items() if s >= threshold}
    truth = set(positives)
    by_type = defaultdict(lambda: [0, 0])
    for pair, kind in positives.items():
        by_type[kind][1] += 1
        by_type[kind][0] += pair in predicted
    return Metrics(
        tp=len(predicted & truth), fp=len(predicted - truth), fn=len(truth - predicted),
        recall_by_type={k: tuple(v) for k, v in by_type.items()},
        false_positives=sorted(((p, scores[p]) for p in predicted - truth), key=lambda x: -x[1]),
        missed=sorted(((p, scores.get(p, 0.0), positives[p]) for p in truth - predicted), key=lambda x: x[1]),
    )


def auc(scores: Dict[Pair, float], positives: Dict[Pair, str]) -> float:
    pos = [s for k, s in scores.items() if k in positives]
    neg = [s for k, s in scores.items() if k not in positives]
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def margin(scores: Dict[Pair, float], positives: Dict[Pair, str]) -> Tuple[float, float, float]:
    """(lowest positive, highest negative, gap). A positive gap means some threshold separates them perfectly."""
    pos = [s for k, s in scores.items() if k in positives]
    neg = [s for k, s in scores.items() if k not in positives]
    return min(pos), max(neg), min(pos) - max(neg)
