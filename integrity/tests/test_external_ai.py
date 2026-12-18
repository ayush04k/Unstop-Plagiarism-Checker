"""External-similarity engine and AI estimator: logic tests with a stub embedder and fake sources (no network, no LM)."""
import re
import zlib
import numpy as np

from integrity.ai_detect import AIEstimator
from integrity.chunking import chunk_units
from integrity.config import AIConfig, ExternalConfig, IngestConfig
from integrity.error_tracking import ExceptionLedger, get_ledger, set_ledger
from integrity.external import ExternalEngine, OnlineSource, Passage, SourceError, make_query
from integrity.models import ExtractedDocument, Unit
from integrity.text_utils import split_sentences

ING = IngestConfig()
TEXT = ("Vertical integration describes a company owning several stages of its own supply chain. "
        "It can reduce supplier risk and lower transaction costs for the firm. "
        "However it also raises capital needs and can reduce flexibility when markets change quickly. "
        "Firms often integrate backward into suppliers or forward into distribution networks over many years.")


class HashEmbedder:
    """Bag-of-words hashing embedder: identical texts -> cosine 1.0, unrelated texts -> near 0. Fast, deterministic."""
    def encode(self, texts):
        out = np.zeros((len(texts), 256), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                out[i, zlib.crc32(w.encode()) % 256] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-9)


def make_doc(name, text):
    d = ExtractedDocument(doc_id=name, path=name, kind="pdf", status="ok")
    d.units = [Unit(text=s, page=1) for s in split_sentences(text)]
    d.chunks = chunk_units(name, "pdf", d.units, ING)
    return d


class FakeSource(OnlineSource):
    name = "fake"
    def __init__(self, passages=None, error=None):
        self.passages, self.error, self.calls = passages or [], error, 0
    def search(self, query):
        self.calls += 1
        if self.error:
            raise self.error
        return self.passages


def engine(sources, tmp_path, online=True):
    cfg = ExternalConfig(online=online, cache_dir=None, similarity_threshold=0.9)
    return ExternalEngine(cfg, ING, HashEmbedder(), online_sources=sources, kb_dir=tmp_path / "empty_kb")


def test_online_source_match_is_found_and_attributed(tmp_path):
    src = FakeSource([Passage("fake", "Vertical integration", "https://example.org/vi", TEXT)])
    res = engine([src], tmp_path).analyze([make_doc("a.pdf", TEXT), make_doc("b.pdf", "Bakery vans deliver bread before dawn to small shops across three neighbourhoods every single morning.")])
    assert res["a.pdf"].external_similarity_percentage == 100.0
    assert res["a.pdf"].matches[0].url == "https://example.org/vi"
    assert res["b.pdf"].external_similarity_percentage == 0.0


def test_failing_source_is_recorded_skipped_and_run_continues(tmp_path):
    set_ledger(ExceptionLedger(tmp_path / "ex.jsonl")); ledger = get_ledger()
    bad, good = FakeSource(error=SourceError("fake: timeout")), FakeSource([Passage("fake2", "VI", "u", TEXT)])
    good.name = "fake2"
    eng = engine([bad, good], tmp_path)
    res = eng.analyze([make_doc("a.pdf", TEXT), make_doc("b.pdf", TEXT + " Extra closing sentence about something else entirely.")])
    assert res["a.pdf"].external_similarity_percentage == 100.0           # the second source still worked
    assert eng.status["fake"].startswith("failed") and eng.status["fake2"] == "ok"
    assert bad.calls <= 2                                                   # not hammered once it failed
    recs = [r for r in ledger.records if r["stage"] == "external.online.fake"]
    assert recs and recs[0]["severity"] == "recovered"


def test_offline_library_is_used_without_network(tmp_path):
    kb = tmp_path / "kb"; kb.mkdir()
    (kb / "vi.txt").write_text("Vertical integration\nSource: https://en.wikipedia.org/wiki/VI (rev 1)\n\n" + TEXT, encoding="utf-8")
    cfg = ExternalConfig(online=False, cache_dir=None, similarity_threshold=0.9)
    res = ExternalEngine(cfg, ING, HashEmbedder(), kb_dir=kb).analyze([make_doc("a.pdf", TEXT)])
    assert res["a.pdf"].external_similarity_percentage == 100.0
    assert res["a.pdf"].matches[0].source == "local_kb" and "wikipedia.org" in res["a.pdf"].matches[0].url


def test_unusable_documents_get_zero_not_a_crash(tmp_path):
    bad = ExtractedDocument(doc_id="x.pdf", path="x", kind="pdf", status="failed")
    res = engine([FakeSource()], tmp_path).analyze([bad])
    assert res["x.pdf"].external_similarity_percentage == 0.0


def test_make_query_prefers_long_content_words():
    q = make_query("The vertical integration of suppliers is often described as a strategy", 3).split()
    assert len(q) == 3 and "the" not in q and "integration" in q


def test_ai_estimator_degrades_gracefully(tmp_path):
    set_ledger(ExceptionLedger(tmp_path / "ex2.jsonl")); ledger = get_ledger()
    est = AIEstimator(AIConfig(weights_file="does/not/exist.json"))
    res = est.estimate([make_doc("a.pdf", TEXT)])
    assert res["a.pdf"].probability == 0.0 and "not calibrated" in res["a.pdf"].note
    assert any(r["stage"] == "ai.load_weights" for r in ledger.records)


def test_ai_estimator_refuses_tiny_documents():
    est = AIEstimator()
    res = est.estimate([make_doc("short.pdf", "Only a few words here to score properly now.")])
    assert not res["short.pdf"].reliable and "too short" in res["short.pdf"].note
