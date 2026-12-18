"""Tests for Task 2: embeddings, index, peer similarity, template filter. Run: python -m pytest integrity/tests -q"""
import dataclasses
import re

import numpy as np
import pytest

from integrity.boilerplate import apply_template_filter, template_share
from integrity.config import IngestConfig, MatchConfig
from integrity.embedding import Embedder
from integrity.error_tracking import RECOVERED, ExceptionLedger, set_ledger
from integrity.models import Chunk, ExtractedDocument
from integrity.peer import compute_peer_similarity
from integrity.vector_index import VectorIndex

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import dataset_content as C  # noqa: E402

MCFG, ICFG = MatchConfig(), IngestConfig()


@pytest.fixture(scope="session")
def embedder():
    return Embedder(MCFG.embedding_model)


@pytest.fixture(scope="session")
def analysis(sample_run, embedder):
    docs, _ = sample_run
    filtered = apply_template_filter(docs, MCFG, ICFG)
    return filtered, compute_peer_similarity(filtered, embedder, MCFG)


def _doc(doc_id, texts):
    chunks = [Chunk(doc_id, f"{doc_id}#{i}", t, "pdf", page=1, n_words=len(t.split())) for i, t in enumerate(texts)]
    return ExtractedDocument(doc_id, doc_id, "pdf", "ok", chunks=chunks)


# ------------------------------------------------------------------ self-match exclusion
def test_single_document_never_matches_itself(embedder):
    doc = _doc("only.pdf", ["Alpha beta gamma delta epsilon zeta eta theta.", "Alpha beta gamma delta epsilon zeta eta theta."])
    res = compute_peer_similarity([doc], embedder, MCFG).results["only.pdf"]
    assert res.matches == [] and res.peer_similarity_percentage == 0.0


def test_identical_text_in_two_documents_is_100_percent_for_both(embedder):
    text = ["The committee approved the revised budget after a long and careful discussion of costs."]
    a, b = _doc("a.pdf", text), _doc("b.pdf", text)
    out = compute_peer_similarity([a, b], embedder, MCFG).results
    assert out["a.pdf"].peer_similarity_percentage == out["b.pdf"].peer_similarity_percentage == 100.0
    assert out["a.pdf"].matches[0].matched_chunk.doc_id == "b.pdf"


# ------------------------------------------------------------------ index backends
def test_flat_hnsw_and_numpy_backends_agree_on_top_hit(monkeypatch):
    rng = np.random.default_rng(0)
    data = rng.normal(size=(200, 32)).astype("float32")
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    queries = data[:20]
    flat = VectorIndex(32, "flat"); flat.add(data)
    hnsw = VectorIndex(32, "hnsw"); hnsw.add(data)
    monkeypatch.setattr("integrity.vector_index.faiss", None)
    numpy_idx = VectorIndex(32, "flat"); numpy_idx.add(data)
    (s1, i1), (s2, i2), (s3, i3) = flat.search(queries, 3), hnsw.search(queries, 3), numpy_idx.search(queries, 3)
    assert (i1[:, 0] == i3[:, 0]).all() and np.allclose(s1, s3, atol=1e-5)
    assert (i1[:, 0] == i2[:, 0]).mean() >= 0.95        # approximate index: allow rare disagreement


# ------------------------------------------------------------------ truncation is detected, not silent
def test_overlong_chunk_is_recorded_as_truncated(tmp_path):
    ledger = ExceptionLedger(path=tmp_path / "l.jsonl")
    old = set_ledger(ledger)
    try:
        emb = Embedder(MCFG.embedding_model)
        emb.encode([" ".join(["word"] * 400)])
    finally:
        set_ledger(old)
    assert emb.n_truncated == 1 and ledger.by_severity(RECOVERED)


# ------------------------------------------------------------------ boilerplate filter
def test_template_filter_removes_only_the_shared_case_prompt(analysis):
    filtered, _ = analysis
    prompt_words = set(re.findall(r"[a-z0-9]+", C.CASE_PROMPT.lower()))
    for doc in filtered:
        for sentence in doc.template_sentences:
            assert set(re.findall(r"[a-z0-9]+", sentence.lower())) <= prompt_words, (doc.doc_id, sentence)


def test_scenario4_independent_answers_are_not_flagged_but_naive_scoring_would_flag_them(sample_run, analysis, embedder):
    docs, _ = sample_run
    _, filtered_analysis = analysis
    naive = compute_peer_similarity(docs, embedder, MCFG).results            # no template filter
    independent = ["case_beta.pdf", "case_gamma.pdf", "case_delta.pdf", "case_epsilon.docx", "case_zeta.docx",
                   "case_ai_generated.docx"]
    for name in independent:
        assert filtered_analysis.results[name].peer_similarity_percentage == 0.0, name
    assert min(naive[n].peer_similarity_percentage for n in independent) > 30     # the problem the filter solves


def test_template_share_reports_discounted_fraction(analysis):
    filtered, _ = analysis
    beta = next(d for d in filtered if d.doc_id == "case_beta.pdf")
    assert 0.3 < template_share(beta) < 0.6


# ------------------------------------------------------------------ the scenarios
def test_scenario1_cross_modal_match_found_with_page_and_timestamp(analysis):
    _, result = analysis
    video = result.results["pitch_crossmodal.mp4"]
    best = max(video.matches, key=lambda m: m.score)
    assert best.matched_chunk.doc_id in ("case_alpha.pdf", "case_alpha_copy.pdf")
    assert best.matched_chunk.page == 2 and best.score >= 0.9 and best.is_cross_modal
    assert best.query_chunk.start_s is not None and best.query_chunk.end_s is not None


def test_scenario2_paraphrase_detected_by_embeddings_but_not_by_word_overlap(analysis):
    _, result = analysis
    res = result.results["urban_agri_reworded.docx"]
    assert "urban_agri_source.docx" in res.matched_docs and res.matched_docs["urban_agri_source.docx"] >= 0.75
    words = lambda pages: set(re.findall(r"[a-z']+", " ".join(p for pg in pages for p in pg).lower()))
    a, b = words(C.URBAN_SOURCE), words(C.URBAN_REWORDED)
    assert len(a & b) / len(a | b) < 0.30                                     # naive Jaccard would miss this


def test_exact_copy_is_100_percent(analysis):
    _, result = analysis
    assert result.results["case_alpha.pdf"].peer_similarity_percentage == 100.0
    assert result.results["case_alpha_copy.pdf"].peer_similarity_percentage == 100.0


def test_no_false_peer_matches_on_the_sample_set(analysis):
    """Only the documents the manifest says share content may have any peer match."""
    import json
    manifest = json.loads((Path(__file__).resolve().parents[2] / "sample_submissions" / "dataset_manifest.json").read_text(encoding="utf-8"))
    expected = set(manifest["expected_flag_documents"]["peer"])
    _, result = analysis
    flagged = {d for d, r in result.results.items() if r.matches}
    assert flagged == expected, f"unexpected: {flagged - expected}, missed: {expected - flagged}"


def test_template_fraction_rule_and_min_batch():
    from dataclasses import replace
    from integrity.boilerplate import TemplateModel
    from integrity.config import MatchConfig
    from integrity.models import ExtractedDocument

    def doc(i):
        d = ExtractedDocument(doc_id=f"d{i}.pdf", path=f"d{i}.pdf", kind="pdf", status="ok")
        d.units = []
        d.chunks = [object()]   # `usable` only needs a non-empty chunk list here
        return d

    cfg = MatchConfig()
    docs = [doc(i) for i in range(10)]
    m = TemplateModel(docs, cfg)
    assert m.n_written == 10 and m.active
    assert m.min_docs_required == max(cfg.template_min_docs, 5)   # ceil(0.45*10) = 5
    assert not TemplateModel(docs[:7], cfg).active                 # below template_min_batch
    assert TemplateModel(docs, replace(cfg, template_min_fraction=0.9)).min_docs_required == 9


def _semantic_batch():
    """5 written docs: 3 contain the (reworded) prompt, 2 share a copied answer sentence."""
    import re, zlib
    import numpy as np
    from integrity.models import ExtractedDocument, Unit

    class Hash:
        def encode(self, texts):
            out = np.zeros((len(texts), 256), dtype="float32")
            for i, t in enumerate(texts):
                for w in re.findall(r"[a-z]+", t.lower()):
                    out[i, zlib.crc32(w.encode()) % 256] += 1
            return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

    prompt_a = "Limit your answer to two pages and explain the main causes of the decline in profit."
    prompt_b = "Explain the main causes of the decline in profit and limit your answer to two pages."   # same meaning, other order
    copied = "We recommend acquiring the frame supplier to control the most volatile input cost over time."
    own = ["Customers in the northern region prefer lightweight commuter models with simple gearing and low upkeep.",
           "Warehouse capacity is limited during the autumn peak so staggered deliveries are needed for stability.",
           "Our survey suggests that financing options would increase sales to students and first-time buyers.",
           "Repair workshops could become a steady revenue stream if staffed with trained part-time mechanics.",
           "Seasonal discounts should be limited because they teach customers to wait for lower prices each year.",
           "A loyalty scheme tied to servicing visits would raise repeat purchases without hurting margins at all."]
    texts = [[prompt_a, own[0]], [prompt_b, own[1], copied], [prompt_a, own[2], copied], [own[3]], [own[4], own[5]]]
    docs = []
    for i, ss in enumerate(texts):
        d = ExtractedDocument(doc_id=f"d{i}.pdf", path="x", kind="pdf", status="ok")
        d.units = [Unit(text=s, page=1) for s in ss]
        d.chunks = [object()]
        docs.append(d)
    return docs, Hash()


def test_semantic_check_flags_reworded_prompt_but_not_a_copy_shared_by_two():
    from integrity.boilerplate import TemplateModel
    from integrity.config import MatchConfig
    docs, emb = _semantic_batch()
    cfg = MatchConfig()
    m = TemplateModel(docs, cfg, emb)
    assert not m.active                                        # lexical filter is off in a 5-document batch...
    assert ("d0.pdf", 0) in m.semantic_flags and ("d1.pdf", 0) in m.semantic_flags and ("d2.pdf", 0) in m.semantic_flags   # ...semantic still finds it
    assert ("d1.pdf", 2) not in m.semantic_flags and ("d2.pdf", 2) not in m.semantic_flags   # a sentence in only 2 of 5 documents is kept (could be a copy)
    assert not TemplateModel(docs, MatchConfig(template_semantic=False), emb).semantic_flags   # switch works


def test_semantic_check_is_skipped_for_large_batches():
    from integrity.boilerplate import TemplateModel
    from integrity.config import MatchConfig
    docs, emb = _semantic_batch()
    assert not TemplateModel(docs, MatchConfig(template_semantic_max_batch=5), emb).semantic_flags
