"""Tests for Task 1. Run:  python -m pytest integrity/tests -q"""
import logging
from pathlib import Path

import pytest

from integrity.chunking import chunk_units
from integrity.config import IngestConfig
from integrity.ingest import ingest_directory, ingest_file
from integrity.models import Unit
from integrity.text_utils import normalize_text, split_sentences, strip_repeated_lines

SAMPLES = Path(__file__).resolve().parents[2] / "sample_submissions"
logging.disable(logging.CRITICAL)


# ------------------------------------------------------------------ pure text functions
def test_normalize_collapses_whitespace_and_fixes_quotes():
    assert normalize_text("A  \u201cquoted\u201d\n word\t here") == 'A "quoted" word here'


def test_normalize_keeps_hyphen_on_line_wrap():
    assert normalize_text("moving in-\nhouse") == "moving in-house"


def test_split_sentences_respects_abbreviations():
    parts = split_sentences("Costs fell, e.g. freight. Margins rose. Dr. Lee agreed.")
    assert parts == ["Costs fell, e.g. freight.", "Margins rose.", "Dr. Lee agreed."]


def test_strip_repeated_lines_removes_running_header_and_footer_only():
    pages = ["Header X\nReal content one.\nPage 1 | Conf", "Header X\nReal content two.\nPage 2 | Conf"]
    cleaned, removed = strip_repeated_lines(pages)
    assert cleaned == ["Real content one.", "Real content two."]
    assert "Header X" in removed


def test_strip_repeated_lines_keeps_unique_edge_lines():
    pages = ["Intro heading\nbody a", "Different heading\nbody b"]
    cleaned, _ = strip_repeated_lines(pages)
    assert cleaned[0].startswith("Intro heading")


# ------------------------------------------------------------------ chunking
def _units(n, page=1, words=10):
    return [Unit(text=" ".join(f"w{i}x{k}" for k in range(words)) + ".", page=page) for i in range(n)]


def test_chunks_never_cross_pages_and_respect_max_words():
    cfg = IngestConfig(max_words=30, overlap_units=1)
    chunks = chunk_units("d", "pdf", _units(6, page=1) + _units(6, page=2), cfg)
    assert {c.page for c in chunks} == {1, 2}
    assert all(c.n_words <= 40 for c in chunks)       # <= max_words plus a possible merged tail


def test_overlap_shares_one_unit_between_neighbours():
    cfg = IngestConfig(max_words=30, overlap_units=1, min_words=1)
    chunks = chunk_units("d", "pdf", _units(6), cfg)
    assert chunks[0].text.split(". ")[-1].rstrip(".") in chunks[1].text


def test_video_chunk_keeps_start_and_end_times():
    units = [Unit("one two three four five six.", start_s=2.0, end_s=4.0),
             Unit("seven eight nine ten eleven twelve.", start_s=4.5, end_s=7.5)]
    (chunk,) = chunk_units("v", "video", units, IngestConfig())
    assert (chunk.start_s, chunk.end_s) == (2.0, 7.5)


# ------------------------------------------------------------------ real files: the scenarios
def test_pdf_has_correct_pages_and_no_header_footer_text():
    doc = ingest_file(SAMPLES / "case_alpha.pdf")
    assert doc.usable and {c.page for c in doc.chunks} == {1, 2}
    assert all("Confidential" not in c.text and "Team Aurora" not in c.text for c in doc.chunks)


def test_cross_modal_paragraph_is_on_page_2():
    doc = ingest_file(SAMPLES / "case_alpha.pdf")
    hit = [c for c in doc.chunks if "vertical integration of the frame supply chain" in c.text]
    assert hit and all(c.page == 2 for c in hit)


def test_docx_pages_come_from_explicit_breaks():
    doc = ingest_file(SAMPLES / "urban_agri_source.docx")
    assert doc.stats["page_basis"] == "explicit_breaks" and {c.page for c in doc.chunks} == {1, 2}


def test_video_transcript_has_timestamps():
    doc = ingest_file(SAMPLES / "pitch_crossmodal.mp4")
    assert doc.usable and "vertical integration" in doc.chunks[0].text
    assert 0.5 < doc.chunks[0].start_s < 3 and 24 < doc.chunks[0].end_s < 29


@pytest.mark.parametrize("name,status", [
    ("empty_zero_byte.pdf", "failed"),
    ("corrupt_not_a_docx.docx", "failed"),
    ("pitch_silent.mp4", "skipped"),
])
def test_scenario3_bad_files_are_reported_not_fatal(name, status):
    doc = ingest_file(SAMPLES / name)
    assert doc.status == status and doc.reason and not doc.usable


def _manifest():
    import json
    return json.loads((SAMPLES / "dataset_manifest.json").read_text(encoding="utf-8"))


def _manifest():
    import json
    return json.loads((SAMPLES / "dataset_manifest.json").read_text(encoding="utf-8"))


def test_whole_directory_survives_bad_files(sample_run):
    docs, _ = sample_run
    assert {d.doc_id for d in docs} == set(_manifest()["documents"])    # every sample file was processed


def test_no_good_file_is_reported_as_failed_or_skipped(sample_run):
    """The 'no false positives' guard: only files the manifest labels 'degraded' may be unusable."""
    docs, _ = sample_run
    degraded = {n for n, m in _manifest()["documents"].items() if "degraded" in m["labels"]}
    wrongly_rejected = [d.doc_id for d in docs if not d.usable and d.doc_id not in degraded]
    wrongly_accepted = [d.doc_id for d in docs if d.usable and d.doc_id in degraded]
    assert wrongly_rejected == [], f"good files rejected: {wrongly_rejected}"
    assert wrongly_accepted == [], f"degraded files accepted: {wrongly_accepted}"


def test_sample_run_produces_no_unexpected_exceptions(sample_run):
    """If this fails, a BUG (not a bad file) was hidden by the catch-all. Fix before submitting."""
    from integrity.error_tracking import UNEXPECTED
    _, ledger = sample_run
    assert ledger.by_severity(UNEXPECTED) == [], ledger.by_severity(UNEXPECTED)[:1]


def test_every_rejected_file_appears_in_the_ledger(sample_run):
    docs, ledger = sample_run
    rejected = {d.doc_id for d in docs if not d.usable}
    assert rejected == {r["doc_id"] for r in ledger.records if r["severity"] == "expected"}


def test_unsupported_extension_and_missing_file_do_not_crash(tmp_path):
    odd = tmp_path / "notes.txt"
    odd.write_text("hello")
    assert ingest_file(odd).status == "skipped"
    assert ingest_file(tmp_path / "ghost.pdf").status == "failed"


# ------------------------------------------------------------------ the exception ledger itself
def test_injected_bug_is_caught_recorded_with_traceback_and_batch_continues(tmp_path, monkeypatch):
    """Simulate a code bug in the PDF extractor: the file fails, the ledger keeps the full traceback."""
    from integrity import ingest as ingest_module
    from integrity.error_tracking import ExceptionLedger, UNEXPECTED, set_ledger

    def boom(path, cfg):
        raise RuntimeError("simulated extractor bug")

    ledger = ExceptionLedger(path=tmp_path / "ledger.jsonl")
    old = set_ledger(ledger)
    try:
        monkeypatch.setattr(ingest_module, "extract_pdf", boom)
        bad = ingest_file(SAMPLES / "case_alpha.pdf")
        good = ingest_file(SAMPLES / "urban_agri_source.docx")        # next file still works
    finally:
        set_ledger(old)

    assert bad.status == "failed" and "unexpected error: RuntimeError" in bad.reason
    assert good.usable
    (record,) = ledger.by_severity(UNEXPECTED)
    assert record["doc_id"] == "case_alpha.pdf" and record["stage"] == "ingest.pdf"
    assert "simulated extractor bug" in record["traceback"] and "boom" in record["traceback"]
    assert (tmp_path / "ledger.jsonl").read_text(encoding="utf-8").count("\n") == 1   # persisted to disk


def test_expected_failures_are_recorded_as_expected_with_cause(tmp_path):
    from integrity.error_tracking import EXPECTED, ExceptionLedger, set_ledger
    ledger = ExceptionLedger(path=tmp_path / "ledger.jsonl")
    old = set_ledger(ledger)
    try:
        ingest_file(SAMPLES / "pitch_silent.mp4")
        ingest_file(SAMPLES / "corrupt_not_a_docx.docx")
        ingest_file(SAMPLES / "empty_zero_byte.pdf")
    finally:
        set_ledger(old)
    assert [r["severity"] for r in ledger.records] == [EXPECTED] * 3
    assert {r["doc_id"] for r in ledger.records} == {"pitch_silent.mp4", "corrupt_not_a_docx.docx",
                                                      "empty_zero_byte.pdf"}


def test_ledger_never_raises_even_if_log_path_is_unwritable():
    from integrity.error_tracking import ExceptionLedger, EXPECTED
    ledger = ExceptionLedger(path=Path("/proc/definitely/not/writable/ledger.jsonl"))
    assert ledger.record("t", ValueError("x"), EXPECTED, doc_id="d") is not None   # memory copy still kept


def test_oversize_file_is_skipped_not_loaded(tmp_path):
    big = tmp_path / "huge.pdf"
    big.write_bytes(b"%PDF-1.4\n" + b"0" * 2048)
    doc = ingest_file(big, IngestConfig(max_file_mb=0))
    assert doc.status == "skipped" and "limit" in doc.reason


def test_video_longer_than_limit_is_skipped_before_transcription(tmp_path):
    import subprocess
    long_clip = tmp_path / "long.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=160x120:r=1:d=100",
                    "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "100", "-c:v", "libx264",
                    "-c:a", "aac", str(long_clip)], check=True)
    doc = ingest_file(long_clip)
    assert doc.status == "skipped" and "90s limit" in doc.reason


def test_missing_video_library_only_fails_video_files(tmp_path, monkeypatch):
    """If `av` cannot be imported the run must continue; the video is reported as failed with an install hint."""
    import builtins
    from integrity.config import IngestConfig
    from integrity.ingest import ingest_file
    real = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", lambda name, *a, **k: (_ for _ in ()).throw(ImportError("no av")) if name == "av" else real(name, *a, **k))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
    doc = ingest_file(clip, IngestConfig())
    assert doc.status in ("failed", "skipped") and "not installed" in (doc.reason or "")
