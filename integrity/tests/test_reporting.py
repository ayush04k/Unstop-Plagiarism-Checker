"""Reports, risk score and the command-line entry point."""
import json
import shutil
from pathlib import Path

import run_integrity_check
from integrity.config import MatchConfig
from integrity.models import ExtractedDocument
from integrity.reporting import build_report, render_markdown, risk_level, safe_name, total_risk

ROOT = Path(__file__).resolve().parent.parent.parent


def test_risk_is_strongest_signal_with_discounted_ai():
    assert total_risk(100, 0, 0.0, True) == 100.0
    assert total_risk(0, 66.2, 0.0, True) == 66.2
    assert total_risk(10, 5, 0.9, True) == 63.0          # AI 0.9 x 100 x 0.7
    assert total_risk(10, 5, 0.9, False) == 31.5         # unreliable (short) document: halved again
    assert risk_level(None) == "not_assessed" and risk_level(19.9) == "low" and risk_level(20) == "medium" and risk_level(50) == "high"


def test_failed_document_is_not_assessed_not_clean():
    doc = ExtractedDocument(doc_id="bad.pdf", path="bad.pdf", kind="pdf", status="failed", reason="file is empty (0 bytes)")
    r = build_report(doc, None, None, None, MatchConfig(), {})
    assert r["total_integrity_risk"] is None and r["risk_level"] == "not_assessed"
    assert r["scores"]["peer_similarity_percentage"] is None
    assert "NOT scored" in r["explanations"][0] and "empty" in r["explanations"][0]
    assert "Risk:** not assessed" in render_markdown(r)


def test_safe_name_keeps_extension_and_drops_odd_characters():
    assert safe_name("a b&c#.pdf") == "a b_c_.pdf"


def test_cli_rejects_missing_input_dir(tmp_path):
    assert run_integrity_check.main(["--input_dir", str(tmp_path / "nope"), "--output_dir", str(tmp_path / "o")]) == 2


def test_cli_end_to_end_on_small_mixed_batch(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    # 9 written files so the boilerplate filter is active (it is off below 8: see MatchConfig.template_min_batch)
    for name in ("case_alpha.pdf", "case_alpha_copy.pdf", "case_beta.pdf", "case_gamma.pdf", "case_delta.pdf", "case_epsilon.docx",
                 "case_zeta.docx", "case_ai_generated.docx", "urban_agri_source.docx", "empty_zero_byte.pdf", "corrupt_not_a_docx.docx"):
        shutil.copy(ROOT / "sample_submissions" / name, src / name)
    out = tmp_path / "out"
    assert run_integrity_check.main(["--input_dir", str(src), "--output_dir", str(out), "--offline"]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_documents"] == 11 and summary["n_not_assessed"] == 2
    pairs = {frozenset((p["a"], p["b"])) for p in summary["matched_pairs"]}
    assert frozenset(("case_alpha.pdf", "case_alpha_copy.pdf")) in pairs
    alpha = json.loads((out / "case_alpha.pdf.json").read_text(encoding="utf-8"))
    assert set(alpha) >= {"document_id", "total_integrity_risk", "scores", "peer_matches", "multimodal_matches", "explanations"}
    assert {m["matched_document_id"] for m in alpha["peer_matches"]} == {"case_alpha_copy.pdf"}   # prompt text discounted, no false matches
    assert (out / "case_alpha.pdf.md").read_text(encoding="utf-8").startswith("# Integrity report")
    assert json.loads((out / "empty_zero_byte.pdf.json").read_text(encoding="utf-8"))["total_integrity_risk"] is None


def test_every_text_read_and_write_names_its_encoding():
    """Windows defaults to cp1252, which cannot store characters such as the arrows and ellipses used in reports.
    Linux hides the problem (UTF-8 default), so guard it by scanning the source."""
    import re
    offenders = []
    for path in (ROOT / "integrity").rglob("*.py"):
        if "tests" in path.parts:
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\.(read_text|write_text)\(", line) and "encoding=" not in line:
                offenders.append(f"{path.name}:{n}")
            if re.search(r"\bopen\(", line) and not re.search(r"\"[rwa]?b\"|encoding=", line) and "av.open" not in line and "urlopen" not in line:
                offenders.append(f"{path.name}:{n}")
    assert not offenders, offenders


def test_reports_with_non_latin1_characters_are_written_as_utf8(tmp_path):
    from integrity.reporting import write_all
    r = {"document_id": "a.pdf", "file_type": "pdf", "status": "failed", "warnings": [], "total_integrity_risk": None,
         "risk_level": "not_assessed", "scores": {}, "peer_matches": [], "multimodal_matches": [], "external_matches": [],
         "explanations": ["match \u2194 other file \u2026"]}
    summary = {"documents": [], "matched_pairs": [], "risk_counts": {"high": 0, "medium": 0, "low": 0, "not_assessed": 1},
               "n_documents": 1, "n_assessed": 0, "n_not_assessed": 1, "threshold": 0.75, "run": {}}
    write_all(tmp_path, [r], summary, {})
    assert "\u2194" in (tmp_path / "a.pdf.md").read_bytes().decode("utf-8")
