"""Turn the analysis results into per-document JSON + Markdown reports and a batch summary.

Every number in a report can be traced to text: matches carry the exact passages, their page or timestamp and the
cosine score. Explanations are written in plain sentences so a reviewer does not have to decode the scores.
"""
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .ai_detect import AIResult
from .boilerplate import template_share
from .config import MatchConfig
from .error_tracking import track_exception
from .external import DocExternalResult
from .models import ExtractedDocument
from .peer import DocPeerResult

LOW_BELOW, HIGH_FROM = 20.0, 50.0           # risk bands (0-100 scale)
AI_WEIGHT = 0.7                             # AI probability counts less than a located copy: it is a weaker kind of evidence
MAX_EXCERPT = 400


def safe_name(doc_id: str) -> str:
    return re.sub(r"[^\w.\- ]", "_", doc_id)


def excerpt(text: str, n: int = MAX_EXCERPT) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def risk_level(score: Optional[float]) -> str:
    if score is None:
        return "not_assessed"
    return "high" if score >= HIGH_FROM else "medium" if score >= LOW_BELOW else "low"


def total_risk(peer_pct: float, ext_pct: float, ai_prob: float, ai_reliable: bool) -> float:
    """Highest single signal wins (a document copied 100% is high risk even if it is not AI-like).
    AI probability is down-weighted (x0.7) and, for very short documents, halved again."""
    ai_part = 100.0 * ai_prob * AI_WEIGHT * (1.0 if ai_reliable else 0.5)
    return round(min(100.0, max(peer_pct, ext_pct, ai_part)), 1)


def _loc(chunk) -> str:
    return chunk.location_label()


def build_report(doc: ExtractedDocument, peer: Optional[DocPeerResult], ext: Optional[DocExternalResult],
                 ai: Optional[AIResult], match_cfg: MatchConfig, run_info: dict) -> dict:
    """Assemble one document's report (schema = the brief's, plus status/warnings/boilerplate/external fields)."""
    report: dict = {"document_id": doc.doc_id, "file_type": doc.kind, "status": doc.status, "warnings": list(doc.warnings)}
    if not doc.usable:
        report.update({
            "total_integrity_risk": None, "risk_level": "not_assessed",
            "scores": {"peer_similarity_percentage": None, "external_similarity_percentage": None, "ai_generated_probability": None},
            "peer_matches": [], "multimodal_matches": [], "external_matches": [],
            "explanations": [f"This file could not be analysed and was NOT scored (status: {doc.status}). Reason: {doc.reason or 'unknown'}. "
                             "A missing score means 'not assessed', not 'clean'; the file should be reviewed manually."],
        })
        return report

    peer = peer or DocPeerResult(doc.doc_id)
    ext = ext or DocExternalResult(doc.doc_id)
    ai = ai or AIResult(doc.doc_id)
    thr = match_cfg.similarity_threshold

    peer_matches, multimodal = [], []
    for m in peer.matches:
        for hit in peer.top_hits.get(m.query_chunk.chunk_id, []):
            if hit.score < thr:
                continue                                    # every other document above threshold, not just the best one
            entry = {
                "chunk_id": hit.query_chunk.chunk_id, "location": _loc(hit.query_chunk), "text": excerpt(hit.query_chunk.text),
                "matched_document_id": hit.matched_chunk.doc_id, "matched_chunk_id": hit.matched_chunk.chunk_id,
                "matched_location": _loc(hit.matched_chunk), "matched_text": excerpt(hit.matched_chunk.text),
                "similarity_score": round(hit.score, 4),
                "lexical_overlap_jaccard": round(_jaccard(hit.query_chunk.text, hit.matched_chunk.text), 3),
            }
            if hit.matched_chunk.modality == "video" or hit.query_chunk.modality == "video":
                entry["matched_timestamp"] = (_loc(hit.matched_chunk) if hit.matched_chunk.modality == "video" else None)
                entry["this_timestamp"] = (_loc(hit.query_chunk) if hit.query_chunk.modality == "video" else None)
                entry["cross_modal"] = hit.is_cross_modal
                multimodal.append(entry)
            peer_matches.append(entry)          # multimodal_matches is the video-involving subset of peer_matches
    peer_matches.sort(key=lambda e: -e["similarity_score"])
    multimodal.sort(key=lambda e: -e["similarity_score"])

    ext_matches = [{"chunk_id": m.chunk_id, "location": m.location, "text": excerpt(m.matched_text), "source": m.source,
                    "source_title": m.title, "source_url": m.url, "reference_text": excerpt(m.reference_text),
                    "similarity_score": m.score} for m in ext.matches]

    risk = total_risk(peer.peer_similarity_percentage, ext.external_similarity_percentage, ai.probability, ai.reliable)
    report.update({
        "total_integrity_risk": risk, "risk_level": risk_level(risk),
        "scores": {"peer_similarity_percentage": peer.peer_similarity_percentage,
                   "external_similarity_percentage": ext.external_similarity_percentage,
                   "ai_generated_probability": ai.probability},
        "peer_matches": peer_matches, "multimodal_matches": multimodal, "external_matches": ext_matches,
        "matched_documents": {k: round(v, 4) for k, v in sorted(peer.matched_docs.items(), key=lambda kv: -kv[1])},
        "ai_detail": {"reliable": ai.reliable, "note": ai.note, "window_probabilities": ai.window_probabilities,
                      "flagged_windows": ai.flagged_windows},
        "boilerplate": {"words_removed": doc.stats.get("template_words_removed", 0),
                        "share_of_text": round(template_share(doc), 3),
                        "examples": [excerpt(s, 160) for s in doc.template_sentences[:3]]},
        "external_sources": {"used": ext.sources_used, "failures": ext.online_failures},
        "stats": {k: v for k, v in doc.stats.items() if isinstance(v, (int, float, str))},
    })
    report["explanations"] = explain(report, doc, peer, ext, ai, thr)
    return report


def _jaccard(a: str, b: str) -> float:
    wa, wb = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    return len(wa & wb) / len(wa | wb) if wa | wb else 0.0


def explain(report: dict, doc, peer, ext, ai, thr: float) -> List[str]:
    out = []
    s = report["scores"]
    out.append(f"Overall integrity risk {report['total_integrity_risk']}/100 ({report['risk_level']}); it is the strongest of the three signals "
               f"(peer {s['peer_similarity_percentage']}%, external {s['external_similarity_percentage']}%, AI {s['ai_generated_probability']:.2f} x0.7).")
    if peer.matched_docs:
        docs = ", ".join(f"{d} (best score {v:.2f})" for d, v in sorted(peer.matched_docs.items(), key=lambda kv: -kv[1]))
        out.append(f"Peer similarity: {s['peer_similarity_percentage']}% of this document's words ({peer.matched_words} of {peer.scored_words}) "
                   f"closely match text in other submissions: {docs}. This percentage describes THIS document only; a longer document that "
                   f"contains a short copied passage can score lower than the short one.")
        paraphrase = [m for m in report["peer_matches"] if m["lexical_overlap_jaccard"] < 0.5 and m["similarity_score"] >= thr]
        if paraphrase:
            out.append(f"{len(paraphrase)} matched passage(s) share the same meaning but few identical words (word overlap below 50%): "
                       "typical of paraphrasing / reworded copying rather than a verbatim copy.")
        if report["multimodal_matches"]:
            ts = report["multimodal_matches"][0]
            when = ts.get("matched_timestamp") or ts.get("this_timestamp")
            out.append(f"Cross-format match: the strongest involves a video transcript (score {ts['similarity_score']:.2f}"
                       + (f", video time {when}" if when else "") + ").")
    else:
        out.append("Peer similarity: no passage reached the match threshold "
                   f"({thr:.2f}) against any other submission (closest chunk score {peer.max_score:.2f}).")
    b = report["boilerplate"]
    if b["words_removed"]:
        out.append(f"Boilerplate discounted: {b['words_removed']} words ({100*b['share_of_text']:.0f}% of the text) appear in a large share of the batch "
                   "(shared prompt / template text) and were excluded from matching, so they do not raise the score.")
    if ext.matches:
        titles = sorted({f"{m.title} ({m.source})" for m in ext.matches})
        out.append(f"External similarity: {s['external_similarity_percentage']}% of the text closely matches published reference material: {', '.join(titles[:4])}.")
    else:
        online = [x for x in ext.sources_used if x != "local_kb"]
        out.append("External similarity: no close match in the offline reference library"
                   + (" or the online sources searched (" + ", ".join(online) + ")." if online else " (online sources were not used)."))
    if ext.online_failures:
        out.append("Note: some online sources were unavailable (" + "; ".join(sorted(set(ext.online_failures))[:2]) + "), so external coverage may be incomplete.")
    if ai.note and not ai.reliable and not ai.window_probabilities:
        out.append(f"AI estimate not available: {ai.note}.")
    else:
        out.append(f"AI-generated probability {ai.probability:.2f}. This is a statistical estimate trained on 2022-era ChatGPT text; a HIGH value is a "
                   "reason to look closer, a LOW value does not prove human authorship (newer models can score low)."
                   + (f" ({ai.note})" if ai.note else ""))
    for w in doc.warnings[:3]:
        out.append(f"Processing note: {w}")
    return out


def render_markdown(r: dict) -> str:
    L = [f"# Integrity report: {r['document_id']}", ""]
    if r["total_integrity_risk"] is None:
        L += [f"**Status:** {r['status']}  |  **Risk:** not assessed", ""] + [f"- {e}" for e in r["explanations"]]
        return "\n".join(L) + "\n"
    s = r["scores"]
    L += [f"**Risk: {r['total_integrity_risk']}/100 ({r['risk_level'].upper()})**  |  file type: {r['file_type']}  |  status: {r['status']}", "",
          "| Signal | Value |", "|---|---|",
          f"| Peer similarity (this document vs the rest of the batch) | {s['peer_similarity_percentage']}% |",
          f"| External similarity (published material) | {s['external_similarity_percentage']}% |",
          f"| AI-generated probability | {s['ai_generated_probability']:.2f} |", "", "## Why", ""]
    L += [f"- {e}" for e in r["explanations"]]

    def section(title, rows, a_key, extra):
        if not rows:
            return
        L.extend(["", f"## {title}", ""])
        for i, m in enumerate(rows[:20], 1):
            L.append(f"**{i}. {a_key(m)}**  score {m['similarity_score']:.2f}")
            L.extend(extra(m))
            L.append("")
        if len(rows) > 20:
            L.append(f"_…and {len(rows) - 20} more (see the JSON report)._")

    section("Peer matches (text vs text)", [m for m in r["peer_matches"] if "matched_timestamp" not in m],
            lambda m: f"{m['location']} ↔ {m['matched_document_id']} ({m['matched_location']})",
            lambda m: [f"> this document: {m['text']}", f"> matched text: {m['matched_text']}", f"> word overlap (Jaccard): {m['lexical_overlap_jaccard']}"])
    section("Cross-format / video matches", r["multimodal_matches"],
            lambda m: f"{m['location']} ↔ {m['matched_document_id']} ({m['matched_location']})",
            lambda m: [f"> this document: {m['text']}", f"> matched text: {m['matched_text']}"]
            + ([f"> matched video timestamp: {m['matched_timestamp']}"] if m.get("matched_timestamp") else []))
    section("External matches", r["external_matches"],
            lambda m: f"{m['location']} ↔ {m['source_title']} [{m['source']}] {m['source_url']}",
            lambda m: [f"> this document: {m['text']}", f"> reference: {m['reference_text']}"])
    if r["ai_detail"]["flagged_windows"]:
        L += ["", "## Passages the AI estimator found most machine-like", ""]
        L += [f"- {w['location']}: P(AI) {w['probability']:.2f} - “{w['excerpt']}…”" for w in r["ai_detail"]["flagged_windows"][:5]]
    if r["boilerplate"]["words_removed"]:
        L += ["", "## Boilerplate discounted (not counted as similarity)", ""]
        L += [f"- “{e}”" for e in r["boilerplate"]["examples"]]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ summary
def build_summary(reports: List[dict], peer_results: Dict[str, DocPeerResult], run_info: dict, match_cfg: MatchConfig) -> dict:
    edges = {}
    for doc_id, res in peer_results.items():
        for other, score in res.matched_docs.items():
            key = tuple(sorted((doc_id, other)))
            edges[key] = max(edges.get(key, 0.0), score)
    return {
        "run": run_info,
        "n_documents": len(reports),
        "n_assessed": sum(r["total_integrity_risk"] is not None for r in reports),
        "n_not_assessed": sum(r["total_integrity_risk"] is None for r in reports),
        "risk_counts": {lvl: sum(r["risk_level"] == lvl for r in reports) for lvl in ("high", "medium", "low", "not_assessed")},
        "documents": [{"document_id": r["document_id"], "risk": r["total_integrity_risk"], "level": r["risk_level"],
                       "peer": r["scores"]["peer_similarity_percentage"], "external": r["scores"]["external_similarity_percentage"],
                       "ai": r["scores"]["ai_generated_probability"], "status": r["status"]} for r in reports],
        "matched_pairs": [{"a": a, "b": b, "score": round(s, 4)} for (a, b), s in sorted(edges.items(), key=lambda kv: -kv[1])],
        "threshold": match_cfg.similarity_threshold,
    }


def render_summary_md(s: dict, ledger_counts: Dict[str, int], matrix_limit: int = 30) -> str:
    L = ["# Batch summary", "",
         f"{s['n_documents']} files: {s['n_assessed']} assessed, {s['n_not_assessed']} not assessed (corrupted / empty / silent / unsupported). "
         f"Risk: {s['risk_counts']['high']} high, {s['risk_counts']['medium']} medium, {s['risk_counts']['low']} low.",
         f"Match threshold (cosine): {s['threshold']}. Peer % describes each row's own document, so a pair can show different percentages.", "",
         "| Document | Risk | Level | Peer % | External % | AI prob. | Status |", "|---|---|---|---|---|---|---|"]
    for d in sorted(s["documents"], key=lambda d: (-(d["risk"] if d["risk"] is not None else -1), d["document_id"])):
        f = lambda v, fmt: "n/a" if v is None else fmt.format(v)
        L.append(f"| {d['document_id']} | {f(d['risk'], '{:.1f}')} | {d['level']} | {f(d['peer'], '{:.1f}')} | {f(d['external'], '{:.1f}')} | "
                 f"{f(d['ai'], '{:.2f}')} | {d['status']} |")
    L += ["", "## Matched document pairs (best chunk score)", ""]
    L += [f"- {p['a']} ↔ {p['b']}: {p['score']:.2f}" for p in s["matched_pairs"]] or ["- none"]
    ids = [d["document_id"] for d in s["documents"] if d["risk"] is not None]
    if 1 < len(ids) <= matrix_limit:
        score = {(p["a"], p["b"]): p["score"] for p in s["matched_pairs"]}
        score.update({(p["b"], p["a"]): p["score"] for p in s["matched_pairs"]})
        L += ["", "## Pairwise matrix (blank = below threshold)", "", "| | " + " | ".join(f"{i+1}" for i in range(len(ids))) + " |",
              "|---|" + "---|" * len(ids)]
        for i, a in enumerate(ids):
            L.append(f"| {i+1}. {a} | " + " | ".join("" if a == b else (f"{score[(a, b)]:.2f}" if (a, b) in score else "·") for b in ids) + " |")
    elif len(ids) > matrix_limit:
        L += ["", f"_Matrix omitted ({len(ids)} documents); see `matched_pairs` in summary.json._"]
    if ledger_counts:
        L += ["", "## Processing events", "", "| Severity | Count |", "|---|---|"] + [f"| {k} | {v} |" for k, v in ledger_counts.items()]
    return "\n".join(L) + "\n"


def _safe_write(path: Path, text: str) -> None:
    """Write UTF-8 text; a failure on one file is recorded and must not lose the other reports."""
    try:
        path.write_text(text, encoding="utf-8")
    except Exception as e:
        track_exception("reporting.write", e, "unexpected", note=str(path))


def write_all(out_dir: Path, reports: List[dict], summary: dict, ledger_counts: Dict[str, int]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in reports:
        base = safe_name(r["document_id"])
        _safe_write(out_dir / f"{base}.json", json.dumps(r, indent=2, ensure_ascii=False))
        _safe_write(out_dir / f"{base}.md", render_markdown(r))
    _safe_write(out_dir / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
    _safe_write(out_dir / "summary.md", render_summary_md(summary, ledger_counts))
    try:
        with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:    # utf-8-sig: Excel opens it correctly
            w = csv.writer(f)
            w.writerow(["document_id", "risk", "level", "peer_pct", "external_pct", "ai_probability", "status"])
            for d in summary["documents"]:
                w.writerow([d["document_id"], d["risk"], d["level"], d["peer"], d["external"], d["ai"], d["status"]])
    except Exception as e:
        track_exception("reporting.write", e, "unexpected", note="summary.csv")
