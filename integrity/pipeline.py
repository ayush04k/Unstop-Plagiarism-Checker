"""End-to-end orchestration: ingest -> boilerplate filter -> peer -> external -> AI -> reports.

Each stage is isolated: if one fails, the run continues with that signal marked unavailable (and the failure is in the
exception ledger). A single bad file or a single failed stage can never stop the batch.
"""
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from .ai_detect import AIEstimator, AIResult
from .boilerplate import apply_template_filter
from .config import AIConfig, ExternalConfig, IngestConfig, MatchConfig
from .embedding import Embedder
from .error_tracking import ExceptionLedger, get_ledger, set_ledger, track_exception
from .external import DocExternalResult, ExternalEngine
from .ingest import ingest_directory
from .peer import DocPeerResult, compute_peer_similarity
from .reporting import build_report, build_summary, write_all


@dataclass
class RunResult:
    reports: List[dict]
    summary: dict
    ledger: ExceptionLedger


def run_pipeline(input_dir: Path, output_dir: Path, ingest_cfg: IngestConfig, match_cfg: MatchConfig,
                 ext_cfg: ExternalConfig, ai_cfg: AIConfig, embedder: Optional[Embedder] = None,
                 log=print) -> RunResult:
    t0 = time.time()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_ledger(ExceptionLedger(output_dir / "exceptions.jsonl"))
    ledger = get_ledger()
    embedder = embedder or Embedder(match_cfg.embedding_model, match_cfg.batch_size)

    log(f"[1/5] Ingesting files from {input_dir} ...")
    docs = ingest_directory(Path(input_dir), ingest_cfg)
    log(f"      {len(docs)} files, {sum(d.usable for d in docs)} usable")

    log("[2/5] Removing shared boilerplate ...")
    try:
        docs = apply_template_filter(docs, match_cfg, ingest_cfg, embedder=embedder)
    except Exception as e:
        track_exception("pipeline.boilerplate", e, "unexpected")
        log("      boilerplate filter failed; continuing without it")

    log("[3/5] Peer similarity ...")
    try:
        peer = compute_peer_similarity(docs, embedder, match_cfg)
        peer_results, backend = peer.results, peer.index_backend
    except Exception as e:
        track_exception("pipeline.peer", e, "unexpected")
        peer_results, backend = {}, "failed"
        log("      peer stage failed; peer scores unavailable")

    log("[4/5] External similarity (offline library" + (" + online sources" if ext_cfg.online else "") + ") ...")
    try:
        engine = ExternalEngine(ext_cfg, ingest_cfg, embedder)
        ext_results = engine.analyze(docs)
        ext_status = engine.status
    except Exception as e:
        track_exception("pipeline.external", e, "unexpected")
        ext_results, ext_status = {}, {"error": str(e)}

    log("[5/5] AI-generation estimate ...")
    try:
        ai_results = AIEstimator(ai_cfg).estimate(docs)
    except Exception as e:
        track_exception("pipeline.ai", e, "unexpected")
        ai_results = {}

    run_info = {"embedding_model": match_cfg.embedding_model, "whisper_model": ingest_cfg.whisper_model,
                "similarity_threshold": match_cfg.similarity_threshold, "index_backend": backend,
                "online_external": ext_cfg.online, "external_source_status": ext_status,
                "seconds": round(time.time() - t0, 1)}
    reports = []
    for d in docs:
        try:
            reports.append(build_report(d, peer_results.get(d.doc_id), ext_results.get(d.doc_id), ai_results.get(d.doc_id), match_cfg, run_info))
        except Exception as e:                      # a report bug must not hide the other documents
            track_exception("pipeline.report", e, "unexpected", d.doc_id)
            reports.append({"document_id": d.doc_id, "file_type": d.kind, "status": "report_error", "warnings": [],
                            "total_integrity_risk": None, "risk_level": "not_assessed",
                            "scores": {"peer_similarity_percentage": None, "external_similarity_percentage": None, "ai_generated_probability": None},
                            "peer_matches": [], "multimodal_matches": [], "external_matches": [],
                            "explanations": [f"Report generation failed ({type(e).__name__}); see exceptions.jsonl."]})
    counts = {}
    for rec in ledger.records:
        counts[rec["severity"]] = counts.get(rec["severity"], 0) + 1
    summary = build_summary(reports, peer_results, run_info, match_cfg)
    write_all(output_dir, reports, summary, counts)
    run_info["seconds"] = round(time.time() - t0, 1)
    return RunResult(reports, summary, ledger)
