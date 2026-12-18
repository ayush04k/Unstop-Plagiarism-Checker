#!/usr/bin/env python
"""Submission integrity check.   python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports"""
import argparse
import logging
import os
import sys
import warnings

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")        # quiet model-loading progress bars
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from dataclasses import replace
from pathlib import Path

from integrity.config import AIConfig, ExternalConfig, IngestConfig, MatchConfig


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Multimodal submission integrity & plagiarism detection (PDF / DOCX / MP4).")
    ap.add_argument("--input_dir", required=True, help="folder with the submissions")
    ap.add_argument("--output_dir", default="./reports", help="where JSON/Markdown reports are written (default ./reports)")
    ap.add_argument("--whisper_model", default=None, help="speech model: tiny | base | small (default) | medium ...")
    ap.add_argument("--embedding_model", default=None, help="sentence-transformers model (default all-MiniLM-L6-v2)")
    ap.add_argument("--threshold", type=float, default=None, help="cosine similarity needed to call two passages a match (default 0.75)")
    ap.add_argument("--index", choices=["flat", "hnsw"], default=None, help="vector index: exact (flat) or approximate (hnsw)")
    ap.add_argument("--offline", action="store_true", help="skip online reference search; use only the offline reference library")
    ap.add_argument("--online_budget_s", type=float, default=None, help="max seconds spent on online search per run (default 180)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):                  # Windows consoles default to cp1252; never crash on a character
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = parse_args(argv)
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    in_dir = Path(args.input_dir)
    if not in_dir.is_dir():
        print(f"error: input directory not found: {in_dir}", file=sys.stderr)
        return 2
    ing, match, ext, ai = IngestConfig(), MatchConfig(), ExternalConfig(), AIConfig()
    if args.whisper_model:
        ing = replace(ing, whisper_model=args.whisper_model)
    if args.embedding_model:
        match = replace(match, embedding_model=args.embedding_model)
    if args.threshold is not None:
        match = replace(match, similarity_threshold=args.threshold)
        ext = replace(ext, similarity_threshold=args.threshold)
    if args.index:
        match = replace(match, index_type=args.index)
    if args.offline:
        ext = replace(ext, online=False)
    if args.online_budget_s is not None:
        ext = replace(ext, max_online_seconds=args.online_budget_s)
    from integrity.pipeline import run_pipeline
    result = run_pipeline(in_dir, Path(args.output_dir), ing, match, ext, ai)
    s = result.summary
    print(f"\nDone in {s['run']['seconds']}s. {s['n_documents']} files: {s['n_assessed']} assessed, {s['n_not_assessed']} not assessed. "
          f"Risk: {s['risk_counts']['high']} high / {s['risk_counts']['medium']} medium / {s['risk_counts']['low']} low.")
    print(f"Reports: {Path(args.output_dir).resolve()}  (open summary.md first)")
    unexpected = result.ledger.by_severity("unexpected")
    if unexpected:
        print(f"WARNING: {len(unexpected)} unexpected internal error(s) were recorded; see exceptions.jsonl", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
