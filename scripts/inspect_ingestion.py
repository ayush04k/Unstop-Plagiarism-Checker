"""Debug helper: run ingestion only and print what each file produced.

python scripts/inspect_ingestion.py sample_submissions            # status table
python scripts/inspect_ingestion.py sample_submissions --show case_alpha.pdf
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from integrity.config import IngestConfig  # noqa: E402
from integrity.ingest import ingest_directory  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir")
    ap.add_argument("--show", help="print every chunk of this file")
    ap.add_argument("--whisper_model", default="small")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    docs = ingest_directory(Path(args.input_dir), IngestConfig(whisper_model=args.whisper_model))
    print(f"{'file':28} {'status':17} {'chunks':>6} {'words':>6}  note")
    for d in docs:
        note = d.reason or "; ".join(d.warnings)
        print(f"{d.doc_id:28} {d.status:17} {len(d.chunks):>6} {d.stats.get('n_words', 0):>6}  {note}")
    if args.show:
        for d in docs:
            if d.doc_id == args.show:
                print(f"\nremoved header/footer lines: {d.stats.get('removed_header_footer_lines')}\n")
                for c in d.chunks:
                    print(f"[{c.chunk_id}] {c.location_label()} ({c.n_words} words)\n  {c.text}\n")


if __name__ == "__main__":
    main()
