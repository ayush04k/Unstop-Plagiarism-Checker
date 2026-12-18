"""Ingestion coordinator: any file in -> an ExtractedDocument out. Never raises.

Error policy (see error_tracking.py): every exception caught here is recorded with its full traceback.
  SkipFile / ExtractionError / OSError -> severity "expected"  (the FILE is the problem)
  anything else                        -> severity "unexpected" (a BUG or an unforeseen case: must be fixed)
"""
import logging
import time
import zipfile
from pathlib import Path
from typing import List, Optional

from .chunking import chunk_units
from .config import IngestConfig
from .error_tracking import EXPECTED, UNEXPECTED, reset_current_doc, set_current_doc, track_exception
from .extractors.base import ExtractionError, SkipFile
from .extractors.pdf import extract_pdf
from .extractors.video import extract_video
from .extractors.word import extract_docx
from .models import ExtractedDocument

log = logging.getLogger("integrity.ingest")

_EXTENSIONS = {".pdf": "pdf", ".docx": "docx", ".mp4": "video"}


def _check_magic(path: Path, kind: str) -> Optional[str]:
    """Verify the file really is what its extension claims. Returns an error message or None.

    Extensions are only a label; students rename files. Reading the first bytes ("magic number")
    is the reliable test, and gives a precise message instead of a library stack trace.
    Only the first 1 KB is read, never the whole file.
    """
    with open(path, "rb") as fh:
        head = fh.read(1024)
    if kind == "pdf" and b"%PDF" not in head:
        return "file does not start with a PDF header"
    if kind == "docx" and not zipfile.is_zipfile(path):
        return "file is not a valid .docx (not a zip container)"
    if kind == "video" and head[4:8] != b"ftyp":
        return "file does not look like an MP4 container (missing 'ftyp' box)"
    return None


def ingest_file(path: Path, cfg: Optional[IngestConfig] = None) -> ExtractedDocument:
    cfg = cfg or IngestConfig()
    path = Path(path)
    kind = _EXTENSIONS.get(path.suffix.lower(), "unknown")
    doc = ExtractedDocument(doc_id=path.name, path=str(path), kind=kind, status="failed")
    started = time.time()
    token = set_current_doc(doc.doc_id)
    try:
        # Pre-checks raise typed exceptions (instead of silently setting a status) so that EVERY rejection
        # passes through the one handler below and lands in the exception ledger. A good file wrongly
        # rejected by a pre-check is a false positive we must be able to find.
        if kind == "unknown":
            raise SkipFile(f"unsupported file type '{path.suffix}'")
        size = path.stat().st_size
        if size == 0:
            raise ExtractionError("file is empty (0 bytes)")
        if size > cfg.max_file_mb * 1024 * 1024:
            raise SkipFile(f"file is larger than the {cfg.max_file_mb} MB limit")
        problem = _check_magic(path, kind)
        if problem is not None:
            raise ExtractionError(problem)
        extractor = {"pdf": extract_pdf, "docx": extract_docx, "video": extract_video}[kind]
        units, warnings, info = extractor(path, cfg)
        doc.units = units
        doc.chunks = chunk_units(doc.doc_id, kind, units, cfg)
        doc.warnings = warnings
        doc.stats = {**info, "n_units": len(units), "n_chunks": len(doc.chunks),
                     "n_words": sum(c.n_words for c in doc.chunks)}
        doc.status = "ok_with_warnings" if warnings else "ok"
    except SkipFile as exc:
        doc.status, doc.reason = "skipped", str(exc)
        track_exception(f"ingest.{kind}", exc, EXPECTED)
    except ExtractionError as exc:
        doc.status, doc.reason = "failed", str(exc)
        track_exception(f"ingest.{kind}", exc, EXPECTED)
    except OSError as exc:              # unreadable / vanished / permission denied: environment, not our bug
        doc.status, doc.reason = "failed", f"cannot read file: {type(exc).__name__}: {exc}"
        track_exception(f"ingest.{kind}", exc, EXPECTED, note="OS-level read problem")
    except Exception as exc:            # last line of defence: an unforeseen bug must not stop the batch...
        doc.status, doc.reason = "failed", f"unexpected error: {type(exc).__name__}: {exc}"
        track_exception(f"ingest.{kind}", exc, UNEXPECTED)   # ...but it is always recorded, with traceback
    finally:
        reset_current_doc(token)

    doc.stats["seconds"] = round(time.time() - started, 2)
    level = logging.INFO if doc.usable else logging.WARNING
    log.log(level, "%-34s %-17s %s", path.name, doc.status, doc.reason or f"{len(doc.chunks)} chunks")
    return doc


def ingest_directory(input_dir: Path, cfg: Optional[IngestConfig] = None) -> List[ExtractedDocument]:
    files = sorted(p for p in Path(input_dir).iterdir() if p.is_file() and p.suffix.lower() in _EXTENSIONS)
    return [ingest_file(p, cfg) for p in files]
