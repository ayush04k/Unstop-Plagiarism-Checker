"""PDF -> Units (one or more sentences per page, with page numbers)."""
from pathlib import Path
from typing import List, Tuple

from pypdf import PdfReader

from ..config import IngestConfig
from ..error_tracking import RECOVERED, track_exception
from ..models import Unit
from ..text_utils import normalize_text, split_sentences, strip_repeated_lines
from .base import ExtractionError, SkipFile


def extract_pdf(path: Path, cfg: IngestConfig) -> Tuple[List[Unit], List[str], dict]:
    warnings: List[str] = []
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ExtractionError("PDF is password-protected")
        n_pages = len(reader.pages)
    except ExtractionError:
        raise
    except Exception as exc:  # pypdf raises several unrelated types for damaged files
        raise ExtractionError(f"cannot parse PDF: {exc}") from exc

    raw_pages: List[str] = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            raw_pages.append(page.extract_text() or "")
        except Exception as exc:  # one bad page must not lose the whole document
            warnings.append(f"page {number}: text extraction failed ({exc})")
            track_exception("pdf.page_text", exc, RECOVERED, note=f"page {number}")
            raw_pages.append("")

    cleaned_pages, removed = strip_repeated_lines(
        raw_pages, cfg.header_footer_min_ratio, cfg.header_footer_edge_lines)

    units: List[Unit] = []
    for number, page_text in enumerate(cleaned_pages, start=1):
        for sentence in split_sentences(normalize_text(page_text)):
            units.append(Unit(text=sentence, page=number))

    if not units:
        raise SkipFile("PDF has no extractable text (scanned image? OCR is out of scope)")
    return units, warnings, {"n_pages": n_pages, "removed_header_footer_lines": removed}
