"""DOCX -> Units.

A .docx file has NO fixed pagination: pages only exist once Word (or LibreOffice) lays the text out.
So page numbers are derived, in order of trust:
  1. <w:lastRenderedPageBreak/> markers - written by Word when it last saved; reflects real layout.
  2. explicit page breaks (<w:br w:type="page"/>) - what the author inserted.
  3. otherwise an estimate of ~450 words per page, flagged page_is_estimate=True in the output.
"""
import zipfile
from pathlib import Path
from typing import List, Tuple

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from ..config import IngestConfig
from ..models import Unit
from ..text_utils import normalize_text, split_sentences, word_count
from .base import ExtractionError, SkipFile

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _paragraph_breaks(p_element) -> Tuple[int, int]:
    """(# rendered page breaks, # explicit page breaks) inside one paragraph element."""
    rendered = len(p_element.findall(f".//{_W}lastRenderedPageBreak"))
    explicit = sum(1 for br in p_element.findall(f".//{_W}br") if br.get(f"{_W}type") == "page")
    return rendered, explicit


def extract_docx(path: Path, cfg: IngestConfig) -> Tuple[List[Unit], List[str], dict]:
    if not zipfile.is_zipfile(path):
        raise ExtractionError("not a valid .docx (the zip container is missing or damaged)")
    try:
        doc = Document(str(path))
    except Exception as exc:
        raise ExtractionError(f"cannot parse DOCX: {exc}") from exc

    body = doc.element.body
    use_rendered = bool(body.findall(f".//{_W}lastRenderedPageBreak"))

    # Walk body in document order (paragraphs AND tables), tracking the current page.
    page, blocks = 1, []     # blocks: (page, text)
    for child in body.iterchildren():
        tag = child.tag.replace(_W, "")
        if tag == "p":
            rendered, explicit = _paragraph_breaks(child)
            if use_rendered:
                page += rendered            # break happens before this paragraph's text
            text = Paragraph(child, doc).text
            if text.strip():
                blocks.append((page, text))
            if not use_rendered:
                page += explicit            # our dataset puts the break in its own paragraph, after the text
        elif tag == "tbl":
            table = Table(child, doc)
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    blocks.append((page, " ".join(cells)))

    has_page_info = page > 1
    total_words = sum(word_count(t) for _, t in blocks)
    estimated = not has_page_info and total_words > cfg.words_per_page_estimate

    units: List[Unit] = []
    running_words = 0
    for block_page, text in blocks:
        if estimated:
            block_page = 1 + running_words // cfg.words_per_page_estimate
        running_words += word_count(text)
        for sentence in split_sentences(normalize_text(text)):
            units.append(Unit(text=sentence, page=block_page, page_is_estimate=estimated))

    if not units:
        raise SkipFile("DOCX contains no text")
    warnings = ["page numbers are estimated (no page-break information in file)"] if estimated else []
    info = {"n_pages": max(u.page for u in units), "page_basis":
            "rendered" if use_rendered else ("explicit_breaks" if has_page_info else
                                             ("estimated" if estimated else "single_page"))}
    return units, warnings, info
