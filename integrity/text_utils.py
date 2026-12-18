"""Text cleaning and sentence splitting. Pure functions, no I/O, easy to unit-test."""
import re
import unicodedata
from collections import Counter
from typing import List, Tuple

_QUOTES = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " ",
})
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "dr.", "mr.", "mrs.", "ms.", "fig.", "no.", "approx.",
                  "inc.", "ltd.", "u.s.")
_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"(])')
_PAGE_NUMBER_LINE = re.compile(r"^(page\s*)?\d+(\s*(/|of)\s*\d+)?$", re.I)


def normalize_text(text: str) -> str:
    """Make text from different sources comparable.

    - NFKC folds ligatures ("ﬁ" -> "fi") and full-width characters.
    - curly quotes / dashes -> ASCII.
    - A line ending in "-" followed by a newline is a hyphenated line-wrap: remove the newline but KEEP the
      hyphen (conservative: "in-\\nhouse" -> "in-house"; "inter-\\nnational" -> "inter-national" is harmless
      for embeddings, while deleting a real hyphen would damage words).
    - all runs of whitespace (including newlines from hard-wrapped PDF lines) -> one space.
    """
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES).replace("\u00ad", "")
    text = _CONTROL.sub(" ", text)
    text = re.sub(r"-[ \t]*\r?\n[ \t]*", "-", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text: str) -> List[str]:
    """Rule-based sentence splitter (deliberately simple; no NLTK download needed).

    Known limitation: unusual abbreviations or sentences starting with a lowercase letter are not split
    correctly. Over-long or over-merged sentences are harmless here because chunking is word-bounded.
    """
    pieces = _SENT_SPLIT.split(text)
    merged: List[str] = []
    for piece in pieces:
        if merged and merged[-1].lower().endswith(_ABBREVIATIONS):
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)
    return [p.strip() for p in merged if p.strip()]


def _fingerprint(line: str) -> str:
    """Digits -> '#', so 'Page 1 | X' and 'Page 2 | X' count as the same running footer."""
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.strip().lower()))


def strip_repeated_lines(pages: List[str], min_ratio: float = 0.6, edge: int = 2) -> Tuple[List[str], List[str]]:
    """Remove running headers/footers and bare page numbers from a list of per-page texts.

    Idea: real content rarely appears at the top/bottom of most pages with identical wording; a running
    header does. We fingerprint the first/last `edge` lines of every page (numbers masked) and delete
    fingerprints appearing on >= min_ratio of pages. Needs >= 2 pages to detect repetition; bare
    page-number lines ("3", "Page 3 of 9") are removed regardless.

    Returns (cleaned_pages, removed_examples).
    """
    page_lines = [[ln for ln in p.splitlines() if ln.strip()] for p in pages]
    n_pages = len(pages)
    repeated = set()
    if n_pages >= 2:
        counts: Counter = Counter()
        for lines in page_lines:
            counts.update({_fingerprint(ln) for ln in lines[:edge] + lines[-edge:]})
        repeated = {fp for fp, c in counts.items() if fp and c / n_pages >= min_ratio}

    cleaned, removed = [], []
    for lines in page_lines:
        keep = []
        for idx, ln in enumerate(lines):
            at_edge = idx < edge or idx >= len(lines) - edge
            if at_edge and (_fingerprint(ln) in repeated or _PAGE_NUMBER_LINE.match(ln.strip())):
                removed.append(ln.strip())
                continue
            keep.append(ln)
        cleaned.append("\n".join(keep))
    return cleaned, sorted(set(removed))


def word_count(text: str) -> int:
    return len(text.split())
