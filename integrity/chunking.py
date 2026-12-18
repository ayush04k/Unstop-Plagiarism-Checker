"""Turn a list of Units into overlapping Chunks that keep page / timestamp provenance."""
from itertools import groupby
from typing import List, Tuple

from .config import IngestConfig
from .models import Chunk, Unit
from .text_utils import word_count


def _windows(units: List[Unit], cfg: IngestConfig) -> List[Tuple[int, int]]:
    """Greedy windows [i, j) of consecutive units with <= max_words, overlapping by cfg.overlap_units."""
    ranges: List[Tuple[int, int]] = []
    i, n = 0, len(units)
    while i < n:
        j, words = i, 0
        # always take at least one unit, even if that single unit is longer than max_words
        while j < n and (j == i or words + word_count(units[j].text) <= cfg.max_words):
            words += word_count(units[j].text)
            j += 1
        ranges.append((i, j))
        if j >= n:
            break
        i = max(j - cfg.overlap_units, i + 1)   # step forward but always make progress

    # A short trailing window is mostly overlap: fold it into its predecessor instead of keeping a stub.
    if len(ranges) > 1:
        ti, tj = ranges[-1]
        if sum(word_count(u.text) for u in units[ti:tj]) < cfg.min_words:
            pi, _ = ranges[-2]
            ranges[-2:] = [(pi, tj)]
    return ranges


def chunk_units(doc_id: str, modality: str, units: List[Unit], cfg: IngestConfig) -> List[Chunk]:
    """Chunk without ever crossing a page boundary, so every chunk has exactly one page number.

    (Video units have page=None, so a whole video is one 'page' and chunks may span segments; the chunk
    then records the start of its first segment and the end of its last.)
    """
    chunks: List[Chunk] = []
    for _, group in groupby(units, key=lambda u: u.page):
        page_units = list(group)
        for i, j in _windows(page_units, cfg):
            part = page_units[i:j]
            text = " ".join(u.text for u in part).strip()
            n_words = word_count(text)
            if n_words < cfg.drop_below_words:
                continue
            starts = [u.start_s for u in part if u.start_s is not None]
            ends = [u.end_s for u in part if u.end_s is not None]
            chunks.append(Chunk(
                doc_id=doc_id,
                chunk_id=f"{doc_id}#{len(chunks):03d}",
                text=text,
                modality=modality,
                page=part[0].page,
                start_s=min(starts) if starts else None,
                end_s=max(ends) if ends else None,
                page_is_estimate=any(u.page_is_estimate for u in part),
                n_words=n_words,
            ))
    return chunks
