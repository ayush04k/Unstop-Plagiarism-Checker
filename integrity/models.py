"""Plain data containers shared by every stage of the pipeline."""
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional


@dataclass
class Unit:
    """Smallest piece of text we track provenance for: a sentence (PDF/DOCX) or a speech segment (MP4)."""
    text: str
    page: Optional[int] = None
    start_s: Optional[float] = None
    end_s: Optional[float] = None
    page_is_estimate: bool = False


@dataclass
class Chunk:
    """A window of consecutive units. This is what gets embedded, matched and cited."""
    doc_id: str
    chunk_id: str
    text: str
    modality: str                      # "pdf" | "docx" | "video"
    page: Optional[int] = None
    start_s: Optional[float] = None
    end_s: Optional[float] = None
    page_is_estimate: bool = False
    n_words: int = 0

    def location_label(self) -> str:
        if self.modality == "video":
            return f"{fmt_ts(self.start_s)} - {fmt_ts(self.end_s)}"
        suffix = " (estimated)" if self.page_is_estimate else ""
        return f"page {self.page}{suffix}"


@dataclass
class ExtractedDocument:
    doc_id: str
    path: str
    kind: str                          # "pdf" | "docx" | "video" | "unknown"
    status: str                        # "ok" | "ok_with_warnings" | "skipped" | "failed"
    reason: str = ""                   # human-readable explanation when not plainly "ok"
    warnings: List[str] = field(default_factory=list)
    chunks: List[Chunk] = field(default_factory=list)
    stats: Dict[str, object] = field(default_factory=dict)
    units: List[Unit] = field(default_factory=list, repr=False)             # kept so we can re-chunk later
    template_sentences: List[str] = field(default_factory=list, repr=False)  # shared boilerplate removed

    @property
    def usable(self) -> bool:
        return self.status in ("ok", "ok_with_warnings") and bool(self.chunks)

    def to_dict(self):
        data = asdict(self)
        data.pop("units", None)          # large and redundant; chunks carry the provenance
        return data


def fmt_ts(seconds: Optional[float]) -> str:
    """Seconds -> HH:MM:SS (the format used in the brief's JSON example)."""
    if seconds is None:
        return "??:??:??"
    s = int(round(seconds))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"
