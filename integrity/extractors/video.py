"""MP4 -> Units (one per speech segment, with start/end seconds)."""
from pathlib import Path
from typing import Dict, List, Tuple

from ..config import IngestConfig
from ..models import Unit
from ..text_utils import normalize_text, word_count
from .base import ExtractionError, SkipFile

_MODELS: Dict[Tuple[str, str], object] = {}   # load each Whisper model once per process


def _get_model(name: str, compute_type: str):
    key = (name, compute_type)
    if key not in _MODELS:
        from faster_whisper import WhisperModel   # imported lazily: heavy, and unused for PDF-only runs
        _MODELS[key] = WhisperModel(name, device="cpu", compute_type=compute_type)
    return _MODELS[key]


def probe_audio(path: Path) -> float:
    """Return duration in seconds, or raise if the container is unreadable / has no audio stream.

    Why this exists: faster-whisper does NOT return an empty result for a video without an audio
    stream - it crashes with IndexError (found while verifying the dataset). Probing first turns a
    crash into a clear, reportable reason.
    """
    try:
        import av                                   # lazy: a missing video library must only affect video files, never the whole run
    except ImportError as exc:
        raise ExtractionError("video support is not installed (pip install av faster-whisper); PDF/DOCX are still analysed") from exc
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise SkipFile("video has no audio track")
            return float(container.duration / 1_000_000) if container.duration else 0.0
    except SkipFile:
        raise
    except Exception as exc:
        raise ExtractionError(f"cannot read media container: {exc}") from exc


def extract_video(path: Path, cfg: IngestConfig) -> Tuple[List[Unit], List[str], dict]:
    duration = probe_audio(path)
    if duration > cfg.max_video_seconds:
        raise SkipFile(f"video is {duration:.0f}s long, above the {cfg.max_video_seconds}s limit "
                       "(long-form transcription is out of scope)")
    try:
        model = _get_model(cfg.whisper_model, cfg.whisper_compute_type)
    except Exception as exc:    # e.g. model download blocked: an ENVIRONMENT problem, not a bad file
        raise ExtractionError(f"cannot load Whisper model '{cfg.whisper_model}': {exc}") from exc
    try:
        # vad_filter: a voice-activity detector removes silence BEFORE Whisper sees it. Whisper is
        # known to hallucinate phrases ("Thank you.") on silence/noise; VAD also fixes the start times.
        segments, info = model.transcribe(
            str(path), vad_filter=True, beam_size=1, condition_on_previous_text=False)
        raw = list(segments)       # generator: decoding actually happens here
    except Exception as exc:
        raise ExtractionError(f"transcription failed: {exc}") from exc

    warnings: List[str] = []
    units: List[Unit] = []
    dropped = 0
    for seg in raw:
        text = normalize_text(seg.text)
        if not text:
            continue
        if seg.no_speech_prob > cfg.max_no_speech_prob:
            dropped += 1
            continue
        units.append(Unit(text=text, start_s=float(seg.start), end_s=float(seg.end)))
    if dropped:
        warnings.append(f"dropped {dropped} segment(s) that Whisper judged to be non-speech")

    if sum(word_count(u.text) for u in units) < cfg.min_transcript_words:
        raise SkipFile("no intelligible speech detected in audio track")
    if info.language != "en":
        warnings.append(f"detected language '{info.language}' (p={info.language_probability:.2f}); "
                        "English expected, transcript may be unreliable")
    return units, warnings, {"duration_s": round(duration, 1), "language": info.language,
                             "whisper_model": cfg.whisper_model}
