"""Exception ledger: a permanent, searchable record of everything that goes wrong during runs and tests.

Why: the pipeline deliberately catches errors so one bad file cannot stop a batch. That is only safe if no
error disappears silently, otherwise a bug in OUR code can masquerade as "a bad file". Every caught
exception is therefore written, with its full traceback, to logs/exceptions.jsonl (one JSON object per line)
and kept in memory for tests.

Three severities (the point of the exercise is to drive the last one to ZERO before submission):
  expected   - by design: the file itself is the problem (empty, corrupt, no audio, unsupported type).
  recovered  - something failed inside a file but the run continued with partial data (e.g. one PDF page
               could not be read). Needs review: may point to an extractor weakness (a false-positive source).
  unexpected - nobody anticipated this. This is a bug to fix, or a new case to handle explicitly.

The tracker itself must never raise: a failure to write the ledger is reported to stderr and ignored.
"""
import contextvars
import json
import logging
import os
import sys
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

EXPECTED, RECOVERED, UNEXPECTED = "expected", "recovered", "unexpected"
SEVERITIES = (EXPECTED, RECOVERED, UNEXPECTED)

log = logging.getLogger("integrity.errors")
_current_doc: contextvars.ContextVar = contextvars.ContextVar("current_doc", default="-")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def default_log_path() -> Path:
    base = os.environ.get("INTEGRITY_LOG_DIR")
    return (Path(base) if base else _PROJECT_ROOT / "logs") / "exceptions.jsonl"


class ExceptionLedger:
    def __init__(self, path: Optional[Path] = None, run_id: Optional[str] = None):
        self.path = Path(path) if path else default_log_path()
        self.run_id = run_id or f"{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}"
        self.records: List[Dict] = []

    def record(self, stage: str, exc: BaseException, severity: str, doc_id: Optional[str] = None,
               note: str = "") -> Optional[Dict]:
        try:
            cause = exc.__cause__ or exc.__context__
            rec = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "run_id": self.run_id,
                "doc_id": doc_id or _current_doc.get(),
                "stage": stage,
                "severity": severity,
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "cause_type": type(cause).__name__ if cause else None,
                "cause_message": str(cause) if cause else None,
                "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
                "note": note,
            }
            self.records.append(rec)
            if severity == UNEXPECTED:
                log.error("UNEXPECTED %s in %s [%s]: %s\n%s", type(exc).__name__, stage, rec["doc_id"], exc,
                          rec["traceback"])
            self._append(rec)
            return rec
        except Exception as tracker_error:     # tracking must never take the pipeline down
            print(f"[error_tracking] could not record exception: {tracker_error!r}", file=sys.stderr)
            return None

    def _append(self, rec: Dict) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError as io_error:
            print(f"[error_tracking] cannot write {self.path}: {io_error!r}", file=sys.stderr)

    # ---- convenience for tests / reports
    def by_severity(self, severity: str) -> List[Dict]:
        return [r for r in self.records if r["severity"] == severity]

    def summary(self) -> Counter:
        return Counter((r["severity"], r["exception_type"], r["stage"]) for r in self.records)


_default = ExceptionLedger()


def get_ledger() -> ExceptionLedger:
    return _default


def set_ledger(ledger: ExceptionLedger) -> ExceptionLedger:
    """Swap the process-wide ledger (used by tests that inject faults on purpose). Returns the old one."""
    global _default
    old, _default = _default, ledger
    return old


def track_exception(stage: str, exc: BaseException, severity: str, doc_id: Optional[str] = None,
                    note: str = "") -> Optional[Dict]:
    return _default.record(stage, exc, severity, doc_id, note)


def set_current_doc(doc_id: str):
    """Tag every exception recorded until reset with this document id. Returns a token for reset."""
    return _current_doc.set(doc_id)


def reset_current_doc(token) -> None:
    _current_doc.reset(token)
