"""Pytest hooks and shared fixtures."""
from pathlib import Path

import pytest

from integrity.error_tracking import ExceptionLedger, get_ledger, set_ledger
from integrity.ingest import ingest_directory

SAMPLES = Path(__file__).resolve().parents[2] / "sample_submissions"


@pytest.fixture(scope="session")
def sample_run(tmp_path_factory):
    """Ingest the whole sample directory ONCE per session, with a private ledger. Returns (docs, ledger)."""
    ledger = ExceptionLedger(path=tmp_path_factory.mktemp("ledger") / "ledger.jsonl")
    old = set_ledger(ledger)
    try:
        docs = ingest_directory(SAMPLES)
    finally:
        set_ledger(old)
    return docs, ledger


def pytest_terminal_summary(terminalreporter):
    ledger = get_ledger()
    terminalreporter.write_sep("-", f"exception ledger (run {ledger.run_id}) -> {ledger.path}")
    if not ledger.records:
        terminalreporter.write_line("no exceptions recorded")
        return
    for (severity, exc_type, stage), n in sorted(ledger.summary().items()):
        terminalreporter.write_line(f"{severity:11} {exc_type:18} {stage:18} x{n}")
    unexpected = ledger.by_severity("unexpected")
    terminalreporter.write_line(
        f"UNEXPECTED: {len(unexpected)}  <- must be 0 before submission" if unexpected
        else "UNEXPECTED: 0  (good)")
