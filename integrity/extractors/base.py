"""Shared exception types for extractors.

Two different outcomes, deliberately separate:
  * ExtractionError - the file is broken/unreadable        -> status "failed"
  * SkipFile        - the file is fine but has nothing to compare (e.g. silent video) -> status "skipped"
Reviewers need to tell these apart: a failed file may need re-submission, a skipped one does not.
"""


class ExtractionError(Exception):
    pass


class SkipFile(Exception):
    pass
