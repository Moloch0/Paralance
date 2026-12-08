from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import submitit


class SubmititSubmissionError(RuntimeError):
    """A Submitit plan could not be submitted completely."""

    def __init__(
        self,
        message: str,
        *,
        submitted_jobs: tuple[submitit.Job, ...],
        failed_array_index: int,
        unsubmitted_array_count: int,
        submission_may_be_ambiguous: bool,
    ) -> None:
        super().__init__(message)
        self.submitted_jobs = submitted_jobs
        self.failed_array_index = failed_array_index
        self.unsubmitted_array_count = unsubmitted_array_count
        self.submission_may_be_ambiguous = submission_may_be_ambiguous


__all__ = ["SubmititSubmissionError"]
