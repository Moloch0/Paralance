from __future__ import annotations

import traceback
from collections.abc import Iterator
from enum import Enum, auto
from typing import Any, Callable

import submitit

from ..._core.batch import TaskBatch, TaskBatchCompletion
from ..._core.invocation import build_batch_request
from ...exceptions import SubmititSubmissionError
from .config import _SubmititConfig
from .planning import SubmititArrayPlan, SubmititPlan
from .transport import SubmititTransport, job_info


class _ExecutionState(Enum):
    NEW = auto()
    SUBMITTING = auto()
    SUBMITTED = auto()
    FAILED = auto()
    CLOSED = auto()


class SubmititExecution:
    """Own all arrays and jobs belonging to one Submitit task run."""

    def __init__(
        self,
        task_function: Callable[..., Any],
        plan: SubmititPlan,
        *,
        config: _SubmititConfig,
    ) -> None:
        self.task_function = task_function
        self.plan = plan
        self._transport = SubmititTransport(config)
        self._pending: dict[submitit.Job, TaskBatch] = {}
        self._submitted_jobs: list[submitit.Job] = []
        self._state = _ExecutionState.NEW

    def __enter__(self) -> SubmititExecution:
        return self

    def __exit__(self, exc_type, exc, traceback_object) -> None:
        if exc_type is not None:
            self.cancel()
        self.close(wait=exc_type is None)

    def submit(self) -> None:
        """Submit every planned array, registering each successful one."""
        if self._state is not _ExecutionState.NEW:
            raise RuntimeError("SubmititExecution.submit() may only run once.")
        self._state = _ExecutionState.SUBMITTING

        arrays = self.plan.arrays
        try:
            for array_index, array in enumerate(arrays):
                requests = [
                    build_batch_request(self.task_function, batch)
                    for batch in array.batches
                ]
                try:
                    jobs = self._transport.submit_array(
                        requests,
                        array_parallelism=array.array_parallelism,
                    )
                except Exception as exc:
                    submitted = tuple(self._submitted_jobs)
                    if submitted:
                        message = (
                            "Submitit submission partially succeeded before a "
                            "later array failed. Known submitted jobs remain "
                            "owned by this execution."
                        )
                    else:
                        message = (
                            "Submitit submission failed before an array could "
                            "be registered. Slurm may still have accepted the "
                            "current request before the client failed."
                        )
                    raise SubmititSubmissionError(
                        message,
                        submitted_jobs=submitted,
                        failed_array_index=array_index,
                        unsubmitted_array_count=len(arrays) - array_index,
                        submission_may_be_ambiguous=True,
                    ) from exc

                if len(jobs) != len(array.batches):
                    self._transport.cancel(jobs)
                    self._transport.release(jobs)
                    raise SubmititSubmissionError(
                        "Submitit returned a different number of jobs than the "
                        "number of task batches in the submitted array.",
                        submitted_jobs=tuple(self._submitted_jobs),
                        failed_array_index=array_index,
                        unsubmitted_array_count=len(arrays) - array_index,
                        submission_may_be_ambiguous=True,
                    )

                for job, batch in zip(jobs, array.batches):
                    self._pending[job] = batch
                    self._submitted_jobs.append(job)
        except BaseException:
            self._state = _ExecutionState.FAILED
            raise

        self._submitted_jobs.clear()
        self._state = _ExecutionState.SUBMITTED

    def completions(self) -> Iterator[TaskBatchCompletion]:
        if self._state is not _ExecutionState.SUBMITTED:
            raise RuntimeError(
                "Submitit completions require a fully submitted execution."
            )

        for job in self._transport.iter_completed(tuple(self._pending)):
            batch = self._pending.pop(job)
            try:
                result = self._transport.result(job)
            except Exception as exc:
                completion = TaskBatchCompletion(
                    batch=batch,
                    transport_error=exc,
                    transport_traceback=traceback.format_exc(),
                    backend_info=job_info(job),
                )
            else:
                completion = TaskBatchCompletion(
                    batch=batch,
                    result=result,
                    backend_info=job_info(job),
                )
            self._transport.release([job])
            yield completion

    def cancel(self) -> None:
        self._transport.cancel(tuple(self._pending))

    def close(self, *, wait: bool) -> None:
        if self._state is _ExecutionState.CLOSED:
            return
        self._state = _ExecutionState.CLOSED
        self._transport.shutdown(wait=wait)
        self._pending.clear()
        self._submitted_jobs.clear()


__all__ = ["SubmititExecution"]
