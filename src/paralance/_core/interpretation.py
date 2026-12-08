from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from ..failure import TaskFailure
from .batch import TaskBatchCompletion
from .input import IndexedTask
from .invocation import execution_failure


@dataclass(frozen=True, slots=True)
class IndexedOutcome:
    """One interpreted logical result, retaining its original input index."""

    task: IndexedTask
    value: Any
    failed: bool


class ResultInterpreter:
    """Expand one backend completion into per-task outcomes."""

    @staticmethod
    def _batch_results(
        completion: TaskBatchCompletion,
    ) -> tuple[Any, ...]:
        task_count = len(completion.batch.tasks)
        if completion.transport_error is not None:
            failure = execution_failure(
                completion.transport_error,
                traceback_text=completion.transport_traceback,
            )
            return (failure,) * task_count

        result = completion.result
        if isinstance(result, (tuple, list)) and len(result) == task_count:
            return tuple(result)

        failure = execution_failure(
            RuntimeError(
                "Backend returned an invalid execution-batch result: expected "
                f"{task_count} logical results."
            ),
            traceback_text=None,
        )
        return (failure,) * task_count

    def interpret(
        self,
        completion: TaskBatchCompletion,
    ) -> tuple[IndexedOutcome, ...]:
        outcomes: list[IndexedOutcome] = []
        for task, value in zip(
            completion.batch.tasks,
            self._batch_results(completion),
        ):
            failed = isinstance(value, TaskFailure)
            if failed:
                value = value.with_backend(completion.backend_info)
            outcomes.append(
                IndexedOutcome(task=task, value=value, failed=failed)
            )
        return tuple(outcomes)

    @staticmethod
    def first_failure(
        outcomes: tuple[IndexedOutcome, ...],
    ) -> Optional[IndexedOutcome]:
        return next((outcome for outcome in outcomes if outcome.failed), None)


__all__ = ["IndexedOutcome", "ResultInterpreter"]
