from __future__ import annotations

import traceback
from collections.abc import Callable
from typing import Any, Optional, TypeAlias

from ..failure import TaskFailure
from .batch import TaskBatch
from .input import TaskPayload


BatchRequest: TypeAlias = tuple[
    Callable[..., Any],
    bool,
    tuple[Any, ...],
]


def execution_failure(
    exc: BaseException,
    *,
    traceback_text: Optional[str] = None,
) -> TaskFailure:
    if traceback_text is None:
        traceback_text = traceback.format_exc()
        if traceback_text == "NoneType: None\n":
            traceback_text = None

    detail = str(exc).strip()
    exc_name = type(exc).__name__
    message = f"{exc_name}: {detail}" if detail else exc_name
    return TaskFailure(message=message, traceback=traceback_text)


def call_task(task_function: Any, payload: TaskPayload) -> Any:
    """Invoke one logical task and return a transport-safe failure value."""
    try:
        if isinstance(payload, dict):
            return task_function(**payload)
        columns, values, call_positionally = payload
        if call_positionally:
            return task_function(*values)
        return task_function(**dict(zip(columns, values)))
    except Exception as exc:
        return execution_failure(exc)


def call_positional(task_function: Any, values: tuple[Any, ...]) -> Any:
    try:
        return task_function(*values)
    except Exception as exc:
        return execution_failure(exc)


def build_batch_request(
    task_function: Callable[..., Any],
    batch: TaskBatch,
) -> BatchRequest:
    payloads = tuple(task.payload for task in batch.tasks)
    if payloads and all(
        not isinstance(payload, dict) and payload[2]
        for payload in payloads
    ):
        return (
            task_function,
            True,
            tuple(payload[1] for payload in payloads),
        )
    return task_function, False, payloads


def execute_task_batch(request: BatchRequest) -> tuple[Any, ...]:
    """Execute one task batch; kept top-level for worker serialization."""
    task_function, call_positionally, payloads = request
    if call_positionally:
        return tuple(
            call_positional(task_function, values)
            for values in payloads
        )
    return tuple(call_task(task_function, payload) for payload in payloads)


__all__ = [
    "BatchRequest",
    "build_batch_request",
    "call_positional",
    "call_task",
    "execute_task_batch",
    "execution_failure",
]
