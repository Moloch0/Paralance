from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Optional, TypeAlias

from ..._core.batch import TaskBatch
from ..._core.invocation import (
    BatchRequest,
    build_batch_request,
    execute_task_batch,
)


LocalBatchRequest: TypeAlias = tuple[
    BatchRequest,
    Optional[int],
    Any,
]


_PROCESS_START_EVENT_SINK: Any = None


def configure_process_start_event_sink(sink: Any) -> None:
    """Install the start-event sink used inside one process-pool worker."""
    global _PROCESS_START_EVENT_SINK
    _PROCESS_START_EVENT_SINK = sink


def build_local_batch_request(
    task_function: Callable[..., Any],
    batch: TaskBatch,
    *,
    start_event_token: Optional[int] = None,
    start_event_sink: Any = None,
) -> LocalBatchRequest:
    return (
        build_batch_request(task_function, batch),
        start_event_token,
        start_event_sink,
    )


def execute_local_task_batch(
    request: LocalBatchRequest,
) -> tuple[Any, ...]:
    batch_request, start_event_token, start_event_sink = request
    if start_event_token is not None:
        sink = (
            start_event_sink
            if start_event_sink is not None
            else _PROCESS_START_EVENT_SINK
        )
        if sink is None:
            raise RuntimeError("Task start-event sink is not configured.")
        sink.put((start_event_token, time.monotonic()))
    return execute_task_batch(batch_request)


__all__ = [
    "build_local_batch_request",
    "configure_process_start_event_sink",
    "execute_local_task_batch",
]
