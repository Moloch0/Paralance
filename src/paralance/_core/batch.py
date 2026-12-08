from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

from .input import IndexedTask


@dataclass(frozen=True, slots=True)
class TaskBatch:
    """Logical tasks executed serially by one Future or Submitit job."""

    tasks: tuple[IndexedTask, ...]
    estimated_cost: float


@dataclass(frozen=True)
class TaskBatchCompletion:
    """Complete execution outcome for one task batch."""

    batch: TaskBatch
    result: Any = None
    transport_error: Optional[BaseException] = None
    transport_traceback: Optional[str] = None
    backend_info: Optional[dict[str, Any]] = None


def normalize_task_cost(cost: Any) -> float:
    if cost is None:
        return 1.0
    try:
        value = float(cost)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(value) or value <= 0:
        return 1.0
    return value

__all__ = [
    "TaskBatch",
    "TaskBatchCompletion",
    "normalize_task_cost",
]
