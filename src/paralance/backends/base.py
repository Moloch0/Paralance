from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from typing import Any, Callable

from ..core import IndexedTask
from ..scheduling import TaskGroup


class TaskBackend(ABC):
    """Execution-only contract consumed by OrderedTaskEngine."""

    def __enter__(self) -> TaskBackend:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.shutdown(wait=exc_type is None)

    @abstractmethod
    def submit(
        self,
        task_function: Callable[..., Any],
        tasks: Iterable[IndexedTask],
    ) -> dict[Any, TaskGroup]:
        """Submit tasks and return handle-to-task-group ownership."""

    @abstractmethod
    def iter_completed(self, handles: Iterable[Any]) -> Iterator[Any]:
        """Yield handles in backend completion order."""

    @abstractmethod
    def result(self, handle: Any) -> Any:
        """Return the complete logical-result sequence for one handle."""

    def describe(self, handle: Any) -> dict[str, Any] | None:
        return None

    @abstractmethod
    def cancel(
        self,
        handles: Iterable[Any],
        *,
        exclude: Iterable[Any] = (),
    ) -> None:
        """Best-effort cancellation of incomplete handles."""

    def release(self, handles: Iterable[Any]) -> None:
        """Release completed backend bookkeeping."""

    @abstractmethod
    def shutdown(self, *, wait: bool) -> None:
        """Close backend resources without submitting new work."""


__all__ = ["TaskBackend"]
