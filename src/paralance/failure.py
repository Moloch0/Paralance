from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Optional


@dataclass(frozen=True, slots=True)
class TaskFailure:
    """A task failure returned in place of the task's normal output."""

    message: str
    traceback: Optional[str] = None
    backend: Optional[dict[str, Any]] = None

    def message_or_default(self) -> str:
        return self.message or "Task execution failed."

    def with_backend(
        self,
        backend: Optional[dict[str, Any]],
    ) -> TaskFailure:
        if backend is None or self.backend == backend:
            return self
        return replace(self, backend=backend)


__all__ = [
    "TaskFailure",
]
