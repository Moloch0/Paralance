from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

from .interpretation import IndexedOutcome


class OrderedEmitter:
    """Restore input order while accepting arbitrarily completed batches."""

    def __init__(self) -> None:
        self._next_index = 0
        self._ready: dict[int, Any] = {}

    def accept(
        self,
        outcomes: Iterable[IndexedOutcome],
    ) -> Iterator[Any]:
        for outcome in outcomes:
            self._ready[outcome.task.index] = outcome.value

        while self._next_index in self._ready:
            yield self._ready.pop(self._next_index)
            self._next_index += 1


__all__ = ["OrderedEmitter"]
