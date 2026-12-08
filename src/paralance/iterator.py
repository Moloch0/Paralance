from __future__ import annotations

from collections.abc import Iterator
from types import TracebackType
from typing import Generic, Optional, TypeVar


T_co = TypeVar("T_co", covariant=True)


class TaskIterator(Iterator[T_co], Generic[T_co]):
    """Closable task-result iterator with context-manager support."""

    def __init__(self, iterator: Iterator[T_co]) -> None:
        self._iterator = iterator
        self._closed = False

    def __iter__(self) -> TaskIterator[T_co]:
        return self

    def __next__(self) -> T_co:
        if self._closed:
            raise StopIteration
        try:
            return next(self._iterator)
        except StopIteration:
            self._closed = True
            raise
        except BaseException:
            self._closed = True
            raise

    def __enter__(self) -> TaskIterator[T_co]:
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        self.close()

    def close(self) -> None:
        """Stop iteration and close the underlying execution if supported."""
        if self._closed:
            return
        self._closed = True
        close = getattr(self._iterator, "close", None)
        if close is not None:
            close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = ["TaskIterator"]
