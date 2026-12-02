from __future__ import annotations

from typing import Any

from .base import TaskBackend
from .local import LocalTaskBackend


def __getattr__(name: str) -> Any:
    if name != "SubmititTaskBackend":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        from .submitit import SubmititTaskBackend
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".", 1)[0] == "submitit":
            raise ImportError(
                "The default Paralance installation requires Submitit; "
                "install it with `pip install paralance`."
            ) from exc
        raise
    return SubmititTaskBackend


__all__ = [
    "TaskBackend",
    "LocalTaskBackend",
    "SubmititTaskBackend",
]
