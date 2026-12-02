"""Cost-aware concurrency for local, cluster, and C++ workloads."""

from __future__ import annotations

import sysconfig
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .core import TaskResult
from .processor import OrderedProcessor

if TYPE_CHECKING:
    from .backends.submitit import SubmititSpec


__version__ = "0.1.0"


def get_include() -> str:
    """Return the include root containing Paralance's C++ headers."""
    package = Path(__file__).resolve().parent
    candidates = (
        package.parent.parent / "include",
        package / "include",
        Path(sysconfig.get_path("data")) / "include",
    )
    for candidate in candidates:
        if (candidate / "paralance" / "paralance.hpp").is_file():
            return str(candidate)
    raise RuntimeError("Paralance C++ headers are not installed")


def __getattr__(name: str) -> Any:
    if name != "SubmititSpec":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        from .backends.submitit import SubmititSpec
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".", 1)[0] == "submitit":
            raise ImportError(
                "The default Paralance installation requires Submitit; "
                "install it with `pip install paralance`."
            ) from exc
        raise
    return SubmititSpec


__all__ = [
    "OrderedProcessor",
    "SubmititSpec",
    "TaskResult",
    "get_include",
]
