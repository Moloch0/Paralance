"""Cost-aware concurrency for local, cluster, and C++ workloads."""

from __future__ import annotations

import sysconfig
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

from .exceptions import SubmititSubmissionError
from .failure import TaskFailure
from .iterator import TaskIterator
from .processor import OrderedProcessor


try:
    _distribution = distribution("paralance")
except PackageNotFoundError:
    _distribution = None
    __version__ = "0+unknown"
else:
    __version__ = _distribution.version


def get_include() -> str:
    """Return the include root containing Paralance's C++ headers."""
    package = Path(__file__).resolve().parent
    if _distribution is not None:
        candidates = [Path(_distribution.locate_file("paralance/include"))]
    else:
        candidates = [
            package / "include",
            package.parent.parent / "include",
            Path(sysconfig.get_path("data")) / "paralance" / "include",
        ]
    for candidate in candidates:
        if (candidate / "paralance" / "paralance.hpp").is_file():
            return str(candidate)
    raise RuntimeError("Paralance C++ headers are not installed")


__all__ = [
    "OrderedProcessor",
    "SubmititSubmissionError",
    "TaskFailure",
    "TaskIterator",
    "get_include",
]
