from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Iterator, Literal, Optional

from loguru import logger

from .backends.local import LocalTaskBackend
from .core import TaskItems
from .engine import OrderedTaskEngine

if TYPE_CHECKING:
    from .backends.submitit import SubmititSpec


class OrderedProcessor:
    """Configure one ordered engine with a local or Submitit backend."""

    def __init__(
        self,
        task_function: Callable[..., Any],
        *,
        backend: Literal["local", "submitit"] = "local",
        parallelism: Optional[int] = None,
        raise_on_first_error: bool = False,
        log_exceptions: bool = True,
        persist_logs: bool = False,
        log_dir: str = "./parallel_processor_logs",
        run_name: Optional[str] = None,
        executor_type: Literal["process", "thread"] = "process",
        chunksize: Optional[int] = None,
        timeout: Optional[float] = None,
        process_start_method: Literal[
            "fork",
            "spawn",
            "forkserver",
        ] = "fork",
        submitit_spec: Optional[SubmititSpec] = None,
    ) -> None:
        if backend == "local":
            resolved_parallelism = (
                16 if parallelism is None else int(parallelism)
            )
            if submitit_spec is not None:
                raise TypeError(
                    "submitit_spec is only valid for backend='submitit'"
                )
            if chunksize is None:
                resolved_chunksize = (
                    1
                    if timeout is not None or raise_on_first_error
                    else 96
                )
            else:
                resolved_chunksize = int(chunksize)
            if resolved_chunksize <= 0:
                raise ValueError("chunksize must be > 0")
            if resolved_chunksize > 1 and timeout is not None:
                raise ValueError(
                    "chunksize > 1 is incompatible with per-task timeout"
                )
            if resolved_chunksize > 1 and raise_on_first_error:
                raise ValueError(
                    "chunksize > 1 delays raise_on_first_error handling"
                )
            backend_factory = partial(
                LocalTaskBackend,
                executor_type=executor_type,
                parallelism=resolved_parallelism,
                chunksize=resolved_chunksize,
                timeout=timeout,
                process_start_method=process_start_method,
            )
        elif backend == "submitit":
            try:
                from .backends.submitit import (
                    SubmititSpec,
                    SubmititTaskBackend,
                )
            except ModuleNotFoundError as exc:
                if exc.name and exc.name.split(".", 1)[0] == "submitit":
                    raise ImportError(
                        "The default Paralance installation requires "
                        "Submitit; install it with `pip install paralance`."
                    ) from exc
                raise
            if (
                executor_type != "process"
                or chunksize not in {None, 1}
                or timeout is not None
                or process_start_method != "fork"
            ):
                raise TypeError(
                    "Local executor options are not valid for "
                    "backend='submitit'"
                )
            spec = submitit_spec or SubmititSpec()
            if not isinstance(spec, SubmititSpec):
                raise TypeError("submitit_spec must be a SubmititSpec instance")
            resolved_parallelism = (
                spec.max_array_elems
                if parallelism is None
                else int(parallelism)
            )
            if resolved_parallelism > spec.max_array_elems:
                logger.info(
                    "Submitit parallelism {} exceeds max_array_elems {}; "
                    "using {}.",
                    resolved_parallelism,
                    spec.max_array_elems,
                    spec.max_array_elems,
                )
                resolved_parallelism = spec.max_array_elems
            backend_factory = partial(
                SubmititTaskBackend,
                spec,
                parallelism=resolved_parallelism,
            )
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        if resolved_parallelism <= 0:
            raise ValueError("parallelism must be > 0")

        self.backend = backend
        self.parallelism = resolved_parallelism
        self.chunksize = (
            resolved_chunksize if backend == "local" else None
        )
        self.engine = OrderedTaskEngine(
            task_function=task_function,
            backend_factory=backend_factory,
            raise_on_first_error=bool(raise_on_first_error),
            log_exceptions=log_exceptions,
            persist_logs=persist_logs,
            log_dir=log_dir,
            run_name=run_name,
        )

    def execute_tasks(self, task_items: TaskItems) -> list[Any]:
        return self.engine.execute_tasks(task_items)

    def iter_tasks(self, task_items: TaskItems) -> Iterator[Any]:
        return self.engine.iter_tasks(task_items)


__all__ = ["OrderedProcessor"]
