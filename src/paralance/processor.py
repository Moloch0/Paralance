from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Callable, Generic, Literal, Optional, Protocol, TypeVar

from ._core.input import TaskItems
from .failure import TaskFailure
from .iterator import TaskIterator


R = TypeVar("R")
R_co = TypeVar("R_co", covariant=True)


class _OrderedProcessorImplementation(Protocol[R_co]):
    def iter_tasks(
        self,
        task_items: TaskItems,
    ) -> Iterator[R_co | TaskFailure]: ...


class OrderedProcessor(Generic[R]):
    """Ordered task processing with an explicitly selected backend."""

    _backend: Literal["local", "submitit"]
    _implementation: _OrderedProcessorImplementation[R]

    def __init__(self) -> None:
        raise TypeError(
            "Use OrderedProcessor.local() or OrderedProcessor.submitit()."
        )

    @classmethod
    def _from_implementation(
        cls,
        backend: Literal["local", "submitit"],
        implementation: _OrderedProcessorImplementation[R],
    ) -> OrderedProcessor[R]:
        processor = object.__new__(cls)
        processor._backend = backend
        processor._implementation = implementation
        return processor

    @classmethod
    def local(
        cls,
        task_function: Callable[..., R],
        *,
        parallelism: int = 16,
        chunk_size: Optional[int] = None,
        max_pending: Optional[int] = None,
        timeout: Optional[float] = None,
        executor_type: Literal["process", "thread"] = "process",
        process_start_method: Literal[
            "fork",
            "spawn",
            "forkserver",
        ] = "fork",
        raise_on_first_error: bool = False,
        log_exceptions: bool = True,
        persist_logs: bool = False,
        progress: bool = True,
        log_dir: str = "./parallel_processor_logs",
        run_name: Optional[str] = None,
    ) -> OrderedProcessor[R]:
        """Create an ordered processor backed by local workers."""
        from ._backends.local.processor import LocalOrderedProcessor

        implementation = LocalOrderedProcessor(
            task_function,
            parallelism=parallelism,
            chunk_size=chunk_size,
            max_pending=max_pending,
            timeout=timeout,
            executor_type=executor_type,
            process_start_method=process_start_method,
            raise_on_first_error=raise_on_first_error,
            log_exceptions=log_exceptions,
            persist_logs=persist_logs,
            progress=progress,
            log_dir=log_dir,
            run_name=run_name,
        )
        return cls._from_implementation("local", implementation)

    @classmethod
    def submitit(
        cls,
        task_function: Callable[..., R],
        *,
        folder: str | Path = "submitit_logs",
        parameters: Optional[Mapping[str, Any]] = None,
        array_parallelism: Optional[int] = None,
        chunk_size: int = 1,
        max_chunk_size: Optional[int] = None,
        max_array_elems: int = 1888,
        core_cap: int = 1888,
        slurm_use_srun: bool = False,
        slurm_command_proxy: bool = True,
        slurm_command_proxy_dir: str | Path = (
            "~/.local/libexec/slurm-command-proxy"
        ),
        slurm_bin_dir: str | Path = "/opt/gridview/slurm/bin",
        raise_on_first_error: bool = False,
        log_exceptions: bool = True,
        persist_logs: bool = False,
        progress: bool = True,
        log_dir: str = "./parallel_processor_logs",
        run_name: Optional[str] = None,
    ) -> OrderedProcessor[R]:
        """Create an ordered processor backed by Submitit arrays."""
        from ._backends.submitit.config import _SubmititConfig
        from ._backends.submitit.processor import SubmititOrderedProcessor

        config_options: dict[str, Any] = {
            "folder": folder,
            "array_parallelism": array_parallelism,
            "chunk_size": chunk_size,
            "max_chunk_size": max_chunk_size,
            "max_array_elems": max_array_elems,
            "core_cap": core_cap,
            "slurm_use_srun": slurm_use_srun,
            "slurm_command_proxy": slurm_command_proxy,
            "slurm_command_proxy_dir": slurm_command_proxy_dir,
            "slurm_bin_dir": slurm_bin_dir,
        }
        if parameters is not None:
            config_options["parameters"] = parameters

        implementation = SubmititOrderedProcessor(
            task_function,
            config=_SubmititConfig(**config_options),
            raise_on_first_error=raise_on_first_error,
            log_exceptions=log_exceptions,
            persist_logs=persist_logs,
            progress=progress,
            log_dir=log_dir,
            run_name=run_name,
        )
        return cls._from_implementation("submitit", implementation)

    @property
    def backend(self) -> Literal["local", "submitit"]:
        return self._backend

    def iter_tasks(
        self,
        task_items: TaskItems,
    ) -> TaskIterator[R | TaskFailure]:
        return TaskIterator(self._implementation.iter_tasks(task_items))

    def execute_tasks(self, task_items: TaskItems) -> list[R | TaskFailure]:
        return list(self.iter_tasks(task_items))


__all__ = ["OrderedProcessor"]
