from __future__ import annotations

from typing import Any, Callable, Generic, Iterator, Literal, Optional, TypeVar

from ..._core.input import TaskInputAdapter, TaskItems, task_items_total
from ..._core.interpretation import ResultInterpreter
from ..._core.ordering import OrderedEmitter
from ..._core.recording import RunRecorder
from ...failure import TaskFailure
from .execution import LocalExecution
from .planning import LocalBatchPlanner


R = TypeVar("R")


class LocalOrderedProcessor(Generic[R]):
    """Execute ordered tasks with a bounded local worker pool."""

    def __init__(
        self,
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
    ) -> None:
        if executor_type not in {"process", "thread"}:
            raise ValueError("executor_type must be 'process' or 'thread'")
        if process_start_method not in {"fork", "spawn", "forkserver"}:
            raise ValueError(
                "process_start_method must be 'fork', 'spawn', or 'forkserver'"
            )

        self.parallelism = int(parallelism)
        if self.parallelism <= 0:
            raise ValueError("parallelism must be > 0")

        if chunk_size is None:
            self.chunk_size = (
                1
                if timeout is not None or raise_on_first_error
                else 96
            )
        else:
            self.chunk_size = int(chunk_size)
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if self.chunk_size > 1 and timeout is not None:
            raise ValueError(
                "chunk_size > 1 is incompatible with per-task timeout"
            )
        if self.chunk_size > 1 and raise_on_first_error:
            raise ValueError(
                "chunk_size > 1 delays raise_on_first_error handling"
            )

        self.max_pending = (
            self.parallelism * 8
            if max_pending is None
            else int(max_pending)
        )
        if self.max_pending <= 0:
            raise ValueError("max_pending must be > 0")
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be > 0")

        self.task_function = task_function
        self.timeout = timeout
        self.executor_type = executor_type
        self.process_start_method = process_start_method
        self.raise_on_first_error = bool(raise_on_first_error)
        self.log_exceptions = bool(log_exceptions)
        self.persist_logs = bool(persist_logs)
        self.progress = bool(progress)
        self.log_dir = log_dir
        self.run_name = run_name

    @staticmethod
    def _raise_failure(outcome: Any) -> None:
        result = outcome.value
        message = (
            result.message_or_default()
            if isinstance(result, TaskFailure)
            else str(result)
        )
        detail = f"Task {outcome.task.index} failed: {message}"
        if isinstance(result, TaskFailure) and result.traceback:
            detail += f"\n\nWorker traceback:\n{result.traceback}"
        raise RuntimeError(detail)

    def iter_tasks(
        self,
        task_items: TaskItems,
    ) -> Iterator[R | TaskFailure]:
        total = task_items_total(task_items)
        num_tasks = 0 if total is None else total
        status = "failed"
        recorder = RunRecorder(
            self.task_function,
            processor_name=type(self).__name__,
            total=total,
            log_exceptions=self.log_exceptions,
            persist_logs=self.persist_logs,
            progress=self.progress,
            log_dir=self.log_dir,
            run_name=self.run_name,
        )

        try:
            with recorder:
                tasks = TaskInputAdapter(self.task_function).iter_tasks(
                    task_items
                )
                batches = LocalBatchPlanner(
                    parallelism=self.parallelism,
                    chunk_size=self.chunk_size,
                    max_pending=self.max_pending,
                ).plan(tasks)
                emitter = OrderedEmitter()
                interpreter = ResultInterpreter()

                with LocalExecution(
                    self.task_function,
                    batches,
                    executor_type=self.executor_type,
                    parallelism=self.parallelism,
                    max_pending=self.max_pending,
                    max_reorder_tasks=(
                        self.max_pending * self.chunk_size
                    ),
                    timeout=self.timeout,
                    process_start_method=self.process_start_method,
                ) as execution:
                    for completion in execution.completions():
                        if total is None:
                            num_tasks += len(completion.batch.tasks)

                        outcomes = interpreter.interpret(completion)
                        recorder.record(outcomes)
                        failure = interpreter.first_failure(outcomes)
                        if failure is not None and self.raise_on_first_error:
                            execution.cancel()
                            self._raise_failure(failure)

                        yield from emitter.accept(outcomes)
            status = "completed"
        except GeneratorExit:
            status = "interrupted"
            raise
        except KeyboardInterrupt:
            status = "interrupted"
            raise
        except Exception:
            status = "failed"
            raise
        finally:
            recorder.finalize(num_tasks, status=status)

__all__ = ["LocalOrderedProcessor"]
