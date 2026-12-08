from __future__ import annotations

from typing import Any, Callable, Generic, Iterator, Optional, TypeVar

from ..._core.input import TaskInputAdapter, TaskItems
from ..._core.interpretation import ResultInterpreter
from ..._core.ordering import OrderedEmitter
from ..._core.recording import RunRecorder
from ...failure import TaskFailure
from .config import _SubmititConfig
from .execution import SubmititExecution
from .planning import SubmititPlanner


R = TypeVar("R")


class SubmititOrderedProcessor(Generic[R]):
    """Execute ordered tasks through explicit Submitit array planning."""

    def __init__(
        self,
        task_function: Callable[..., R],
        *,
        config: _SubmititConfig,
        raise_on_first_error: bool = False,
        log_exceptions: bool = True,
        persist_logs: bool = False,
        progress: bool = True,
        log_dir: str = "./parallel_processor_logs",
        run_name: Optional[str] = None,
    ) -> None:
        self.task_function = task_function
        self.config = config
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
        tasks = tuple(
            TaskInputAdapter(self.task_function).iter_tasks(task_items)
        )
        total = len(tasks)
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
                plan = SubmititPlanner(self.config).plan(tasks)
                emitter = OrderedEmitter()
                interpreter = ResultInterpreter()

                with SubmititExecution(
                    self.task_function,
                    plan,
                    config=self.config,
                ) as execution:
                    execution.submit()
                    for completion in execution.completions():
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
            recorder.finalize(total, status=status)

__all__ = ["SubmititOrderedProcessor"]
