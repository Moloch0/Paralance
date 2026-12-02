from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Any, Optional

from loguru import logger
from tqdm.auto import tqdm

from .backends.base import TaskBackend
from .core import (
    TaskItems,
    TaskResult,
    TaskRun,
    _exception_task_result,
    iter_indexed_tasks,
    task_items_total,
)
from .scheduling import TaskGroup


class OrderedTaskEngine:
    """Backend-independent result accounting and ordered delivery."""

    def __init__(
        self,
        task_function: Callable[..., Any],
        backend_factory: Callable[[], TaskBackend],
        *,
        raise_on_first_error: bool = False,
        log_exceptions: bool = True,
        persist_logs: bool = False,
        log_dir: str = "./parallel_processor_logs",
        run_name: Optional[str] = None,
    ) -> None:
        self.task_function = task_function
        self.backend_factory = backend_factory
        self.raise_on_first_error = raise_on_first_error
        self.log_exceptions = log_exceptions
        self.persist_logs = persist_logs
        self.log_dir = log_dir
        self.run_name = run_name
        self.progress_desc = "Processing Tasks"

    def _on_task_failure(
        self,
        index: int,
        task_result: TaskResult,
    ) -> None:
        if not self.log_exceptions:
            return
        logger.error(
            "Task {} failed: {}\n{}",
            index,
            task_result.message_or_default(),
            task_result.traceback or "",
        )

    @staticmethod
    def _coerce_group_results(
        backend: TaskBackend,
        handle: Any,
        group: TaskGroup,
    ) -> tuple[Any, ...]:
        try:
            result = backend.result(handle)
        except Exception as exc:
            failure = _exception_task_result(exc)
            return (failure,) * len(group.tasks)

        if isinstance(result, (tuple, list)) and len(result) == len(
            group.tasks
        ):
            return tuple(result)

        failure = _exception_task_result(
            RuntimeError(
                "Backend returned an invalid task-group result: expected "
                f"{len(group.tasks)} logical results."
            ),
            traceback_text=None,
        )
        return (failure,) * len(group.tasks)

    def _consume_group(
        self,
        *,
        run: TaskRun,
        backend: TaskBackend,
        handle: Any,
        group: TaskGroup,
        progress: Any,
        next_refresh_at: float,
    ) -> tuple[
        float,
        Optional[tuple[int, Any]],
        tuple[tuple[int, Any], ...],
    ]:
        results = self._coerce_group_results(backend, handle, group)
        first_failure: Optional[tuple[int, Any]] = None
        has_failure = any(
            isinstance(result, TaskResult) and result.is_wrapped_failure()
            for result in results
        )

        if not has_failure:
            run.ok += len(results)
            consumed = tuple(
                (task[0], result)
                for task, result in zip(group.tasks, results)
            )
        else:
            backend_info = backend.describe(handle)
            consumed_list: list[tuple[int, Any]] = []
            for task, task_result in zip(group.tasks, results):
                index, _, _ = task
                result, failed = run.consume(
                    task,
                    task_result,
                    backend=backend_info,
                    on_failure=self._on_task_failure,
                )
                consumed_list.append((index, result))
                if failed and first_failure is None:
                    first_failure = (index, result)
            consumed = tuple(consumed_list)

        progress.update(len(group.tasks))
        now = time.monotonic()
        if run.should_refresh(
            failed=first_failure is not None,
            now=now,
            next_refresh_at=next_refresh_at,
        ):
            progress.set_postfix(ok=run.ok, err=run.err)
            next_refresh_at = now + run.progress_refresh_sec

        return next_refresh_at, first_failure, consumed

    def iter_tasks(self, task_items: TaskItems) -> Iterator[Any]:
        total = task_items_total(task_items)
        run = TaskRun(
            self.task_function,
            processor_name=type(self).__name__,
            total=total,
            persist_logs=self.persist_logs,
            log_dir=self.log_dir,
            run_name=self.run_name,
        )
        backend = self.backend_factory()
        current: dict[Any, TaskGroup] = {}
        num_tasks = 0 if total is None else total
        next_yield_index = 0

        try:
            with backend:
                try:
                    with tqdm(
                        total=total,
                        desc=self.progress_desc,
                    ) as progress:
                        next_refresh_at = time.monotonic()
                        current = backend.submit(
                            self.task_function,
                            iter_indexed_tasks(
                                task_items,
                                self.task_function,
                            ),
                        )
                        ready: dict[int, Any] = {}

                        for handle in backend.iter_completed(current):
                            group = current[handle]
                            if total is None:
                                num_tasks += len(group.tasks)
                            (
                                next_refresh_at,
                                failure,
                                consumed,
                            ) = self._consume_group(
                                run=run,
                                backend=backend,
                                handle=handle,
                                group=group,
                                progress=progress,
                                next_refresh_at=next_refresh_at,
                            )

                            if (
                                failure is not None
                                and self.raise_on_first_error
                            ):
                                backend.cancel(
                                    current,
                                    exclude=[handle],
                                )
                                index, result = failure
                                message = (
                                    result.message_or_default()
                                    if isinstance(result, TaskResult)
                                    else str(result)
                                )
                                raise RuntimeError(
                                    f"Task {index} failed: {message}"
                                )

                            contiguous = bool(consumed) and all(
                                index == next_yield_index + offset
                                for offset, (index, _) in enumerate(consumed)
                            )
                            if contiguous:
                                for _, result in consumed:
                                    yield result
                                    next_yield_index += 1
                                while next_yield_index in ready:
                                    yield ready.pop(next_yield_index)
                                    next_yield_index += 1
                                continue

                            for index, result in consumed:
                                ready[index] = result
                            while next_yield_index in ready:
                                yield ready.pop(next_yield_index)
                                next_yield_index += 1

                        backend.release(current)
                        current = {}

                        progress.set_postfix(ok=run.ok, err=run.err)
                except BaseException:
                    backend.cancel(current)
                    backend.release(current)
                    raise
        except GeneratorExit:
            run.finalize(num_tasks, status="interrupted")
            raise
        except KeyboardInterrupt:
            run.finalize(num_tasks, status="interrupted")
            raise
        except Exception:
            run.finalize(num_tasks, status="failed")
            raise

        run.finalize(num_tasks, status="completed")

    def execute_tasks(self, task_items: TaskItems) -> list[Any]:
        return list(self.iter_tasks(task_items))


__all__ = ["OrderedTaskEngine"]
