from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any, Callable

from .._submitit_executor import (
    SubmititTaskExecutor,
    SubmititSpec,
    job_info,
)
from ..core import IndexedTask
from ..scheduling import (
    TaskGroup,
    build_task_group_request,
    plan_task_groups,
)
from .base import TaskBackend


class SubmititTaskBackend(TaskBackend):
    """Balance tasks into one task group per Submitit array element."""

    def __init__(self, spec: SubmititSpec, *, parallelism: int) -> None:
        self.parallelism = int(parallelism)
        self._executor = SubmititTaskExecutor(
            spec,
            parallelism=parallelism,
        )

    def submit(
        self,
        task_function: Callable[..., Any],
        tasks: Iterable[IndexedTask],
    ) -> dict[Any, TaskGroup]:
        groups = plan_task_groups(tasks, self.parallelism)
        requests = [
            build_task_group_request(task_function, group)
            for group in groups
        ]
        jobs = self._executor.submit(requests)
        if len(jobs) != len(groups):
            self._executor.cancel(jobs)
            raise RuntimeError(
                "Submitit returned a different number of jobs than "
                "the number of submitted task groups."
            )
        return dict(zip(jobs, groups))

    def iter_completed(self, handles: Iterable[Any]) -> Iterator[Any]:
        yield from self._executor.iter_completed(handles)

    def result(self, handle: Any) -> Any:
        return self._executor.result(handle)

    def describe(self, handle: Any) -> dict[str, Any]:
        return job_info(handle)

    def cancel(
        self,
        handles: Iterable[Any],
        *,
        exclude: Iterable[Any] = (),
    ) -> None:
        excluded = {id(handle) for handle in exclude}
        self._executor.cancel(
            handle
            for handle in handles
            if id(handle) not in excluded
        )

    def release(self, handles: Iterable[Any]) -> None:
        self._executor.release(handles)

    def shutdown(self, *, wait: bool) -> None:
        self._executor.shutdown(wait=wait)


__all__ = ["SubmititTaskBackend", "SubmititSpec"]
