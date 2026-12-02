from __future__ import annotations

import time
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from concurrent.futures.process import BrokenProcessPool
from heapq import heappop, heappush
from itertools import islice
from typing import Any, Callable, Literal, Optional

from ..core import IndexedTask
from ..scheduling import (
    TaskGroup,
    build_task_group_request,
    plan_local_task_groups,
    run_task_group,
)
from .base import TaskBackend


_PROCESS_TERMINATE_GRACE_SEC = 1.0


class LocalTaskBackend(TaskBackend):
    """Run bounded, optionally batched work on local processes or threads."""

    def __init__(
        self,
        *,
        executor_type: Literal["process", "thread"] = "process",
        parallelism: int = 4,
        chunksize: int = 1,
        timeout: Optional[float] = None,
        process_start_method: Literal["fork", "spawn", "forkserver"] = "fork",
    ) -> None:
        if executor_type not in {"process", "thread"}:
            raise ValueError("executor_type must be 'process' or 'thread'")
        if process_start_method not in {"fork", "spawn", "forkserver"}:
            raise ValueError(
                "process_start_method must be 'fork', 'spawn', or 'forkserver'"
            )
        if parallelism <= 0:
            raise ValueError("parallelism must be > 0")
        if chunksize <= 0:
            raise ValueError("chunksize must be > 0")
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be > 0")

        self.executor_type = executor_type
        self.parallelism = int(parallelism)
        self.chunksize = int(chunksize)
        self.max_pending = self.parallelism * 8
        self.planning_window_size = self.max_pending * self.chunksize * 2
        self.timeout = timeout
        self.process_start_method = process_start_method
        self._executor = self._create_executor()
        self._deadlines: dict[Future[Any], float] = {}
        self._deadline_heap: list[tuple[float, int, Future[Any]]] = []
        self._timed_out: set[Future[Any]] = set()
        self._task_function: Optional[Callable[..., Any]] = None
        self._task_groups: Optional[Iterator[TaskGroup]] = None
        self._owned: Optional[dict[Future[Any], TaskGroup]] = None
        self._submission_order: deque[Future[Any]] = deque()
        self._abandon_running = False
        self._closed = False

    def _create_executor(
        self,
    ) -> ProcessPoolExecutor | ThreadPoolExecutor:
        if self.executor_type == "thread":
            return ThreadPoolExecutor(max_workers=self.parallelism)

        import multiprocessing as mp

        return ProcessPoolExecutor(
            max_workers=self.parallelism,
            mp_context=mp.get_context(self.process_start_method),
        )

    def _iter_task_groups(
        self,
        tasks: Iterable[IndexedTask],
    ) -> Iterator[TaskGroup]:
        task_iter = iter(tasks)
        while True:
            window = tuple(
                islice(task_iter, self.planning_window_size)
            )
            if not window:
                return

            effective_chunksize = min(
                self.chunksize,
                max(1, len(window) // self.parallelism),
            )
            yield from plan_local_task_groups(
                window,
                effective_chunksize,
            )

    def _submit_group(
        self,
        task_function: Callable[..., Any],
        group: TaskGroup,
    ) -> Future[Any]:
        request = build_task_group_request(task_function, group)
        future = self._executor.submit(run_task_group, request)
        if self.timeout is not None:
            deadline = time.monotonic() + self.timeout
            self._deadlines[future] = deadline
            heappush(
                self._deadline_heap,
                (deadline, id(future), future),
            )
        return future

    def _fill_pending(
        self,
        task_function: Callable[..., Any],
        owned: dict[Future[Any], TaskGroup],
        pending: set[Future[Any]],
    ) -> None:
        if self._task_groups is None:
            return
        while len(pending) < self.max_pending:
            try:
                group = next(self._task_groups)
            except StopIteration:
                self._task_groups = None
                return
            future = self._submit_group(task_function, group)
            owned[future] = group
            pending.add(future)
            self._submission_order.append(future)

    def submit(
        self,
        task_function: Callable[..., Any],
        tasks: Iterable[IndexedTask],
    ) -> dict[Future[Any], TaskGroup]:
        owned: dict[Future[Any], TaskGroup] = {}
        pending: set[Future[Any]] = set()
        self._task_function = task_function
        self._task_groups = self._iter_task_groups(tasks)
        self._owned = owned
        try:
            self._fill_pending(task_function, owned, pending)
        except BaseException:
            self.cancel(owned)
            raise
        return owned

    def iter_completed(
        self,
        handles: Iterable[Future[Any]],
    ) -> Iterator[Future[Any]]:
        if self._owned is None:
            raise RuntimeError("Local backend has no submitted task run")
        owned = self._owned
        pending = set(handles)

        if self.chunksize > 1 and self.timeout is None:
            while pending:
                future = self._submission_order.popleft()
                if future not in pending:
                    continue
                pending.remove(future)
                yield future
                owned.pop(future, None)
                if self._task_function is None:
                    raise RuntimeError("Local backend lost its task function")
                self._fill_pending(
                    self._task_function,
                    owned,
                    pending,
                )
            return

        while pending:
            while (
                self._deadline_heap
                and self._deadline_heap[0][2] not in pending
            ):
                heappop(self._deadline_heap)

            wait_timeout = None
            if self._deadline_heap:
                wait_timeout = max(
                    0.0,
                    self._deadline_heap[0][0] - time.monotonic(),
                )

            done, _ = wait(
                pending,
                timeout=wait_timeout,
                return_when=FIRST_COMPLETED,
            )
            for future in done:
                pending.remove(future)
                self._deadlines.pop(future, None)
                yield future
                owned.pop(future, None)
                if self._task_function is None:
                    raise RuntimeError("Local backend lost its task function")
                self._fill_pending(
                    self._task_function,
                    owned,
                    pending,
                )

            now = time.monotonic()
            while (
                self._deadline_heap
                and self._deadline_heap[0][0] <= now
            ):
                _, _, future = heappop(self._deadline_heap)
                if future not in pending:
                    continue
                pending.remove(future)
                self._deadlines.pop(future, None)
                self._timed_out.add(future)
                self._abandon_running = True
                future.cancel()
                yield future
                owned.pop(future, None)
                if self._task_function is None:
                    raise RuntimeError("Local backend lost its task function")
                self._fill_pending(
                    self._task_function,
                    owned,
                    pending,
                )

    def result(self, handle: Future[Any]) -> Any:
        if handle in self._timed_out:
            self._timed_out.remove(handle)
            raise TimeoutError(
                f"Task exceeded timeout of {self.timeout} seconds."
            )
        try:
            return handle.result()
        except BrokenProcessPool as exc:
            process_map = getattr(self._executor, "_processes", None)
            process_states = []
            if process_map:
                import signal

                for process in process_map.values():
                    exitcode = process.exitcode
                    if exitcode is None:
                        status = "running"
                    elif exitcode < 0:
                        signal_number = -exitcode
                        try:
                            signal_name = signal.Signals(signal_number).name
                        except ValueError:
                            signal_name = f"signal-{signal_number}"
                        status = f"exitcode={exitcode} ({signal_name})"
                    else:
                        status = f"exitcode={exitcode}"
                    process_states.append(f"pid={process.pid}:{status}")

            detail = ", ".join(process_states) or "unavailable"
            raise BrokenProcessPool(
                f"{exc} Worker states: {detail}"
            ) from exc

    def cancel(
        self,
        handles: Iterable[Future[Any]],
        *,
        exclude: Iterable[Future[Any]] = (),
    ) -> None:
        excluded = {id(handle) for handle in exclude}
        self._abandon_running = True
        self._task_groups = None
        for handle in list(handles):
            if id(handle) not in excluded:
                handle.cancel()

    def release(self, handles: Iterable[Future[Any]]) -> None:
        for handle in list(handles):
            self._deadlines.pop(handle, None)
            self._timed_out.discard(handle)
            if self._owned is not None:
                self._owned.pop(handle, None)

    @staticmethod
    def _shutdown_executor(
        executor: ProcessPoolExecutor | ThreadPoolExecutor,
        *,
        wait_for_running: bool,
    ) -> None:
        try:
            executor.shutdown(
                wait=wait_for_running,
                cancel_futures=not wait_for_running,
            )
        except TypeError:
            executor.shutdown(wait=wait_for_running)

    def _terminate_processes(self) -> None:
        if self.executor_type == "thread":
            self._shutdown_executor(
                self._executor,
                wait_for_running=False,
            )
            return

        kill_workers = getattr(self._executor, "kill_workers", None)
        if callable(kill_workers):
            kill_workers()
            return

        process_map = getattr(self._executor, "_processes", None)
        processes = list(process_map.values()) if process_map else []
        for process in processes:
            if process.is_alive():
                process.terminate()

        deadline = time.monotonic() + _PROCESS_TERMINATE_GRACE_SEC
        for process in processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))

        for process in processes:
            if not process.is_alive():
                continue
            kill = getattr(process, "kill", None)
            if callable(kill):
                kill()
            else:
                process.terminate()
        for process in processes:
            process.join(timeout=_PROCESS_TERMINATE_GRACE_SEC)

        self._shutdown_executor(
            self._executor,
            wait_for_running=False,
        )

    def shutdown(self, *, wait: bool) -> None:
        if self._closed:
            return
        self._closed = True
        if self._abandon_running or not wait:
            self._terminate_processes()
        else:
            self._shutdown_executor(
                self._executor,
                wait_for_running=True,
            )


__all__ = ["LocalTaskBackend"]
