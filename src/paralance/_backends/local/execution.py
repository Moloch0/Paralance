from __future__ import annotations

import time
import traceback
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
from itertools import count
from queue import Empty, SimpleQueue
from typing import Any, Callable, Literal, Optional

from ..._core.batch import TaskBatch, TaskBatchCompletion
from .worker import (
    build_local_batch_request,
    configure_process_start_event_sink,
    execute_local_task_batch,
)


_PROCESS_TERMINATE_GRACE_SEC = 1.0
_START_EVENT_POLL_SEC = 0.05


class LocalExecution:
    """One bounded execution over a local process or thread pool."""

    def __init__(
        self,
        task_function: Callable[..., Any],
        batches: Iterable[TaskBatch],
        *,
        executor_type: Literal["process", "thread"],
        parallelism: int,
        max_pending: int,
        timeout: Optional[float],
        process_start_method: Literal["fork", "spawn", "forkserver"],
        max_reorder_tasks: Optional[int] = None,
    ) -> None:
        self.task_function = task_function
        self.executor_type = executor_type
        self.parallelism = parallelism
        self.max_pending = max_pending
        self.max_reorder_tasks = (
            self.max_pending
            if max_reorder_tasks is None
            else int(max_reorder_tasks)
        )
        if self.max_reorder_tasks <= 0:
            raise ValueError("max_reorder_tasks must be > 0")
        self.timeout = timeout
        self.process_start_method = process_start_method
        self._batches: Optional[Iterator[TaskBatch]] = iter(batches)
        self._pending: dict[Future[Any], TaskBatch] = {}
        self._future_by_task_index: dict[int, Future[Any]] = {}

        # Indexes handed to the ordered-result layer but still blocked behind
        # an earlier unfinished task. Their count is the actual reorder
        # pressure that must remain bounded.
        self._next_frontier_index = 0
        self._out_of_order_indexes: set[int] = set()

        # Timeout starts when the worker enters execute_local_task_batch(),
        # not when the Future is placed in the executor queue.
        self._start_event_tokens = count()
        self._start_event_sink: Any = None
        self._process_context: Any = None
        if self.timeout is not None:
            if self.executor_type == "thread":
                self._start_event_sink = SimpleQueue()
            else:
                import multiprocessing as mp

                self._process_context = mp.get_context(
                    self.process_start_method
                )
                self._start_event_sink = self._process_context.Queue()
        self._awaiting_start: dict[int, Future[Any]] = {}
        self._start_token_by_future: dict[Future[Any], int] = {}
        self._deadlines: dict[Future[Any], float] = {}
        self._deadline_heap: list[tuple[float, int, Future[Any]]] = []
        self._abandon_running = False
        self._closed = False
        self._executor = self._create_executor()
        try:
            self._fill_pending()
        except BaseException:
            self.cancel()
            self.close(wait=False)
            raise

    def __enter__(self) -> LocalExecution:
        return self

    def __exit__(self, exc_type, exc, traceback_object) -> None:
        if exc_type is not None:
            self.cancel()
        self.close(wait=exc_type is None)

    def _create_executor(
        self,
    ) -> ProcessPoolExecutor | ThreadPoolExecutor:
        if self.executor_type == "thread":
            return ThreadPoolExecutor(max_workers=self.parallelism)

        if self._process_context is None:
            import multiprocessing as mp

            self._process_context = mp.get_context(
                self.process_start_method
            )

        executor_options: dict[str, Any] = {
            "max_workers": self.parallelism,
            "mp_context": self._process_context,
        }
        if self._start_event_sink is not None:
            executor_options.update(
                initializer=configure_process_start_event_sink,
                initargs=(self._start_event_sink,),
            )
        return ProcessPoolExecutor(
            **executor_options,
        )

    def _submit(self, batch: TaskBatch) -> Future[Any]:
        start_event_token = None
        start_event_sink = None
        if self.timeout is not None:
            if len(batch.tasks) != 1:
                raise ValueError(
                    "Local timeout requires exactly one logical task per "
                    "batch."
                )
            start_event_token = next(self._start_event_tokens)
            if self.executor_type == "thread":
                start_event_sink = self._start_event_sink

        request = build_local_batch_request(
            self.task_function,
            batch,
            start_event_token=start_event_token,
            start_event_sink=start_event_sink,
        )
        future = self._executor.submit(execute_local_task_batch, request)
        if start_event_token is not None:
            self._awaiting_start[start_event_token] = future
            self._start_token_by_future[future] = start_event_token
        return future

    def _track_pending(
        self,
        future: Future[Any],
        batch: TaskBatch,
    ) -> None:
        self._pending[future] = batch
        for task in batch.tasks:
            self._future_by_task_index[task.index] = future

    def _forget_start_tracking(self, future: Future[Any]) -> None:
        token = self._start_token_by_future.pop(future, None)
        if token is not None:
            self._awaiting_start.pop(token, None)

    def _pop_pending(
        self,
        future: Future[Any],
    ) -> Optional[TaskBatch]:
        batch = self._pending.pop(future, None)
        if batch is None:
            return None
        for task in batch.tasks:
            if self._future_by_task_index.get(task.index) is future:
                self._future_by_task_index.pop(task.index, None)
        self._deadlines.pop(future, None)
        self._forget_start_tracking(future)
        return batch

    def _fill_pending(self) -> None:
        if self._batches is None:
            return
        while len(self._pending) < self.max_pending:
            try:
                batch = next(self._batches)
            except StopIteration:
                self._batches = None
                return
            future = self._submit(batch)
            self._track_pending(future, batch)

    def _drain_start_events(self) -> None:
        if self._start_event_sink is None or self.timeout is None:
            return
        while True:
            try:
                token, started_at = self._start_event_sink.get_nowait()
            except Empty:
                return
            except (EOFError, OSError):
                return

            future = self._awaiting_start.pop(token, None)
            if future is None or future not in self._pending:
                continue
            self._start_token_by_future.pop(future, None)
            deadline = float(started_at) + self.timeout
            self._deadlines[future] = deadline
            heappush(
                self._deadline_heap,
                (deadline, id(future), future),
            )

    def _clean_deadline_heap(self) -> None:
        while (
            self._deadline_heap
            and self._deadline_heap[0][2] not in self._pending
        ):
            heappop(self._deadline_heap)

    def _record_delivery(self, batch: TaskBatch) -> None:
        for task in batch.tasks:
            if task.index >= self._next_frontier_index:
                self._out_of_order_indexes.add(task.index)
        while self._next_frontier_index in self._out_of_order_indexes:
            self._out_of_order_indexes.remove(
                self._next_frontier_index
            )
            self._next_frontier_index += 1

    def _is_reorder_backpressured(self) -> bool:
        return (
            len(self._out_of_order_indexes)
            >= self.max_reorder_tasks
        )

    @staticmethod
    def _batch_frontier(batch: TaskBatch) -> int:
        return min(task.index for task in batch.tasks)

    def _wait_targets(self) -> set[Future[Any]]:
        if not self._is_reorder_backpressured():
            return set(self._pending)

        frontier_future = self._future_by_task_index.get(
            self._next_frontier_index
        )
        if frontier_future is not None:
            return {frontier_future}

        # This is only a defensive fallback. LocalBatchPlanner submits batches
        # in frontier order, so the exact frontier should normally be pending
        # before the reorder window fills.
        nearest = min(
            self._pending,
            key=lambda future: self._batch_frontier(
                self._pending[future]
            ),
        )
        return {nearest}

    def _wait_timeout(self) -> Optional[float]:
        self._clean_deadline_heap()
        wait_timeout = None
        if self._deadline_heap:
            wait_timeout = max(
                0.0,
                self._deadline_heap[0][0] - time.monotonic(),
            )
        if self._awaiting_start:
            wait_timeout = (
                _START_EVENT_POLL_SEC
                if wait_timeout is None
                else min(wait_timeout, _START_EVENT_POLL_SEC)
            )
        return wait_timeout

    def _select_completed(
        self,
        done: set[Future[Any]],
    ) -> Future[Any]:
        return min(
            done,
            key=lambda future: self._batch_frontier(
                self._pending[future]
            ),
        )

    def _broken_pool_error(
        self,
        exc: BrokenProcessPool,
    ) -> BrokenProcessPool:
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
        return BrokenProcessPool(f"{exc} Worker states: {detail}")

    def _completed_future(
        self,
        future: Future[Any],
        batch: TaskBatch,
    ) -> TaskBatchCompletion:
        try:
            result = future.result()
        except BrokenProcessPool as exc:
            return TaskBatchCompletion(
                batch=batch,
                transport_error=self._broken_pool_error(exc),
                transport_traceback=traceback.format_exc(),
            )
        except Exception as exc:
            return TaskBatchCompletion(
                batch=batch,
                transport_error=exc,
                transport_traceback=traceback.format_exc(),
            )
        return TaskBatchCompletion(batch=batch, result=result)

    def completions(self) -> Iterator[TaskBatchCompletion]:
        while self._pending or self._batches is not None:
            if not self._pending:
                self._fill_pending()
                if not self._pending:
                    return

            self._drain_start_events()
            done, _ = wait(
                self._wait_targets(),
                timeout=self._wait_timeout(),
                return_when=FIRST_COMPLETED,
            )

            self._drain_start_events()
            if done:
                future = self._select_completed(done)
                batch = self._pop_pending(future)
                if batch is None:
                    continue
                self._record_delivery(batch)
                yield self._completed_future(future, batch)
                if not self._is_reorder_backpressured():
                    self._fill_pending()
                continue

            self._clean_deadline_heap()
            now = time.monotonic()
            if (
                self._deadline_heap
                and self._deadline_heap[0][0] <= now
            ):
                _, _, future = heappop(self._deadline_heap)
                if future.done():
                    # A non-frontier Future may finish while reorder
                    # backpressure makes us wait on the frontier Future only.
                    # Do not turn that already-completed work into a timeout;
                    # keep its result pending until normal completion
                    # consumption resumes.
                    self._deadlines.pop(future, None)
                    continue
                batch = self._pop_pending(future)
                if batch is None:
                    continue
                self._abandon_running = True
                future.cancel()
                self._record_delivery(batch)
                yield TaskBatchCompletion(
                    batch=batch,
                    transport_error=TimeoutError(
                        "Task exceeded its soft execution timeout of "
                        f"{self.timeout} seconds after starting."
                    ),
                )
                if not self._is_reorder_backpressured():
                    self._fill_pending()

    def cancel(self) -> None:
        self._abandon_running = True
        self._batches = None
        for future in self._pending:
            future.cancel()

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

    def _terminate_workers(self) -> None:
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

    def close(self, *, wait: bool) -> None:
        if self._closed:
            return
        self._closed = True
        if self._abandon_running or not wait:
            self._terminate_workers()
        else:
            self._shutdown_executor(
                self._executor,
                wait_for_running=True,
            )
        self._pending.clear()
        self._future_by_task_index.clear()
        self._out_of_order_indexes.clear()
        self._awaiting_start.clear()
        self._start_token_by_future.clear()
        self._deadlines.clear()
        self._deadline_heap.clear()
        if (
            self.executor_type == "process"
            and self._start_event_sink is not None
        ):
            try:
                self._start_event_sink.close()
                self._start_event_sink.join_thread()
            except (AttributeError, OSError):
                pass


__all__ = ["LocalExecution"]
