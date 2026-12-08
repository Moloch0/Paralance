from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from heapq import heapify, heappop, heappush
from itertools import islice

from ..._core.batch import TaskBatch, normalize_task_cost
from ..._core.input import IndexedTask


class LocalBatchPlanner:
    """Plan bounded local batches from finite windows of a task stream."""

    def __init__(
        self,
        *,
        parallelism: int,
        chunk_size: int,
        max_pending: int,
    ) -> None:
        if parallelism <= 0:
            raise ValueError("parallelism must be > 0")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if max_pending <= 0:
            raise ValueError("max_pending must be > 0")
        self.parallelism = int(parallelism)
        self.chunk_size = int(chunk_size)
        self.window_size = max_pending * self.chunk_size * 2

    @staticmethod
    def _plan_window(
        tasks: Sequence[IndexedTask],
        chunk_size: int,
    ) -> list[tuple[tuple[IndexedTask, ...], float]]:
        costs = [normalize_task_cost(task.cost) for task in tasks]
        if all(cost == costs[0] for cost in costs[1:]):
            return [
                (
                    tuple(tasks[start : start + chunk_size]),
                    sum(costs[start : start + chunk_size]),
                )
                for start in range(0, len(tasks), chunk_size)
            ]

        num_batches = math.ceil(len(tasks) / chunk_size)
        batches: list[list[IndexedTask]] = [
            [] for _ in range(num_batches)
        ]
        loads = [0.0 for _ in range(num_batches)]
        available = [(0.0, index) for index in range(num_batches)]
        heapify(available)

        weighted_tasks = sorted(
            zip(tasks, costs),
            key=lambda item: (-item[1], item[0].index),
        )
        for task, cost in weighted_tasks:
            load, batch_index = heappop(available)
            batches[batch_index].append(task)
            loads[batch_index] = load + cost
            if len(batches[batch_index]) < chunk_size:
                heappush(available, (loads[batch_index], batch_index))

        planned = [
            (tuple(batch), loads[index])
            for index, batch in enumerate(batches)
            if batch
        ]
        # Submit the batch containing the earliest input index first so ordered
        # delivery can always make frontier progress. Keep the remaining
        # batches cost-first: they are already balanced by LPT, and submitting
        # the heaviest residual work early reduces the local long tail.
        frontier_position = min(
            range(len(planned)),
            key=lambda position: min(
                task.index for task in planned[position][0]
            ),
        )
        frontier = planned.pop(frontier_position)
        planned.sort(
            key=lambda item: (
                -item[1],
                min(task.index for task in item[0]),
            )
        )
        return [frontier, *planned]

    def plan(
        self,
        tasks: Iterable[IndexedTask],
    ) -> Iterator[TaskBatch]:
        task_iter = iter(tasks)
        while True:
            window = tuple(islice(task_iter, self.window_size))
            if not window:
                return

            effective_chunk_size = min(
                self.chunk_size,
                max(1, len(window) // self.parallelism),
            )
            for batch_tasks, cost in self._plan_window(
                window,
                effective_chunk_size,
            ):
                yield TaskBatch(
                    tasks=batch_tasks,
                    estimated_cost=cost,
                )


__all__ = ["LocalBatchPlanner"]
