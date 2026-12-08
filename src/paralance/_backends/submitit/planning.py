from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from heapq import heapify, heappop, heappush

from ..._core.batch import TaskBatch, normalize_task_cost
from ..._core.input import IndexedTask
from .config import _SubmititConfig


@dataclass(frozen=True, slots=True)
class SubmititArrayPlan:
    """Task batches submitted together by one Submitit map_array call."""

    batches: tuple[TaskBatch, ...]
    array_parallelism: int


@dataclass(frozen=True, slots=True)
class SubmititPlan:
    """Complete static Submitit plan, possibly containing multiple arrays."""

    arrays: tuple[SubmititArrayPlan, ...]


class SubmititPlanner:
    """Plan tasks into Slurm arrays and cost-balanced array elements."""

    def __init__(self, config: _SubmititConfig) -> None:
        self.config = config

    @staticmethod
    def _balanced_batches(
        tasks: Sequence[IndexedTask],
        *,
        chunk_size: int,
    ) -> tuple[TaskBatch, ...]:
        if not tasks:
            return ()

        costs = [normalize_task_cost(task.cost) for task in tasks]
        batch_count = math.ceil(len(tasks) / chunk_size)
        if all(cost == costs[0] for cost in costs[1:]):
            return tuple(
                TaskBatch(
                    tasks=tuple(tasks[start : start + chunk_size]),
                    estimated_cost=sum(
                        costs[start : start + chunk_size]
                    ),
                )
                for start in range(0, len(tasks), chunk_size)
            )

        batches: list[list[IndexedTask]] = [
            [] for _ in range(batch_count)
        ]
        loads = [0.0 for _ in range(batch_count)]
        available = [(0.0, index) for index in range(batch_count)]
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

        return tuple(
            TaskBatch(
                tasks=tuple(batch),
                estimated_cost=loads[index],
            )
            for index, batch in enumerate(batches)
            if batch
        )

    def _task_groups(
        self,
        tasks: Sequence[IndexedTask],
    ) -> list[tuple[Sequence[IndexedTask], int]]:
        task_count = len(tasks)
        if self.config.max_chunk_size is None:
            chunk_size = max(
                self.config.chunk_size,
                math.ceil(task_count / self.config.max_array_elems),
            )
            return [(tasks, chunk_size)]

        groups: list[tuple[Sequence[IndexedTask], int]] = []
        max_chunk_size = self.config.max_chunk_size
        array_capacity = self.config.max_array_elems * max_chunk_size
        start = 0
        while start < task_count:
            remaining = task_count - start
            required_chunk_size = max(
                self.config.chunk_size,
                math.ceil(remaining / self.config.max_array_elems),
            )
            if required_chunk_size <= max_chunk_size:
                groups.append((tasks[start:], required_chunk_size))
                break

            end = min(task_count, start + array_capacity)
            groups.append((tasks[start:end], max_chunk_size))
            start = end
        return groups

    def plan(self, tasks: Iterable[IndexedTask]) -> SubmititPlan:
        materialized = tuple(tasks)
        if not materialized:
            return SubmititPlan(arrays=())

        arrays = []
        for group, chunk_size in self._task_groups(materialized):
            batches = self._balanced_batches(
                group,
                chunk_size=chunk_size,
            )
            if len(batches) > self.config.max_array_elems:
                raise RuntimeError(
                    "Submitit planning produced more array elements than "
                    "max_array_elems."
                )
            arrays.append(
                SubmititArrayPlan(
                    batches=batches,
                    array_parallelism=self.config.parallelism_for_array(
                        len(batches)
                    ),
                )
            )
        return SubmititPlan(arrays=tuple(arrays))


__all__ = [
    "SubmititArrayPlan",
    "SubmititPlan",
    "SubmititPlanner",
]
