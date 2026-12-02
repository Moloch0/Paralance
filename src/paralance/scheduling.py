from __future__ import annotations

import math
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from typing import Any, Callable, Iterable

from .core import (
    IndexedTask,
    TaskPayload,
    _safe_call_positional,
    _safe_call_task,
)


TaskGroupRequest = tuple[Callable[..., Any], bool, tuple[Any, ...]]


@dataclass(frozen=True)
class TaskGroup:
    """The logical tasks owned by one backend execution handle."""

    tasks: tuple[IndexedTask, ...]
    total_cost: float

    @property
    def payloads(self) -> tuple[TaskPayload, ...]:
        return tuple(task[1] for task in self.tasks)


def normalize_task_cost(cost: Any) -> float:
    if cost is None:
        return 1.0
    try:
        value = float(cost)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(value) or value <= 0:
        return 1.0
    return value


def plan_task_groups(
    tasks: Iterable[IndexedTask],
    parallelism: int,
) -> list[TaskGroup]:
    """Balance all tasks across at most ``parallelism`` task groups."""
    tasks = list(tasks)
    if not tasks:
        return []
    if parallelism <= 0:
        raise ValueError("parallelism must be > 0")

    num_groups = min(len(tasks), parallelism)
    costs = [normalize_task_cost(task[2]) for task in tasks]

    if num_groups == 1:
        return [TaskGroup(tuple(tasks), sum(costs))]

    if all(cost == costs[0] for cost in costs[1:]):
        base_size, remainder = divmod(len(tasks), num_groups)
        groups: list[TaskGroup] = []
        start = 0
        for group_index in range(num_groups):
            group_size = base_size + (group_index < remainder)
            end = start + group_size
            groups.append(
                TaskGroup(
                    tuple(tasks[start:end]),
                    sum(costs[start:end]),
                )
            )
            start = end
        return groups

    groups = [[] for _ in range(num_groups)]
    loads = [0.0 for _ in range(num_groups)]
    available = [(0.0, index) for index in range(num_groups)]
    heapify(available)

    weighted_tasks = sorted(
        zip(tasks, costs),
        key=lambda item: (-item[1], item[0][0]),
    )
    for task, cost in weighted_tasks:
        _, group_index = heappop(available)
        groups[group_index].append(task)
        loads[group_index] += cost
        heappush(available, (loads[group_index], group_index))

    planned = [
        TaskGroup(tuple(group), loads[index])
        for index, group in enumerate(groups)
        if group
    ]
    planned.sort(
        key=lambda group: (
            -group.total_cost,
            min(task[0] for task in group.tasks),
        )
    )
    return planned


def plan_local_task_groups(
    tasks: Iterable[IndexedTask],
    chunksize: int,
) -> list[TaskGroup]:
    """Build capacity-limited local groups, balancing declared task cost."""
    tasks = list(tasks)
    if not tasks:
        return []
    if chunksize <= 0:
        raise ValueError("chunksize must be > 0")

    costs = [normalize_task_cost(task[2]) for task in tasks]
    if all(cost == costs[0] for cost in costs[1:]):
        return [
            TaskGroup(
                tasks=tuple(tasks[start : start + chunksize]),
                total_cost=sum(costs[start : start + chunksize]),
            )
            for start in range(0, len(tasks), chunksize)
        ]

    num_groups = math.ceil(len(tasks) / chunksize)
    groups: list[list[IndexedTask]] = [[] for _ in range(num_groups)]
    loads = [0.0 for _ in range(num_groups)]
    available = [(0.0, index) for index in range(num_groups)]
    heapify(available)

    weighted_tasks = sorted(
        zip(tasks, costs),
        key=lambda item: (-item[1], item[0][0]),
    )
    for task, cost in weighted_tasks:
        load, group_index = heappop(available)
        groups[group_index].append(task)
        loads[group_index] = load + cost
        if len(groups[group_index]) < chunksize:
            heappush(available, (loads[group_index], group_index))

    planned = [
        TaskGroup(tuple(group), loads[index])
        for index, group in enumerate(groups)
        if group
    ]
    planned.sort(
        key=lambda group: (
            -group.total_cost,
            min(task[0] for task in group.tasks),
        )
    )
    return planned


def build_task_group_request(
    task_function: Callable[..., Any],
    group: TaskGroup,
) -> TaskGroupRequest:
    payloads = group.payloads
    if payloads and all(
        not isinstance(payload, dict) and payload[2]
        for payload in payloads
    ):
        return (
            task_function,
            True,
            tuple(payload[1] for payload in payloads),
        )
    return task_function, False, payloads


def run_task_group(request: TaskGroupRequest) -> tuple[Any, ...]:
    """Execute one task group; kept top-level for process pickling."""
    task_function, call_positionally, payloads = request
    if call_positionally:
        return tuple(
            _safe_call_positional(task_function, values)
            for values in payloads
        )
    return tuple(
        _safe_call_task(task_function, payload)
        for payload in payloads
    )


__all__ = [
    "TaskGroup",
    "TaskGroupRequest",
    "build_task_group_request",
    "normalize_task_cost",
    "plan_local_task_groups",
    "plan_task_groups",
    "run_task_group",
]
