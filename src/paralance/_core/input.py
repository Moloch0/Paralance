from __future__ import annotations

import inspect
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional, TypeAlias


CompactTaskPayload: TypeAlias = tuple[tuple[str, ...], tuple[Any, ...], bool]
TaskPayload: TypeAlias = dict[str, Any] | CompactTaskPayload
TaskItem: TypeAlias = dict[str, Any]

if TYPE_CHECKING:
    import pandas as pd

    TaskItems: TypeAlias = Iterable[TaskItem] | pd.DataFrame
else:
    TaskItems = Any


@dataclass(frozen=True, slots=True)
class IndexedTask:
    """One logical task after input normalization."""

    index: int
    payload: TaskPayload
    cost: Optional[float]


def task_items_total(task_items: TaskItems) -> Optional[int]:
    """Return a cheap size hint without consuming an iterable."""
    try:
        return len(task_items)  # type: ignore[arg-type]
    except (TypeError, AttributeError):
        return None


def payload_as_mapping(payload: TaskPayload) -> dict[str, Any]:
    if isinstance(payload, dict):
        return payload
    columns, values, _ = payload
    return dict(zip(columns, values))


class TaskInputAdapter:
    """Normalize DataFrames and mapping iterables into indexed tasks."""

    def __init__(self, task_function: Callable[..., Any]) -> None:
        self.task_function = task_function

    @staticmethod
    def _is_pandas_dataframe(value: Any) -> bool:
        pandas_module = sys.modules.get("pandas")
        if pandas_module is not None:
            dataframe_type = getattr(pandas_module, "DataFrame", None)
            if dataframe_type is not None:
                return isinstance(value, dataframe_type)

        if type(value).__module__.split(".", 1)[0] != "pandas":
            return False

        import pandas as pd

        return isinstance(value, pd.DataFrame)

    def _can_call_positionally(self, columns: tuple[str, ...]) -> bool:
        if len(set(columns)) != len(columns):
            return False
        try:
            parameters = tuple(
                inspect.signature(self.task_function).parameters.values()
            )
        except (TypeError, ValueError):
            return False

        if any(
            parameter.kind is inspect.Parameter.POSITIONAL_ONLY
            for parameter in parameters
        ):
            return False
        positional = tuple(
            parameter
            for parameter in parameters
            if parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        )
        if tuple(
            parameter.name for parameter in positional[: len(columns)]
        ) != columns:
            return False

        supplied = set(columns)
        return all(
            parameter.default is not inspect.Parameter.empty
            or parameter.name in supplied
            or parameter.kind
            in {
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            }
            for parameter in parameters
        )

    @staticmethod
    def _mapping_task(index: int, item: Any) -> IndexedTask:
        if not isinstance(item, dict):
            raise TypeError(
                "parallel task input must be dict, optionally including "
                "a 'cost' field."
            )
        if "cost" not in item:
            return IndexedTask(index=index, payload=item, cost=None)

        payload = dict(item)
        cost = payload.pop("cost")
        return IndexedTask(index=index, payload=payload, cost=cost)

    def _iter_dataframe(self, task_items: Any) -> Iterator[IndexedTask]:
        columns = tuple(task_items.columns)
        try:
            cost_index = columns.index("cost")
        except ValueError:
            cost_index = None

        if cost_index is None:
            call_positionally = self._can_call_positionally(columns)
            for index, values in enumerate(
                task_items.itertuples(index=False, name=None)
            ):
                yield IndexedTask(
                    index=index,
                    payload=(columns, values, call_positionally),
                    cost=None,
                )
            return

        payload_columns = columns[:cost_index] + columns[cost_index + 1 :]
        call_positionally = self._can_call_positionally(payload_columns)
        for index, values in enumerate(
            task_items.itertuples(index=False, name=None)
        ):
            payload_values = values[:cost_index] + values[cost_index + 1 :]
            yield IndexedTask(
                index=index,
                payload=(
                    payload_columns,
                    payload_values,
                    call_positionally,
                ),
                cost=values[cost_index],
            )

    def iter_tasks(self, task_items: TaskItems) -> Iterator[IndexedTask]:
        if self._is_pandas_dataframe(task_items):
            yield from self._iter_dataframe(task_items)
            return

        for index, item in enumerate(task_items):
            yield self._mapping_task(index, item)


__all__ = [
    "CompactTaskPayload",
    "IndexedTask",
    "TaskInputAdapter",
    "TaskItem",
    "TaskItems",
    "TaskPayload",
    "payload_as_mapping",
    "task_items_total",
]
