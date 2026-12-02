from __future__ import annotations

import json
import inspect
import os
import sys
import time
import traceback
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple, Union


CompactTaskPayload = Tuple[Tuple[str, ...], Tuple[Any, ...], bool]
TaskPayload = Union[Dict[str, Any], CompactTaskPayload]
TaskItem = Dict[str, Any]
if TYPE_CHECKING:
    import pandas as pd

    TaskItems = Union[Iterable[TaskItem], pd.DataFrame]
else:
    TaskItems = Any
IndexedTask = Tuple[int, TaskPayload, Optional[float]]


def _is_pandas_dataframe(value: Any) -> bool:
    """Recognize DataFrames without importing pandas in spawned workers."""
    pandas_module = sys.modules.get("pandas")
    if pandas_module is not None:
        dataframe_type = getattr(pandas_module, "DataFrame", None)
        if dataframe_type is not None:
            return isinstance(value, dataframe_type)

    if type(value).__module__.split(".", 1)[0] != "pandas":
        return False

    import pandas as pd

    return isinstance(value, pd.DataFrame)


@dataclass(frozen=True)
class TaskResult:
    ok: bool
    output: Any = None
    message: Optional[str] = None
    traceback: Optional[str] = None
    backend: Optional[Dict[str, Any]] = None
    wrapped_failure: bool = False

    @classmethod
    def success(cls, output: Any) -> TaskResult:
        return cls(ok=True, output=output)

    @classmethod
    def failure(
        cls,
        message: str,
        *,
        traceback_text: Optional[str] = None,
        backend: Optional[Dict[str, Any]] = None,
    ) -> TaskResult:
        return cls(
            ok=False,
            output=None,
            message=message,
            traceback=traceback_text,
            backend=backend,
            wrapped_failure=True,
        )

    def message_or_default(self) -> str:
        return self.message or "Task execution failed."

    def is_wrapped_failure(self) -> bool:
        return self.wrapped_failure and not self.ok

    def with_backend(self, backend: Optional[Dict[str, Any]]) -> TaskResult:
        if self.ok or backend is None or self.backend == backend:
            return self
        return replace(self, backend=backend)


@dataclass(frozen=True)
class ParallelLogState:
    run_id: str
    run_dir: Path
    meta_path: Path
    errors_path: Path


def _extract_payload_and_cost(item: Any) -> Tuple[TaskPayload, Optional[float]]:
    if not isinstance(item, dict):
        raise TypeError(
            "parallel task input must be dict, optionally including a 'cost' field."
        )

    if "cost" not in item:
        return item, None
    cost = item["cost"]

    payload = dict(item)
    payload.pop("cost", None)
    return payload, cost


def task_items_total(task_items: TaskItems) -> Optional[int]:
    """Return a cheap size hint without consuming an iterable."""
    try:
        return len(task_items)  # type: ignore[arg-type]
    except (TypeError, AttributeError):
        return None


def iter_task_items(task_items: TaskItems) -> Iterator[TaskItem]:
    """Iterate over task dictionaries without materializing the full input."""
    if _is_pandas_dataframe(task_items):
        columns = list(task_items.columns)
        for values in task_items.itertuples(index=False, name=None):
            yield dict(zip(columns, values))
        return

    yield from task_items


def _can_call_positionally(
    task_function: Optional[Callable[..., Any]],
    columns: Tuple[str, ...],
) -> bool:
    if task_function is None or len(set(columns)) != len(columns):
        return False
    try:
        parameters = tuple(inspect.signature(task_function).parameters.values())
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
    if tuple(parameter.name for parameter in positional[: len(columns)]) != columns:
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


def iter_indexed_tasks(
    task_items: TaskItems,
    task_function: Optional[Callable[..., Any]] = None,
) -> Iterator[IndexedTask]:
    """Lazily attach stable input indexes and extract scheduler metadata."""
    if _is_pandas_dataframe(task_items):
        columns = tuple(task_items.columns)
        try:
            cost_index = columns.index("cost")
        except ValueError:
            cost_index = None

        if cost_index is None:
            call_positionally = _can_call_positionally(
                task_function,
                columns,
            )
            for index, values in enumerate(
                task_items.itertuples(index=False, name=None)
            ):
                yield index, (columns, values, call_positionally), None
            return

        payload_columns = columns[:cost_index] + columns[cost_index + 1 :]
        call_positionally = _can_call_positionally(
            task_function,
            payload_columns,
        )
        for index, values in enumerate(
            task_items.itertuples(index=False, name=None)
        ):
            payload_values = values[:cost_index] + values[cost_index + 1 :]
            yield (
                index,
                (payload_columns, payload_values, call_positionally),
                values[cost_index],
            )
        return

    for index, item in enumerate(iter_task_items(task_items)):
        payload, cost = _extract_payload_and_cost(item)
        yield index, payload, cost


def _format_exception_message(exc: BaseException) -> str:
    detail = str(exc).strip()
    exc_name = type(exc).__name__
    return f"{exc_name}: {detail}" if detail else exc_name


def _exception_task_result(
    exc: BaseException,
    *,
    traceback_text: Optional[str] = None,
) -> TaskResult:
    if traceback_text is None:
        traceback_text = traceback.format_exc()
        if traceback_text == "NoneType: None\n":
            traceback_text = None

    return TaskResult.failure(
        _format_exception_message(exc),
        traceback_text=traceback_text,
    )


def _safe_call_task(func: Callable[..., Any], payload: TaskPayload) -> Any:
    try:
        if isinstance(payload, dict):
            return func(**payload)
        columns, values, call_positionally = payload
        if call_positionally:
            return func(*values)
        return func(**dict(zip(columns, values)))
    except BaseException as exc:
        return _exception_task_result(exc)


def _safe_call_positional(
    func: Callable[..., Any],
    values: Tuple[Any, ...],
) -> Any:
    try:
        return func(*values)
    except BaseException as exc:
        return _exception_task_result(exc)


def _payload_for_log(payload: TaskPayload) -> Dict[str, Any]:
    if isinstance(payload, dict):
        return payload
    columns, values, _ = payload
    return dict(zip(columns, values))


def _safe_repr(value: Any, max_len: int = 4000) -> str:
    try:
        text = repr(value)
    except Exception:
        text = f"<unreprable {type(value).__name__}>"
    if len(text) > max_len:
        return text[:max_len] + "...<truncated>"
    return text


def _json_default(value: Any) -> str:
    return _safe_repr(value)


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    line = json.dumps(record, ensure_ascii=False, default=_json_default) + "\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def _count_jsonl_records(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


class TaskRun:
    """Shared result accounting and optional persistent error logging."""

    def __init__(
        self,
        task_function: Callable[..., Any],
        *,
        processor_name: str,
        total: Optional[int],
        persist_logs: bool = False,
        log_dir: str = "./parallel_processor_logs",
        run_name: Optional[str] = None,
        progress_refresh_sec: float = 0.5,
    ) -> None:
        self.task_function = task_function
        self.processor_name = processor_name
        self.progress_refresh_sec = max(0.0, float(progress_refresh_sec))
        self.ok = 0
        self.err = 0
        self.log_state = self._build_log_state(
            total=total,
            persist_logs=persist_logs,
            log_dir=log_dir,
            run_name=run_name,
        )

    def should_refresh(
        self,
        *,
        failed: bool,
        now: float,
        next_refresh_at: float,
    ) -> bool:
        return failed or now >= next_refresh_at

    def _build_log_state(
        self,
        *,
        total: Optional[int],
        persist_logs: bool,
        log_dir: str,
        run_name: Optional[str],
    ) -> Optional[ParallelLogState]:
        if not persist_logs:
            return None

        run_id = run_name or (
            datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
        )
        run_dir = Path(log_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        state = ParallelLogState(
            run_id=run_id,
            run_dir=run_dir,
            meta_path=run_dir / "meta.json",
            errors_path=run_dir / "errors.jsonl",
        )
        if state.errors_path.exists():
            state.errors_path.unlink()

        meta = {
            "run_id": run_id,
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            "num_tasks": total,
            "task_function": getattr(self.task_function, "__name__", str(self.task_function)),
            "persist_logs": persist_logs,
            "processor": self.processor_name,
            "status": "running",
            "errors_path": str(state.errors_path),
        }
        state.meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return state

    def _record_error(
        self,
        task: IndexedTask,
        result: TaskResult,
    ) -> None:
        if self.log_state is None:
            return
        index, payload, cost = task

        record = {
            "type": "task_error",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            "time": time.time(),
            "index": index,
            "payload": _safe_repr(_payload_for_log(payload)),
            "cost": cost,
            "message": result.message_or_default(),
            "traceback": result.traceback,
        }
        if result.backend is not None:
            record["backend"] = result.backend
        _append_jsonl(self.log_state.errors_path, record)

    def consume(
        self,
        task: IndexedTask,
        task_result: Any,
        *,
        backend: Optional[Dict[str, Any]] = None,
        on_failure: Optional[Callable[[int, TaskResult], None]] = None,
    ) -> Tuple[Any, bool]:
        index, _, _ = task
        result = task_result
        if isinstance(result, TaskResult) and result.is_wrapped_failure():
            result = result.with_backend(backend)
        if not isinstance(result, TaskResult) or not result.is_wrapped_failure():
            self.ok += 1
            return result, False

        self.err += 1
        if on_failure is not None:
            on_failure(index, result)
        self._record_error(task, result)
        return result, True

    def finalize(
        self,
        num_tasks: int,
        *,
        status: str,
    ) -> None:
        if self.log_state is None:
            return

        meta = json.loads(self.log_state.meta_path.read_text(encoding="utf-8"))
        meta.update(
            {
                "end_time": time.time(),
                "ok": self.ok,
                "err": self.err,
                "error_log_count": _count_jsonl_records(
                    self.log_state.errors_path
                ),
                "num_tasks": num_tasks,
                "status": status,
            }
        )
        self.log_state.meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
