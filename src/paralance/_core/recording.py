from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from loguru import logger
from tqdm.auto import tqdm

from ..failure import TaskFailure
from .input import payload_as_mapping
from .interpretation import IndexedOutcome


@dataclass(frozen=True)
class RunLogPaths:
    run_id: str
    run_dir: Path
    meta_path: Path
    errors_path: Path


def _safe_repr(value: Any, max_len: int = 4000) -> str:
    try:
        text = repr(value)
    except Exception:
        text = f"<unreprable {type(value).__name__}>"
    if len(text) > max_len:
        return text[:max_len] + "...<truncated>"
    return text


class RunRecorder:
    """Record progress, task failures, and persistent run metadata."""

    def __init__(
        self,
        task_function: Callable[..., Any],
        *,
        processor_name: str,
        total: Optional[int],
        log_exceptions: bool,
        persist_logs: bool,
        progress: bool,
        log_dir: str,
        run_name: Optional[str],
        progress_desc: str = "Processing Tasks",
        progress_refresh_sec: float = 0.5,
    ) -> None:
        self.task_function = task_function
        self.processor_name = processor_name
        self.total = total
        self.log_exceptions = log_exceptions
        self.progress = bool(progress)
        self.progress_desc = progress_desc
        self.progress_refresh_sec = max(0.0, float(progress_refresh_sec))
        self.ok = 0
        self.err = 0
        self._next_refresh_at = time.monotonic()
        self._progress: Any = None
        self.log_paths = self._create_log_paths(
            persist_logs=persist_logs,
            log_dir=log_dir,
            run_name=run_name,
        )

    def __enter__(self) -> RunRecorder:
        if self.progress:
            self._progress = tqdm(total=self.total, desc=self.progress_desc)
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._progress is not None:
            self._progress.set_postfix(ok=self.ok, err=self.err)
            self._progress.close()
            self._progress = None

    def _create_log_paths(
        self,
        *,
        persist_logs: bool,
        log_dir: str,
        run_name: Optional[str],
    ) -> Optional[RunLogPaths]:
        if not persist_logs:
            return None

        run_id = run_name or (
            datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
        )
        run_dir = Path(log_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        paths = RunLogPaths(
            run_id=run_id,
            run_dir=run_dir,
            meta_path=run_dir / "meta.json",
            errors_path=run_dir / "errors.jsonl",
        )
        if paths.errors_path.exists():
            paths.errors_path.unlink()

        meta = {
            "run_id": run_id,
            "start_time": time.strftime(
                "%Y-%m-%d %H:%M:%S",
                time.localtime(),
            ),
            "num_tasks": self.total,
            "task_function": getattr(
                self.task_function,
                "__name__",
                str(self.task_function),
            ),
            "persist_logs": persist_logs,
            "processor": self.processor_name,
            "status": "running",
            "errors_path": str(paths.errors_path),
        }
        paths.meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return paths

    def _record_failure(self, outcome: IndexedOutcome) -> None:
        result = outcome.value
        if not isinstance(result, TaskFailure):
            return

        if self.log_exceptions:
            logger.error(
                "Task {} failed: {}\n{}",
                outcome.task.index,
                result.message_or_default(),
                result.traceback or "",
            )

        if self.log_paths is None:
            return
        record = {
            "type": "task_error",
            "timestamp": time.strftime(
                "%Y-%m-%d %H:%M:%S",
                time.localtime(),
            ),
            "time": time.time(),
            "index": outcome.task.index,
            "payload": _safe_repr(
                payload_as_mapping(outcome.task.payload)
            ),
            "cost": outcome.task.cost,
            "message": result.message_or_default(),
            "traceback": result.traceback,
        }
        if result.backend is not None:
            record["backend"] = result.backend

        line = json.dumps(
            record,
            ensure_ascii=False,
            default=_safe_repr,
        ) + "\n"
        with self.log_paths.errors_path.open("a", encoding="utf-8") as file:
            file.write(line)
            file.flush()
            os.fsync(file.fileno())

    def record(self, outcomes: Iterable[IndexedOutcome]) -> None:
        materialized = tuple(outcomes)
        has_failure = False
        for outcome in materialized:
            if outcome.failed:
                self.err += 1
                has_failure = True
                self._record_failure(outcome)
            else:
                self.ok += 1

        if self._progress is None:
            return
        self._progress.update(len(materialized))
        now = time.monotonic()
        if has_failure or now >= self._next_refresh_at:
            self._progress.set_postfix(ok=self.ok, err=self.err)
            self._next_refresh_at = now + self.progress_refresh_sec

    def finalize(self, num_tasks: int, *, status: str) -> None:
        if self.log_paths is None:
            return

        meta = json.loads(
            self.log_paths.meta_path.read_text(encoding="utf-8")
        )
        error_log_count = 0
        if self.log_paths.errors_path.exists():
            with self.log_paths.errors_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                error_log_count = sum(1 for _ in file)
        meta.update(
            {
                "end_time": time.time(),
                "ok": self.ok,
                "err": self.err,
                "error_log_count": error_log_count,
                "num_tasks": num_tasks,
                "status": status,
            }
        )
        self.log_paths.meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


__all__ = ["RunLogPaths", "RunRecorder"]
