"""Low-level Submitit and Slurm communication for one array at a time."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Optional, Union

import submitit
from submitit.core import utils as submitit_core_utils
from submitit.helpers import as_completed as submitit_as_completed

from ..._core.invocation import BatchRequest, execute_task_batch
from .config import _SubmititConfig


def _enable_slurm_command_proxy(config: _SubmititConfig) -> None:
    proxy_dir = Path(config.slurm_command_proxy_dir).expanduser().resolve()
    slurm_bin_dir = Path(config.slurm_bin_dir).expanduser().resolve()
    if config.slurm_use_srun:
        raise ValueError(
            "slurm_use_srun must remain False when "
            "slurm_command_proxy=True."
        )

    required = ("sbatch", "sacct", "scancel", "scontrol", "squeue", "srun")
    missing = [
        name
        for name in required
        if not (proxy_dir / name).is_file()
        or not os.access(proxy_dir / name, os.X_OK)
    ]
    if missing:
        raise FileNotFoundError(
            f"Slurm command proxy is incomplete under {proxy_dir}: {missing}"
        )

    current = [
        part
        for part in os.environ.get("PATH", "").split(os.pathsep)
        if part
    ]
    leading = [str(proxy_dir)]
    if slurm_bin_dir.is_dir():
        leading.append(str(slurm_bin_dir))
    os.environ["PATH"] = os.pathsep.join(
        leading + [part for part in current if part not in leading]
    )
    submitit_core_utils.CommandFunction = _InterruptibleCommandFunction


class _InterruptibleCommandFunction:
    """Submitit command runner that terminates proxy clients on interrupts."""

    def __init__(
        self,
        command: list[str],
        verbose: bool = True,
        cwd: Optional[Union[str, Path]] = None,
        env: Optional[dict[str, str]] = None,
    ) -> None:
        if not isinstance(command, list):
            raise TypeError("The command must be provided as a list")
        self.command = command
        self.verbose = verbose
        self.cwd = None if cwd is None else str(cwd)
        self.env = env

    @staticmethod
    def _stop_process(process: subprocess.Popen) -> None:
        if process.poll() is not None:
            return
        try:
            process.terminate()
        except OSError:
            return
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except OSError:
                return
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                return

    def __call__(self, *args: Any, **kwargs: Any) -> str:
        full_command = (
            self.command
            + [str(value) for value in args]
            + [f"--{key}={value}" for key, value in kwargs.items()]
        )
        if self.verbose:
            print(f'The following command is sent: "{" ".join(full_command)}"')

        with subprocess.Popen(
            full_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            cwd=self.cwd,
            env=self.env,
        ) as process:
            stdout_buffer = io.StringIO()
            stderr_buffer = io.StringIO()
            try:
                submitit_core_utils.copy_process_streams(
                    process,
                    stdout_buffer,
                    stderr_buffer,
                    self.verbose,
                )
                return_code = process.wait()
            except BaseException:
                self._stop_process(process)
                raise

            stdout = stdout_buffer.getvalue().strip()
            stderr = stderr_buffer.getvalue().strip()
            if stderr and return_code and not self.verbose:
                print(stderr, file=sys.stderr)
            if return_code:
                process_error = subprocess.CalledProcessError(
                    return_code,
                    process.args,
                    output=stdout,
                    stderr=stderr,
                )
                raise submitit_core_utils.FailedJobError(
                    stderr
                ) from process_error
        return stdout


class SubmititTransport:
    """Submit planned task batches as explicit Submitit arrays."""

    def __init__(self, config: _SubmititConfig) -> None:
        self.config = config
        if config.slurm_command_proxy:
            _enable_slurm_command_proxy(config)

        folder = str(Path(config.folder).expanduser())
        Path(folder).mkdir(parents=True, exist_ok=True)
        self._executor = submitit.AutoExecutor(folder=folder)
        self._executor.update_parameters(
            **config.parameters,
            slurm_use_srun=config.slurm_use_srun,
        )
        self._jobs: list[submitit.Job] = []
        self._result_cache: dict[int, tuple[bool, Any]] = {}
        self._result_lock = threading.Lock()
        self._closed = False

    def submit_array(
        self,
        requests: Sequence[BatchRequest],
        *,
        array_parallelism: int,
    ) -> list[submitit.Job]:
        if self._closed:
            raise RuntimeError("Cannot submit after shutdown().")
        if len(requests) > self.config.max_array_elems:
            raise ValueError(
                "One Submitit array cannot contain more than "
                "max_array_elems task batches."
            )
        if not requests:
            return []

        resolved_parallelism = min(
            max(1, int(array_parallelism)),
            len(requests),
        )
        self._executor.update_parameters(
            slurm_array_parallelism=resolved_parallelism
        )
        jobs = list(
            self._executor.map_array(execute_task_batch, requests)
        )
        self._jobs.extend(jobs)
        return jobs

    @staticmethod
    def iter_completed(
        jobs: Iterable[submitit.Job],
    ) -> Iterable[submitit.Job]:
        yield from submitit_as_completed(list(jobs))

    def result(self, job: submitit.Job) -> Any:
        key = id(job)
        with self._result_lock:
            cached = self._result_cache.get(key)
        if cached is not None:
            ok, value = cached
            if ok:
                return value
            raise value

        original_timeout = None
        timeout_overridden = False
        try:
            try:
                result_pickle = job.paths.result_pickle
                state = str(job.state).strip().upper()
                if (
                    not result_pickle.exists()
                    and state.startswith("CANCELLED")
                ):
                    original_timeout = getattr(
                        job,
                        "_results_timeout_s",
                        None,
                    )
                    if original_timeout is not None:
                        job._results_timeout_s = 0
                        timeout_overridden = True
            except Exception:
                pass

            value = job.result()
            cached = (True, value)
        except Exception as exc:
            cached = (False, exc)
        finally:
            if timeout_overridden:
                job._results_timeout_s = original_timeout

        with self._result_lock:
            self._result_cache[key] = cached

        ok, value = cached
        if ok:
            return value
        raise value

    @staticmethod
    def cancel(jobs: Iterable[submitit.Job]) -> None:
        for job in jobs:
            try:
                if hasattr(job, "done") and job.done():
                    continue
            except Exception:
                pass
            try:
                job.cancel()
            except Exception:
                pass

    def release(self, jobs: Iterable[submitit.Job]) -> None:
        released = {id(job) for job in tuple(jobs)}
        self._jobs = [job for job in self._jobs if id(job) not in released]
        with self._result_lock:
            for key in released:
                self._result_cache.pop(key, None)

    def shutdown(self, *, wait: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if wait:
            for job in self._jobs:
                try:
                    self.result(job)
                except Exception:
                    pass
        self._jobs.clear()
        with self._result_lock:
            self._result_cache.clear()


def job_info(job: Any) -> dict[str, Any]:
    info: dict[str, Any] = {"job_id": getattr(job, "job_id", None)}
    state = getattr(job, "state", None)
    try:
        info["state"] = state() if callable(state) else state
    except Exception as exc:
        info["state_error"] = repr(exc)

    paths = getattr(job, "paths", None)
    if paths is not None:
        info["paths"] = {}
        for name in ("stdout", "stderr", "submission_file"):
            value = getattr(paths, name, None)
            if value is not None:
                info["paths"][name] = str(value)
    return info


__all__ = ["SubmititTransport", "job_info"]
