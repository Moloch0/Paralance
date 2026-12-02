"""Low-level Submitit transport for planned task groups."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

import submitit
from submitit.core import utils as submitit_core_utils
from submitit.helpers import as_completed as submitit_as_completed

from .scheduling import TaskGroupRequest, run_task_group


DEFAULT_MAX_ARRAY_ELEMS = 1000


@dataclass
class SubmititSpec:
    """Slurm transport and resource configuration only."""

    folder: Union[str, Path] = "submitit_logs"
    parameters: Dict[str, Any] = field(default_factory=dict)
    max_array_elems: int = DEFAULT_MAX_ARRAY_ELEMS
    core_cap: int = DEFAULT_MAX_ARRAY_ELEMS
    slurm_use_srun: bool = False
    slurm_command_proxy: bool = False
    slurm_command_proxy_dir: Union[str, Path] = (
        "~/.local/libexec/slurm-command-proxy"
    )
    slurm_bin_dir: Union[str, Path] = "/opt/gridview/slurm/bin"

    def __post_init__(self) -> None:
        parameters = self.parameters
        if (
            isinstance(parameters, tuple)
            and len(parameters) == 1
            and isinstance(parameters[0], Mapping)
        ):
            parameters = parameters[0]
        if not isinstance(parameters, Mapping):
            raise TypeError("SubmititSpec.parameters must be a mapping.")
        self.parameters = dict(parameters)
        self.max_array_elems = int(self.max_array_elems)
        self.core_cap = int(self.core_cap)
        if self.max_array_elems <= 0:
            raise ValueError("SubmititSpec.max_array_elems must be > 0.")
        if self.core_cap <= 0:
            raise ValueError("SubmititSpec.core_cap must be > 0.")


def _enable_slurm_command_proxy(spec: SubmititSpec) -> None:
    proxy_dir = Path(spec.slurm_command_proxy_dir).expanduser().resolve()
    slurm_bin_dir = Path(spec.slurm_bin_dir).expanduser().resolve()
    if spec.slurm_use_srun:
        raise ValueError(
            "SubmititSpec.slurm_use_srun must remain False when "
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
    def __init__(
        self,
        command: List[str],
        verbose: bool = True,
        cwd: Optional[Union[str, Path]] = None,
        env: Optional[Dict[str, str]] = None,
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
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
                process.wait(timeout=1)
            except (OSError, subprocess.TimeoutExpired):
                pass
        except OSError:
            pass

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


class SubmititTaskExecutor:
    """Map already planned task groups to Slurm array elements."""

    def __init__(self, spec: SubmititSpec, *, parallelism: int) -> None:
        self.spec = spec
        self.parallelism = int(parallelism)
        if self.parallelism <= 0:
            raise ValueError("parallelism must be > 0")
        if self.parallelism > spec.max_array_elems:
            raise ValueError(
                "parallelism cannot exceed "
                "SubmititSpec.max_array_elems"
            )
        if spec.slurm_command_proxy:
            _enable_slurm_command_proxy(spec)
        folder = str(Path(spec.folder).expanduser())
        Path(folder).mkdir(parents=True, exist_ok=True)
        self._executor = submitit.AutoExecutor(folder=folder)
        self._executor.update_parameters(
            **spec.parameters,
            slurm_use_srun=spec.slurm_use_srun,
        )
        self._jobs: list[submitit.Job] = []
        self._closed = False

    def submit(
        self,
        requests: Sequence[TaskGroupRequest],
    ) -> list[submitit.Job]:
        if self._closed:
            raise RuntimeError("Cannot submit after shutdown().")
        if len(requests) > self.spec.max_array_elems:
            raise ValueError(
                "The task plan contains more groups than one Submitit "
                "array can contain."
            )
        if not requests:
            return []

        self._executor.update_parameters(
            slurm_array_parallelism=min(
                self.parallelism,
                len(requests),
            )
        )
        try:
            submitted = list(
                self._executor.map_array(run_task_group, requests)
            )
        except BaseException:
            raise

        self._jobs.extend(submitted)
        return submitted

    @staticmethod
    def iter_completed(
        jobs: Iterable[submitit.Job],
    ) -> Iterator[submitit.Job]:
        yield from submitit_as_completed(list(jobs))

    @staticmethod
    def result(job: submitit.Job) -> Any:
        return job.result()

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
        released = {id(job) for job in jobs}
        self._jobs = [job for job in self._jobs if id(job) not in released]

    def shutdown(self, *, wait: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if wait:
            for job in self._jobs:
                try:
                    job.result()
                except Exception:
                    pass


def job_info(job: Any) -> Dict[str, Any]:
    info: Dict[str, Any] = {"job_id": getattr(job, "job_id", None)}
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


__all__ = [
    "SubmititTaskExecutor",
    "SubmititSpec",
    "job_info",
]
