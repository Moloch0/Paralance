from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


DEFAULT_MAX_ARRAY_ELEMS = 1888


def _default_parameters() -> dict[str, Any]:
    return {
        "slurm_partition": "normal",
        "timeout_min": 60 * 24 * 7,
        "cpus_per_task": 1,
        "mem_gb": 7,
        "nodes": 1,
    }


@dataclass
class _SubmititConfig:
    """Validated internal Submitit planning and transport configuration."""

    folder: str | Path = "submitit_logs"
    parameters: Mapping[str, Any] = field(
        default_factory=_default_parameters
    )
    array_parallelism: Optional[int] = None
    chunk_size: int = 1
    max_chunk_size: Optional[int] = None
    max_array_elems: int = DEFAULT_MAX_ARRAY_ELEMS
    core_cap: int = DEFAULT_MAX_ARRAY_ELEMS
    slurm_use_srun: bool = False
    slurm_command_proxy: bool = True
    slurm_command_proxy_dir: str | Path = (
        "~/.local/libexec/slurm-command-proxy"
    )
    slurm_bin_dir: str | Path = "/opt/gridview/slurm/bin"

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Mapping):
            raise TypeError("parameters must be a mapping.")
        self.parameters = dict(self.parameters)

        self.chunk_size = int(self.chunk_size)
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be > 0.")

        if self.max_chunk_size is not None:
            self.max_chunk_size = int(self.max_chunk_size)
            if self.max_chunk_size <= 0:
                raise ValueError("max_chunk_size must be > 0.")
            if self.max_chunk_size < self.chunk_size:
                raise ValueError(
                    "max_chunk_size must be >= chunk_size."
                )

        self.max_array_elems = int(self.max_array_elems)
        if self.max_array_elems <= 0:
            raise ValueError("max_array_elems must be > 0.")

        self.core_cap = int(self.core_cap)
        if self.core_cap <= 0:
            raise ValueError("core_cap must be > 0.")

        if self.array_parallelism is not None:
            self.array_parallelism = int(self.array_parallelism)
            if self.array_parallelism <= 0:
                raise ValueError("array_parallelism must be > 0.")

    def cores_per_element(self) -> int:
        parameters = self.parameters
        nodes = int(parameters.get("nodes", 1))
        cpus_per_task = int(parameters.get("cpus_per_task", 1))

        if "ntasks" in parameters:
            total_tasks = int(parameters["ntasks"])
        elif "slurm_ntasks" in parameters:
            total_tasks = int(parameters["slurm_ntasks"])
        elif "tasks_per_node" in parameters:
            total_tasks = int(parameters["tasks_per_node"]) * nodes
        elif "slurm_ntasks_per_node" in parameters:
            total_tasks = (
                int(parameters["slurm_ntasks_per_node"]) * nodes
            )
        else:
            total_tasks = 1

        return max(1, cpus_per_task * total_tasks)

    def parallelism_for_array(self, element_count: int) -> int:
        element_count = int(element_count)
        if element_count <= 0:
            return 1
        if self.array_parallelism is not None:
            return min(self.array_parallelism, element_count)

        automatic = max(1, self.core_cap // self.cores_per_element())
        return min(automatic, element_count)
