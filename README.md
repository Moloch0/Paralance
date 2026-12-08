# Paralance

Paralance is a Python and C++ library for cost-aware parallel work. The Python
package provides local and Submitit execution; Submitit is installed as a
default dependency. The C++20 part is header-only.

## Python

The PEP 517 build contract is owned by `scikit-build-core`; CMake owns the C++
headers and installed CMake package metadata. Ninja is the preferred local
executor, but it is not part of Paralance's public package contract.

```bash
pip install .
```

The Python wheel also installs Paralance's C++ headers and CMake package
metadata. CMake consumers therefore use imported targets and do not need to
locate include directories manually.

For an editable development install:

```bash
conda activate lightning_env
pip install "scikit-build-core>=1.0" "setuptools-scm>=9.2" "cmake>=3.26" "ninja>=1.11" build
unset CMAKE_ARGS
pip install --no-build-isolation -e .
```

Python source changes are visible immediately through the editable install.
Paralance's C++ API is header-only, but its installed headers and CMake package
metadata are build artifacts. After changing headers, CMake install rules,
`pyproject.toml`, or package mappings, rerun the editable-install command and
then rebuild native consumers such as `nRMSD-short-align`. A direct CMake build
does not refresh the artifacts used by the editable Python installation.

The canonical release frontend is `python -m build`. It verifies the
source-to-sdist-to-wheel path rather than building a wheel directly from the
working tree:

```bash
unset CMAKE_ARGS
python -m build -Ccmake.build-type=Release
```

Inspect and install the resulting artifacts in a clean environment before a
release. In particular, verify the Python package, `py.typed`, C++ headers, and
the `Paralance`, `ParalanceOpenMP`, and `ParalanceProgress` CMake packages.

Release versions use `setuptools-scm` with the `calver-by-date` scheme. An exact
tag such as `v2026.12.8` produces version `2026.12.8`; the publish workflow
rejects tags that do not match the resolved version. The tag is therefore the
release version authority, while installed Python code reads the resulting
distribution metadata. Direct CMake consumers normally receive the resolved
version from scikit-build-core; standalone source-tree configuration may pass
`-DPARALANCE_VERSION=<version>` explicitly.

```python
from paralance import OrderedProcessor

processor = OrderedProcessor.local(
    task_function=task_function,
    parallelism=16,
)
results = processor.execute_tasks(task_items)
```

Submitit uses the same processor API with backend-specific construction:

```python
processor = OrderedProcessor.submitit(
    task_function=task_function,
    folder="submitit_jobs",
    parameters={
        "slurm_partition": "normal",
        "timeout_min": 120,
        "cpus_per_task": 4,
        "mem_gb": 16,
    },
    array_parallelism=100,
)
```

## C++

Paralance's C++ model has two execution operands and optional run modifiers:

- `task_set` defines the work shape, claim rule, and any reusable scheduling
  state;
- `backend` supplies workers and backend-native execution;
- optional run policies add cancellation, observation, or reporting to one
  run.

There is no separate generic state-storage layer. Stateful task sets own the
plans and storage they reuse across runs.

```cmake
find_package(Paralance CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE Paralance::paralance)
```

```cpp
#include <paralance/paralance.hpp>

paralance::backend::Native workers(16);

paralance::run(
    workers,
    paralance::task_set::fixed::AtomicChunks{
        .count = item_count,
        .grain = 64,
    },
    [&](std::size_t item, paralance::backend::Worker worker) {
        process(item, worker.slot);
    });
```

Reporting is an optional policy, not another executor:

```cpp
paralance::run_policy::RunReport report;

paralance::run(
    workers,
    paralance::task_set::fixed::StaticPartition{item_count},
    [&](paralance::task_set::fixed::Range range) {
        process_range(range.begin, range.end);
    },
    paralance::run_policy::Reporting{report});
```

OpenMP is an alternative worker backend:

```cmake
find_package(ParalanceOpenMP CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE Paralance::openmp)
```

The progress observer is intentionally optional:

```cmake
find_package(ParalanceProgress CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE Paralance::progress)
```

If Indicators is installed in a non-standard prefix, pass that prefix through
the standard CMake option `-DIndicators_ROOT=/path/to/prefix`.

See [docs/cpp/api.md](docs/cpp/api.md) and
[docs/cpp/implementation.md](docs/cpp/implementation.md).

For a direct CMake build, use a preset. CMake and Ninja paths do not need to be
written into the project. This lower-level path validates CMake targets and
install rules; it does not replace the PEP 517 distribution build:

```bash
cmake --preset development
cmake --build --preset development
```

## Source layout

```text
src/paralance/processor.py     Unified public Python processor API
src/paralance/failure.py       Public task-failure value
src/paralance/iterator.py      Closable public task iterator
src/paralance/_core/           Shared input, batching, result, and recording logic
src/paralance/_backends/local/ Local planning, execution, worker, and processor
src/paralance/_backends/submitit/ Submitit planning, execution, and transport
include/paralance/task_set/    work models and task-set algorithms
include/paralance/backend/     worker providers
include/paralance/run_policy/  optional run capabilities
include/paralance/utility/     independent utilities
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
