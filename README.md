# Paralance

Paralance is a Python and C++ library for cost-aware parallel work. The Python
package provides local and Submitit execution; Submitit is installed as a
default dependency. The C++20 part is header-only.

## Python

```bash
pip install .
```

The Python wheel also installs Paralance's C++ headers and CMake package
metadata. CMake consumers therefore use imported targets and do not need to
locate include directories manually.

For an editable development install:

```bash
conda activate lightning_env
python -m pip install -e .
```

Python source changes are visible immediately through the editable install.
Paralance's C++ API is header-only, but its installed headers and CMake package
are build artifacts. After changing them, refresh this editable installation
and then rebuild native consumers such as `nRMSD-short-align`.

```python
from paralance import OrderedProcessor

processor = OrderedProcessor(
    task_function=task_function,
    backend="local",
    parallelism=16,
)
results = processor.execute_tasks(task_items)
```

## C++

Paralance's C++ model has three independent dimensions:

- `task_set` decides how the next task is found;
- `backend` supplies workers;
- `run_policy` adds cancellation, observation, or reporting.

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
written into the project:

```bash
cmake --preset development
cmake --build --preset development
```

## Source layout

```text
src/paralance/                 Python package
include/paralance/task_set/    task-set models and schedulers
include/paralance/backend/     worker providers
include/paralance/run_policy/  optional run capabilities
include/paralance/utility/     independent utilities
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
