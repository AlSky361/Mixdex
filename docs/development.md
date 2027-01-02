# Build and test

[Project overview](../README.md) · [API index](api.md)

<a id="build"></a>

## Python bindings and tests

Install a C++20 compiler, CMake >= 3.20, Python development files and dependencies:

```sh
python -m pip install -r requirements-test.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMIXDEX_BUILD_TESTS=ON -DUSE_OPENMP=OFF -DUSE_NATIVE=OFF -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

PowerShell configuration (Visual Studio C++ workload required):

```powershell
$pybind = python -m pybind11 --cmakedir
cmake -S . -B build -DMIXDEX_BUILD_TESTS=ON -DUSE_OPENMP=OFF -DUSE_NATIVE=OFF "-Dpybind11_DIR=$pybind"
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
$env:MIXDEX_BUILD_DIR = "$PWD/build"
python -m pytest -q
```

On macOS/Linux set `MIXDEX_BUILD_DIR=$PWD/build` before pytest. Add the build
directory to PYTHONPATH to import both mixdex and mixdex_catalog in applications.
`./build.sh` and `./build.ps1` are convenience wrappers; builds do not format
sources or delete another configuration. C++-only builds use
`-DMIXDEX_BUILD_PYTHON=OFF` and do not require Python or pybind11.

On macOS, `build.sh` explicitly selects the SDK from the active Xcode or Command
Line Tools directory. It respects `DEVELOPER_DIR` and an explicit SDK path in
`SDKROOT`, and prints the SDK used. This avoids mixing a newer standalone SDK
with an older linker. The system-wide developer selection is not changed.
To choose an SDK manually, run `SDKROOT=/path/to/MacOSX.sdk ./build.sh`.
Direct CMake builds can use `-DCMAKE_OSX_SYSROOT=/path/to/MacOSX.sdk`.

OpenMP is optional. For macOS install libomp and enable `USE_OPENMP`; for Linux
use a compiler with the matching OpenMP runtime. MSVC task-based builds require
an OpenMP implementation supporting tasks; start with the sequential build.
For heavily oversubscribed OpenMP tests, use OMP_WAIT_POLICY=PASSIVE and
KMP_BLOCKTIME=0 to avoid expensive spinning. Native CPU flags are off by default. Python packaging uses scikit-build-core; wheels are specific to the Python ABI,
OS and architecture used to build them.

## Pull request checks

Open pull requests against `dev` and require the `CI required` status.
A pull request skips builds and tests only when every changed path matches
[.ciignore](../.ciignore) from the base commit. Use repository-relative
gitignore patterns, one per line. A leading `/` anchors a rule at the root,
`**` spans directories and `!` restores checks for an exception.
Both paths of a rename must match. Changes to `.ciignore`, `.github/scripts/`
or `.github/workflows/` always require full CI. Missing rules, failed matching
or a comparison with zero or at least 300 files also trigger full CI.
No labels or commit directives are required.

Full CI runs one build job per operating system with OpenMP enabled.
Linux uses GCC, macOS uses Apple Clang and Windows uses MSVC. Each job
also builds a serial wheel from the source archive, runs the installed
wheel smoke test and pytest, and records serial results. The final job
compares 18 snapshots across the three systems (serial and 1, 2, 4, 8
and 16 OpenMP threads on each).

Linux also checks formatting and naming, runs serial CTest under ASan
and UBSan, and runs OpenMP CTest under ThreadSanitizer with Archer.
The line coverage summary measures the serial C++ tests for `src/` and
`include/`. It excludes the Python tests and sets no minimum percentage.

CI uses Ninja with ccache on Linux and macOS and sccache with the GitHub
Actions backend on Windows. The job summary separates native and wheel
statistics. An exact archive key match does not guarantee compiler hits.
Each platform reports its five slowest native C++ tests from CTest's JUnit
output. These times help diagnose slow CI runs. They have no performance
threshold. Run the [search benchmarks](#search-benchmarks) locally to compare
implementations or builds.

The wheel step extracts a fresh source archive under `build/wheel-source`
so source paths stay stable between runs. It uses the job's build dependencies
with `--no-isolation` and keeps dependency checks enabled. Use `python -m build`
for a fully isolated release build.

To seed shared compiler caches, manually run `ci` on `dev` with
`warm_cache` enabled. This builds native targets and serial wheels without
tests on all three platforms. Linux and macOS skip compilation on exact
archive hits. Windows checks cached objects individually. The warm run
reports `Cache ready`. Pull requests require `CI required`.

After installing the dependencies above, run a configuration from the repository root:

```sh
python3 tests/ci.py --help
python3 tests/ci.py macos-apple-clang-omp
```

With no arguments, the script runs every configuration for the current OS.
On macOS this requires Apple Clang and Homebrew packages `gcc` and `libomp`.
On Windows, set `MIXDEX_OMP_DLL` to the full path of the x64 MSVC OpenMP
runtime DLL and add its directory to `PATH` for the parallel build.

To run the Linux checks in Docker, rebuild the image after source changes:

```sh
docker build -f tests/linux.Dockerfile -t mixdex-check:local .
docker run --rm mixdex-check:local linux-gcc-omp
```

Omit `linux-gcc-omp` to run GCC and Clang with and without OpenMP. Docker
uses the host architecture by default. Each configuration builds Release
under `build/ci`, runs CTest and pytest, records deterministic results and
tests an installed C++ consumer. The local comparison covers the selected
configurations only. Extra compiler combinations remain available locally.

## Test layout

Register each C++ suite as `mixdex_add_test(name)` in `CMakeLists.txt`. Its source
is `tests/cpp/test_<name>.cpp`. Keep setup, loops and assertions in named
`check_*` functions inside an anonymous namespace. The `main` function calls
the scenarios and returns zero. CTest reports success. The snapshot suite
also accepts `--dump` to emit the reference data.

Use `test_check.hpp` for conditions and exceptions, `test_threads.hpp` to request
an OpenMP thread count, and `allocation_failure.hpp` for allocation failures.
Disable only the injection scenarios under ThreadSanitizer. The installation
consumer and sanitizer probe have separate entry points and exit codes.

Python tests run under pytest. Put shared data builders and reference calculations
in `tests/helpers.py` and keep scenario-specific fixtures in their modules.

The [shared distance fixture](../tests/fixtures/record_distances.tsv) checks both
record preparation APIs. Its columns d0, d1 and d2 are distances to the three
reference rows in input order. The numeric scale is 50/3 (type 8 quartiles
4/3 and 18). The hour has period 8, the ordinal gaps are 1 and 3, and the
query uses genre a and tags {new, x, x}. The five field weights sum to 9.

## Search benchmarks

Run [benchmarks/search.py](../benchmarks/search.py) with a Release build.
Omit `--baseline-build` for a single build. Use matching compilers, flags,
Python versions and thread settings for comparisons.

```sh
python benchmarks/search.py --build build --rows 10000 --queries 128 --repeats 7
python benchmarks/search.py --build build --baseline-build build-previous
```

Each method runs in its own process on the same seeded external queries.
Both workloads use four numbers, one category and one set. The clustered case
shifts the numbers by group. The script checks the size and exact contents of
the ordered neighbor lists across repetitions, methods and builds.

After one warm-up, JSON reports median construction and batch times in
milliseconds, including Python conversion of the results. `batch_mad_ms` is
the median absolute deviation of batch times. `batch_ratio` divides the current
median by the baseline median. Repeat comparisons under low load before
interpreting small changes. `peak_rss_bytes` covers the whole worker, including
imports, data, results and checks, on Linux and macOS. Other platforms report
`null`. Construction excludes data generation and feature preparation.

## C++ naming report

After configuring a Ninja or Makefiles build with exported compile commands,
run from the repository root:

```sh
run-clang-tidy -p build -j 4 -quiet '/(src|python/bindings|tests)/.*[.]cpp$'
```

Use LLVM 19 or newer, and replace `build` with your configured build directory.
On Ubuntu with versioned LLVM tools, use `run-clang-tidy-19` and pass
`-clang-tidy-binary clang-tidy-19`. CI reports naming warnings for the
library, bindings and tests in its compilation database. Review suggested
names before changing public APIs or standard-library customization points.

## C++ installation

```sh
cmake --install build --config Release --prefix /your/prefix --component CppDevelopment
```

Consumers use `find_package(mixdex CONFIG REQUIRED)` and link `mixdex::mixdex`.
The exported target carries C++20 and thread/OpenMP dependencies. A relocatable
install is tested with the separate project under `tests/install`.
