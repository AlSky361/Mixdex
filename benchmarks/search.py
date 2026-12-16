"""Compare exact kNN builds on reproducible mixed data. Run from the repository root."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

import numpy as np


def workload(mx, rows, queries, seed, clustered):
    rng = np.random.default_rng(seed)
    count = rows + queries
    groups = rng.integers(0, 8, size=count)
    values = rng.normal(size=(count, 4))
    if clustered:
        values += groups[:, None] * 4.0
    tags = [[], [0], [1], [0, 1], [1, 2], [0, 1, 2]]
    codes = np.column_stack((groups, rng.integers(len(tags), size=count))).astype(np.int32)
    data = mx.Dataset(
        values[:rows].ravel().tolist(),
        codes[:rows].ravel().tolist(),
        rows,
        4,
        2,
        [mx.FeatureType.Numeric] * 4 + [mx.FeatureType.Categorical] * 2,
        [mx.NumericType.Continuous] * 4,
        ["a", "b", "c", "d", "group", "tags"],
    )
    data.set_category_sets(1, tags)
    return data, values[rows:], codes[rows:]


def peak_memory():
    """Peak resident bytes of this worker, including Python, data and results."""
    if sys.platform not in ("darwin", "linux"):
        return None
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def measure(settings, method, clustered):
    build = Path(settings["build"]).resolve()
    sys.path.insert(0, str(build))
    import mixdex as mx

    if Path(mx.__file__).resolve().parent != build:
        raise RuntimeError(f"No Mixdex extension in {build}")
    data, num, cat = workload(
        mx, settings["rows"], settings["queries"], settings["seed"], clustered
    )
    implementation = getattr(mx.SearchMethod, method)
    build_times, query_times = [], []
    signature = None
    for attempt in range(settings["repeats"] + 1):
        start = perf_counter_ns()
        index = mx.Index(data, implementation, settings["leaf_size"])
        built = perf_counter_ns()
        result = mx.knn_query(index, num, cat, settings["k"])
        end = perf_counter_ns()
        if len(result) != settings["queries"] or any(len(row) != settings["k"] for row in result):
            raise RuntimeError("Unexpected kNN result shape")
        digest = hashlib.sha256(json.dumps(result, allow_nan=False).encode()).hexdigest()
        if signature is not None and digest != signature:
            raise RuntimeError("Neighbor results changed between repetitions")
        signature = digest
        if attempt:
            build_times.append((built - start) / 1e6)
            query_times.append((end - built) / 1e6)
        del result, index
    batch_ms = median(query_times)
    return dict(
        build_ms=median(build_times),
        batch_ms=batch_ms,
        batch_mad_ms=median(abs(t - batch_ms) for t in query_times),
        peak_rss_bytes=peak_memory(),
        result_sha256=signature,
    )


def run(settings):
    cases = {}
    for case in ("overlapping", "clustered"):
        results = {}
        for method in ("BallTree", "BruteForce"):
            request = json.dumps([settings, method, case == "clustered"])
            raw = subprocess.check_output(
                [sys.executable, "-B", __file__, "--worker", request],
                text=True,
            )
            results[method] = json.loads(raw)
        if results["BallTree"]["result_sha256"] != results["BruteForce"]["result_sha256"]:
            raise RuntimeError(f"Exact searches disagree on {case}")
        cases[case] = results
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, help="directory containing the extension")
    parser.add_argument("--baseline-build", help="optional previous build for comparison")
    parser.add_argument("--rows", type=int, default=10000)
    parser.add_argument("--queries", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--leaf-size", type=int, default=40)
    args = parser.parse_args()
    if args.rows < 64 or not 1 <= args.k <= args.rows or args.seed < 0:
        parser.error("require rows >= 64, 1 <= k <= rows and a nonnegative seed")
    if min(args.queries, args.repeats, args.leaf_size) < 1:
        parser.error("queries, repeats and leaf size must be positive")
    settings = vars(args).copy()
    baseline = settings.pop("baseline_build")
    current = run(settings)
    report = dict(
        settings=settings,
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        omp_threads=os.getenv("OMP_NUM_THREADS"),
        cases=current,
    )
    if baseline:
        reference = run({**settings, "build": baseline})
        for case, results in current.items():
            for method, result in results.items():
                previous = reference[case][method]
                if previous["result_sha256"] != result["result_sha256"]:
                    raise RuntimeError(f"Results changed from baseline for {case}/{method}")
                result["batch_ratio"] = result["batch_ms"] / previous["batch_ms"]
        report.update(baseline_build=baseline, baseline=reference)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print(json.dumps(measure(*json.loads(sys.argv[2]))))
    else:
        main()
