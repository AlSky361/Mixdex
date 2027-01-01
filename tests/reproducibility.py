"""Write exact Mixdex results or compare the CI matrix without importing Mixdex."""

import argparse
from itertools import zip_longest
import json
from pathlib import Path
import os
import subprocess
import sys


TOOLCHAINS = (
    ('linux-gcc', 'ubuntu-24.04', 'gcc', 'g++'),
    ('linux-clang', 'ubuntu-latest', '/usr/bin/clang', '/usr/bin/clang++'),
    ('macos-apple-clang', 'macos-latest', 'clang', 'clang++'),
    ('macos-gcc', 'macos-latest', '', ''),
    ('windows-msvc', 'windows-latest', '', ''),
)
THREADS = (1, 2, 4, 8, 16)


def configurations():
    for tool, runner, cc, cxx in TOOLCHAINS:
        for enabled in (False, True):
            yield dict(name=tool + ('-omp' if enabled else '-serial'), tool=tool,
                       os=runner, cc=cc, cxx=cxx, openmp=enabled)


def ci_configurations():
    """One native OpenMP build per OS. The wheel supplies the serial build."""
    tools = {'linux-gcc', 'macos-apple-clang', 'windows-msvc'}
    return [config for config in configurations() if config['tool'] in tools and config['openmp']]


def thread_counts(config):
    return THREADS if config['openmp'] else (1,)


def record(name, build):
    config = next(item for item in configurations() if item['name'] == name)
    directory = build / 'snapshots'
    directory.mkdir(exist_ok=True)
    for count in thread_counts(config):
        # Start a fresh runtime so it reads the requested team size at startup.
        env = dict(os.environ, OMP_NUM_THREADS=str(count), OMP_DYNAMIC='FALSE')
        output = directory / f'{name}-{count}.jsonl'
        subprocess.run([sys.executable, __file__, '--build', build, '--write', output],
                       env=env, check=True)


def exact(value):
    """Preserve signed zeros and every finite binary64 bit in portable text."""
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, (tuple, list)):
        return [exact(item) for item in value]
    return value


def results(mx, data):
    yield 'numeric', data.num_data()
    yield 'categories', data.cat_data()
    yield 'scaled', mx.scale(data).num_data()
    tree = mx.BallTree(data, 12)
    yield 'indices', tree.indices
    for i, node in enumerate(tree.nodes):
        yield f'node[{i}]', (node.low, node.high, node.left, node.right,
                              node.center_idx, node.radius_num)
    for i, neighbors in enumerate(mx.knn_all(data, 7, leaf_size=12)):
        yield f'knn[{i}]', neighbors
    yield 'radius', tree.radius_query(0, 0.5)
    core = mx.core_distances(data, 5)
    yield 'core', core
    yield 'mst', [(e.u, e.v, e.w) for e in mx.dt_boruvka(data, core, 12)]
    yield 'dbscan', mx.dbscan(data, 0.2, 5)
    labels = [i % 3 if i % 4 == 0 else mx.UNLABELED for i in range(len(tree.indices))]
    yield 'classification', mx.knn_classify(data, labels, 7, True)
    yield 'lof', mx.LOF(data, 7).scores
    for mode in (mx.Exact, mx.Approximate):
        result = mx.hdbscan(data, 5, 10, mode, mx.SearchMethod.BallTree, 12)
        yield f'{mode.name}.labels', result.labels
        yield f'{mode.name}.stabilities', result.cluster_stabilities
        yield f'{mode.name}.glosh', result.outlier_scores


def write_snapshot(build, output):
    sys.path.insert(0, str(build.resolve()))
    import mixdex as mx

    if Path(mx.__file__).resolve().parent != build.resolve():
        raise RuntimeError('Expected the extension from the current build')
    mixed = mx.synth(n=384, d_num=3, p_cat=0.5, seed=17).dataset
    mixed.set_category_sets(0, [[], [0], [1], [0, 1]])
    codes = [i // 4**j % 4 for i in range(256) for j in range(4)]
    tied = mx.Dataset([], codes, 256, 0, 4, [mx.Categorical] * 4, [], list('abcd'))
    with output.open('w', encoding='ascii', newline='\n') as stream:
        for name, data in [('mixed', mixed), ('ties', tied)]:
            for key, value in results(mx, data):
                print(json.dumps([name, key, exact(value)], allow_nan=False), file=stream)


def compare(directory):
    reference = directory / 'linux-gcc-omp-1.jsonl'
    names = [f"{config['name']}-{count}" for config in ci_configurations() for count in THREADS]
    names.extend(f"{config['tool']}-serial-1" for config in ci_configurations())
    compare_files(reference, [directory / f'{name}.jsonl' for name in names])


def compare_files(reference, paths):
    expected = reference.read_bytes().splitlines()
    if not expected:
        raise ValueError('Empty reference snapshot')
    for path in paths:
        name = path.stem
        actual = path.read_bytes().splitlines()
        for line, (a, b) in enumerate(zip_longest(expected, actual), 1):
            if a != b:
                key = json.loads(a or b)[:2]
                offset = next(i for i, pair in enumerate(zip_longest(a or b'', b or b''))
                              if pair[0] != pair[1])
                region = slice(max(0, offset - 30), offset + 50)
                raise ValueError(f'{name} differs from {reference.stem} at {key}, line {line}: '
                                 f'{(a or b"")[region]!r} != {(b or b"")[region]!r}')
        print(f'{name}: {len(actual)} records match {reference.stem}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--matrix', action='store_true')
    mode.add_argument('--record')
    mode.add_argument('--compare', type=Path)
    mode.add_argument('--write', type=Path)
    parser.add_argument('--build', type=Path, default=Path('build'))
    args = parser.parse_args()
    if args.matrix:
        print(json.dumps({'include': ci_configurations()}))
    elif args.record:
        record(args.record, args.build)
    elif args.compare:
        compare(args.compare)
    else:
        write_snapshot(args.build, args.write)
