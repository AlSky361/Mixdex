"""Write exact Mixdex results or compare the CI matrix without importing Mixdex."""

import argparse
from itertools import zip_longest
import json
from pathlib import Path
import sys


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
    reference = directory / 'linux-no-openmp-1.jsonl'
    expected = reference.read_bytes().splitlines()
    if not expected:
        raise ValueError('Empty reference snapshot')
    for name in ('linux-no-openmp-1', 'linux-clang-1', 'windows-msvc-1',
                 'linux-gcc-1', 'linux-gcc-4', 'macos-apple-clang-1', 'macos-apple-clang-4'):
        actual = (directory / f'{name}.jsonl').read_bytes().splitlines()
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
    mode.add_argument('--compare', type=Path)
    mode.add_argument('--write', type=Path)
    parser.add_argument('--build', type=Path, default=Path('build'))
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
    else:
        write_snapshot(args.build, args.write)
