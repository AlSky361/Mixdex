# Native search and algorithms

[Project overview](../README.md) · [API index](api.md)

<a id="native-data-and-algorithms"></a>

Install from the repository root with `python -m pip install .` using a C++20
compiler and Python 3.10 or newer. The public Python modules are listed below.

| Module | Use |
|---|---|
| `mixdex` | Native Dataset, distances, search, graphs and clustering |
| `mixdex_catalog` | Raw records, stable IDs, fitted preprocessing, filters and snapshots |
| `mixdex_preprocessing` | Standalone fitted imputation |
| `mixdex_schema` | Feature specs for named catalog records |
| `mixdex_encoding` | Native scalar/set encoders and category normalization |

For raw records and stable IDs, start with [catalog snapshots](catalog.md#catalog).
The catalog returns candidates; application ranking and business rules remain outside
this library. The examples below demonstrate the lower-level native API.

Native Mixdex checks append the source file name and line to the diagnostic,
for example `n must be positive [synthetic.cpp:32]`. Line numbers vary by build.
Catch exceptions by type instead of comparing the complete message.

For small test fixtures, `mixdex.synth(n=100, n_clusters=3, seed=7)` returns
a dataset and source labels. Each cluster gets at least one row. With
`cluster_density > 1`, the first cluster gets `floor(n / cluster_density)`
rows, limited to leave one row per remaining cluster. For categorical-only
samples, the number of possible rows must cover `n`. Strict dataset checks
can still reject sampled duplicates or constant features.

## Prepare mixed data

Numeric and categorical buffers are separate, both in row-major order. Category
codes compare by equality: their numeric difference has no meaning. Codes must be
nonnegative; numeric values must be finite. The native Python Dataset constructors
use the Strict policy and reject missing values, duplicate rows and constant
features. C++ also offers Clean. For cleanup or imputation of raw Python
records, use CatalogSnapshot.

```python
import numpy as np
import mixdex as mx

raw = mx.Dataset(
    [0., 0., .2, .1, .4, .3, 4., 4., 4.2, 4.1, 4.4, 4.3],
    [0, 0, 0, 1, 1, 1],
    6, 2, 1,
    [mx.FeatureType.Numeric, mx.FeatureType.Numeric, mx.FeatureType.Categorical],
    [mx.NumericType.Continuous, mx.NumericType.Continuous],
    ["x", "y", "kind"],
)
scaler = mx.Scaler.fit(raw)
data = scaler.transform(raw)
index = mx.Index(data)
neighbors = mx.knn(index, 0, k=2)
assert len(neighbors) == 2 and all(row != 0 for row, _ in neighbors)
```

`Dataset` does not fit numeric scales automatically. Fit once and reuse the same
Scaler for stored and external rows. Keep the Dataset alive and unchanged while
using its native index. `Index::search()` and `Index::shared()` compare the
Dataset revision in constant time and reject a stale index with `std::logic_error`.
Rebuild after changing weights or dictionaries, assigning to the Dataset, or
moving from it. Copying a Dataset preserves the source index. Setting identical
explicit weights or an equivalent set dictionary preserves the revision.

Previously acquired search handles and directly constructed search objects
require the same Dataset lifetime and unchanged storage throughout their use.
Synchronize access so that mutation never overlaps index construction, revision
checks, or queries. In C++, a moved-from Dataset remains valid with unspecified
contents.

In C++, pass a Dataset lvalue to `Index`, `BallTree`, `BruteForceSearch`, `LOF`,
`make_search` or `make_mreach_search`. Keep the Dataset alive for the lifetime
of the result. Python keeps the input Dataset alive for its `Index`, `BallTree`
or `LOF` object.

New C++ clients can include `mixdex/data/dataset.hpp` for storage,
`mixdex/data/feature.hpp` for column types, and `mixdex/data/row_view.hpp` for
borrowed queries. The compatibility header `mixdex/types.hpp` still includes
these declarations and the BallTree category summaries.

Models that cache results can capture a `DatasetRevision` from
`mixdex/data/dataset_revision.hpp`. Keep the Dataset alive at the same address.
Call `require_current(message)` before using cached results. This constant-time
check throws `std::logic_error` after a change. It provides no synchronization
with concurrent writes. Recompile C++ clients when updating the library.

Copying an `Index` handle, including from an rvalue, shares its search. Move
construction leaves a `BallTree` empty and preserves its borrowed Dataset.
Updating core distances on a `BallTree` requires exclusive access. An
unsupported C++ `SearchMethod` throws `std::invalid_argument`.

Set weights before fitting/indexing. Weights must be finite and nonnegative with
positive total weight; zero weights remove features and can merge duplicate rows.
See [distance-bounds.md](distance-bounds.md) for the distance and bound assumptions.

For standalone quantiles, `mx.quantiles` requires sorted, finite values;
`mx.quantiles_select` accepts an unsorted input and works on a copy.
Definitions, validation and complexity: [quantiles and scaling](preprocessing.md#quantiles-and-scaling).

Native results identify zero-based Dataset row positions, not external catalog IDs.
Neighbor results are `(row, distance)` pairs sorted by distance, then row index.
Indexed queries exclude their own row. External queries have no row to exclude;
an identical stored row can be returned at distance zero.

Categorical label encoders are available in both C++ and Python; see [categorical encoding](preprocessing.md#categorical-encoding).

Scalar summaries store distinct codes for each node. Set summaries store
size ranges and a 64-bit mask of possible members. A code outside 0–63 or
a saturated mask leaves the size bound active. See [set bounds](distance-bounds.md#possible-members).

For each split, the tree maximizes the weighted mean dissimilarity over
distinct pairs of rows. Numeric values use absolute differences. Scalar
categories and whole sets use unequal codes. Search uses Jaccard distance
for sets. Ties favor the first feature in numeric-then-categorical order.
The implementation compares pair sums with a shared denominator omitted.
It separates binary exponents from significands to compare large products
and rescales extreme numeric columns by powers of two during scoring.

Direct BallTree construction retains centers, radii and set-code lists for
inspection. Index, search factories and exact density hierarchies use
`SearchOnly` and skip these diagnostics. Both modes use the same bounds.
The heap for each query holds at most the number of indexed rows, even
when the requested neighbor count exceeds the dataset size.

## Query new rows

External batches are two-dimensional arrays: numeric `float64`, categorical `int32`.
Their columns must match the retained Dataset schema. A block with no features
may be `None` or a matrix with zero columns and the same row count as the other
block. At least one matrix is required to determine the batch size. These low-level
calls take complete, encoded and scaled values.

The C++ batch methods take flat row-major spans and an explicit row count.
An unrepresentable block size throws `std::length_error` before any row is read.
A representable size that differs from the supplied span throws `std::invalid_argument`.

```python
query_num = scaler.transform_rows(np.array([[.1, .05]], dtype=np.float64))
query_cat = np.array([[0]], dtype=np.int32)
batches = mx.knn_query(index, query_num, query_cat, k=2)
assert len(batches) == 1 and len(batches[0]) == 2
```

## Clustering and outliers

`min_pts`/`m_pts` count the query point itself. The `k` in indexed kNN and LOF
counts other rows. Noise is labeled `-1`; other cluster labels are nonnegative.
An epsilon threshold uses the final scaled, weighted distance.

```python
labels = mx.dbscan(index, eps=.1, min_pts=2)
lof = mx.LOF(index, k=2)
result = mx.hdbscan(
    data, m_pts=2, min_cluster_size=2,
    mode=mx.HDBSCANMode.Exact, method=mx.SearchMethod.BallTree,
)
assert len(labels) == len(lof.scores) == len(result.labels) == 6
assert len(result.outlier_scores) == 6
assert len(result.cluster_stabilities) == len(set(result.labels) - {-1})
```

Exact HDBSCAN uses dual-tree Borůvka with BallTree. Approximate HDBSCAN
builds an undirected graph from mutual-reachability neighbors. An edge is
present if either endpoint selects the other. The automatic selector finds
the smallest connected prefix `k_star` from `m_pts` through `floor(sqrt(n))`.
It then uses `min(2 * k_star, floor(sqrt(n)))` neighbors. The factor of two
is a heuristic. A connected graph can still omit an edge of the exact MST.
Automatic selection raises an error when the interval is empty or no
prefix in it connects the graph.

The standalone `find_k_connected` uses the active search distance, returns
the minimum connected prefix directly and returns -1 on failure. For a
regular Index it uses the composite distance.
`labels`, `outlier_scores` and `cluster_stabilities` are result attributes.

Condensation accepts a minimum spanning forest. Separate components join
at inverse distance zero, so points in different components stay separate
at every positive density level. If removing an edge leaves its component
connected, condensation uses the general connectivity pass.

With `min_cluster_size=1`, a singleton remains active while its self-edge
is present. Self-edges tied with a connecting edge are removed in the
same cut. A zero-weight self-edge leaves at infinite inverse distance,
where the GLOSH score of that point is zero.

For low-level HDBSCAN, pass `rows`, `lambda_birth`, `next_cl` and
`final_cluster` from the same `build_condensed_tree` result to
`extract_clusters`. Points are numbered from zero through `n - 1`.
Cluster IDs start at `n` and increase from parent to child. Each non-root cluster
has one birth row. Unassigned points use `-1`. The output contains one
stability per emitted label.
`compute_glosh` takes one parent offset per cluster, with `-1` for
a cluster without a parent. Dimensions and IDs are checked before indexing.

`LOF.score()` checks the revision of its training Dataset in constant time
before scoring new rows. Refit after changing the Dataset. `scores`,
`k_distance` and `lrd` retain the values computed for the original training rows.
In C++, keep the Dataset alive for the model's lifetime. The constructor that
accepts an existing search requires that search to be current.
Moving a LOF model leaves the source unfitted with its borrowed Dataset.
Scoring an unfitted source throws `std::logic_error`. Custom searches must
return exactly `k` neighbors with valid row indices for each fit or score query.

For classification, provide one label per training row and at least one
nonnegative label. Rows marked `-1` do not vote. The classifier uses up to
`k` labeled neighbors and breaks vote ties by the smallest label.
See the [C++ contracts](cpp-contracts.md#numeric-types-and-errors) for custom searches.

## Other entry points

| Operation | Python call / result |
|---|---|
| Pairwise distance | `mx.distance(data, i, j)` |
| Radius search | `mx.radius_query_points(index, query_num, query_cat, r)` |
| Core distances | `mx.core_distances(index, m_pts)` |
| Mutual-reachability MST | `mx.dt_boruvka(data, core)` → edges with `u`, `v`, `w` |
| MST edge recall | `mx.mst_edge_recall(candidate, reference)` → fraction of distinct reference edges found |
| kNN classification | `mx.knn_classify(index, labels, k)`; predicts only `-1` rows using the original labeled rows |
| Prediction for new rows | `mx.knn_predict(index, labels, query_num, query_cat, k)` |
| kNN outlier score | `mx.knn_outlier_scores(index, k)` |
| New-row LOF scores | `lof.score(query_num, query_cat)` |

Most search-based functions accept either Index or Dataset. Dataset overloads build
an index for that call; reuse Index for repeated calls. HDBSCAN accepts Dataset.
Detailed overload signatures and defaults are available in Python:

```python
help(mx.Dataset)
help(mx.knn)
help(mx.hdbscan)
```

Invalid native arguments generally raise `mx.InvalidArgument`, a ValueError
subclass. Catalog validation raises ValueError. Range and allocation failures can
raise other exceptions; successful small examples do not establish memory capacity.
For set-valued records, use CatalogSnapshot or attach canonical set dictionaries
before indexing as shown below.

## Native set dictionaries

For set features, encode each distinct set as a categorical code and attach its
dictionary before building the index:

```python
import mixdex

d = mixdex.Dataset([], [0, 1, 2], 3, 0, 1,
                   [mixdex.FeatureType.Categorical], [], ["genres"])
d.set_category_sets(0, [[], [10], [10, 20]])
print(mixdex.distance(d, 1, 2))  # 0.5
index = mixdex.Index(d)
print(mixdex.knn(index, 1, 2))
```

Dictionary sets are canonicalized and must be distinct; members are nonnegative
integer labels. Rebuild indices after changing dictionaries. Unregistered query
codes represent isolated unknown values, not arbitrary new sets. For the catalog facade declare `categorical_set_columns=[0]` and pass collections
of string labels in that column; see [catalog snapshots](catalog.md#catalog). External set queries may contain
new combinations and members. Unknown data and known empty sets are different.
