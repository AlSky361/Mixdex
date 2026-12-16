# Catalog snapshots

[Project overview](../README.md) · [API index](api.md)

<a id="catalog"></a>

`mixdex_catalog` wraps the native index with stable IDs, immutable geometry,
query filters, logical activity and JSON persistence. It retrieves candidates;
personalization, availability rules and scheduling belong to the application.

```python
from mixdex_catalog import CatalogSnapshot, SnapshotStore

snapshot = CatalogSnapshot.build(
    ids=[1001, 1002, 1003],
    numeric=[[2000, 90], [2010, 105], [2020, 120]],
    categorical=[["comedy", "US"], ["drama", "FR"], ["drama", "US"]],
    numeric_names=["year", "duration"],
    categorical_names=["genre", "country"],
    weights=[1, 1, 2, 1],
    version="catalog-1",
)
snapshot.save("catalog.json")
store = SnapshotStore(CatalogSnapshot.load("catalog.json"))
print(store.search_by_id(1001, k=2))
store.remove([1002])
store.restore([1002])
```

<a id="named-records"></a>

## Named records

`CatalogSnapshot.from_records` accepts records with named fields and an ordered
mapping from field names to `Numeric`, `Category`, `CategorySet`, `Cyclic`,
or `Ordinal` specs. `Numeric("Discrete")` selects discrete quantiles. The optional `weights`
mapping names original fields and defaults each omitted weight to one. Explicit
schema fields must be present in each record. Use `None` for missing values;
records with missing positive-weight values are excluded. Additional record
fields are ignored.

```python
from mixdex_catalog import CatalogSnapshot
from mixdex_schema import Category, Cyclic

catalog = CatalogSnapshot.from_records(
    [101, 102, 103],
    [{"hour": 8, "kind": "workday"},
     {"hour": 9, "kind": "holiday"},
     {"hour": 10, "kind": "workday"}],
    schema={"hour": Cyclic(period=24), "kind": Category()},
    weights={"hour": 2.0},
)
result = catalog.search_record({"hour": 23, "kind": "workday"}, k=2)
```

For an even period $P$, `Cyclic` accepts integers from zero through $P-1$
and produces $P/2$ binary categorical columns. Each column represents one
cut between antipodal edges of the cycle. A shortest arc crosses each cut
at most once, so the Hamming count is the shortest-arc length. The field's
weight is divided equally between the columns, which yields normalized
cyclic distance $2\min(|a-b|, P-|a-b|)/P$. A column that is constant in the
catalog may still distinguish an external query, so the entire positive-weight
cyclic block is retained. Encoding a value and comparing two such blocks
take $O(P)$ time. For the graph embedding, see
[Petr Gregor, Partial Cubes, observation 1](https://ktiml.mff.cuni.cz/~gregor/hypercube/hypercubes_lec5.pdf#page=1).

`Ordinal(levels, gaps=None)` accepts distinct string or integer labels in the
chosen order. By default adjacent steps have equal length. An explicit `gaps`
or tuple has one positive finite step per adjacent pair. The sum and its
reciprocal must be finite, and every normalized step must be positive.
For example, `Ordinal((1, 2, 3, 4))` treats
successive codes as equally spaced. A different scale can be expressed with
`Ordinal(("low", "medium", "high"), gaps=(1, 3))`.

For $m$ levels, one binary coordinate marks each of the $m-1$ thresholds.
A difference across consecutive thresholds of lengths $g_j$ contributes their
sum divided by $\sum_j g_j$. Each coordinate receives the same fraction
$g_j/\sum_i g_i$ of the original field weight. The whole block is retained
even when some levels are absent from fitted records. Encoding and comparing
ordinal blocks take $O(m)$ time. Unknown labels are rejected and `None`
denotes a missing value. See [cumulative indicator coding, §2.2.1](https://link.springer.com/article/10.1007/s11634-021-00463-6).

<a id="native-record-schema"></a>

## Named records in C++

`PreparedRecords::fit` accepts ordered `RecordField` specs and a nonempty
range of named rows. Fields can be numeric, scalar categories, finite sets
of labels, even integer cycles, or ordered integer/string labels. The fitted
object owns both the `Dataset` and the transforms used for external queries.

```cpp
#include <array>
#include "mixdex/index/ball_tree/ball_tree.hpp"
#include "mixdex/record_schema.hpp"

using namespace mixdex;

const std::array fields{
    RecordField{"hour", RecordCyclic{24}, 2.0},
    RecordField{"kind", RecordCategory{}},
};
const std::array rows{
    NamedRecord{{"hour", 8}, {"kind", "workday"}},
    NamedRecord{{"hour", 9}, {"kind", "holiday"}},
    NamedRecord{{"hour", 10}, {"kind", "workday"}},
};

const auto records = PreparedRecords::fit(fields, rows);
const BallTree tree(records.dataset(), 16);
const auto query = records.prepare_query({{"hour", 23}, {"kind", "workday"}});
const auto matches = tree.knn(query.view(), 2);
```

- Positive-weight training fields require valid values. A missing key or
  `std::monostate` is missing. Extra keys and zero-weight fields are ignored.
  Numeric values must be finite doubles or integers converted to double.
- Numeric and plain categorical constants are omitted after fitting. Binary
  coordinates of cycles and ordinal fields are preserved for external
  queries. Configured weights are normalized over retained coordinates.
- The C++ interface uses strict row validation. Equal prepared rows,
  including collisions after scaling, are rejected. Keep record identity,
  imputation, and duplicate grouping in the calling application as needed.
- External queries need every retained field. Unknown scalar labels differ
  from stored labels. Unknown sets use their member codes to preserve
  partial overlap. Unknown ordinal labels are rejected.
- Keep the fitted object at a stable address for the lifetime of a tree that
  borrows its dataset. Keep each prepared query alive while using its
  `RowView`. A prepared query can be reused with the same fitted dataset.

## Data contract

- External IDs are unique signed 64-bit Python integers. Internal row indices
  remain signed 32-bit values; this is a representation limit, not tested capacity.
- Numeric columns default to continuous; `numeric_types` accepts Continuous/Discrete
  enum values or names, one per original numeric column. Scalar categories are strings. Declare set-valued
  categorical column indices with `categorical_set_columns=[...]`; each value is
  a list, tuple, set or frozenset of strings. Values are canonicalized, with empty
  sets distinct from `None` (missing). Columns use independent dictionaries.
- Missing significant values exclude a record from the index, not from the source
  catalog. `report()` records source-to-row mappings, duplicate groups, exclusions,
  dropped columns and fitted transforms. Zero-weight columns are removed. A
  constant column is removed unless it belongs to a positive-weight cyclic or
  ordinal block. Weights must be finite and nonnegative, with a positive finite sum
  and finite reciprocal.
- Equal representations share a point while retaining separate record IDs. Signed
  zeros compare equal. Scaling can create additional exact duplicate points.
- With no informative features, usable records share distance zero. Check
  `stats()["informative_features"]` before interpreting results as meaningful.

## Queries

Opt-in `build(..., impute=True)` fits fills on the original catalog before cleanup:
type-specific numeric medians, scalar modes, and frequent-element sets with a
per-column discrete median size. Known empty sets count as size zero; missing
sets do not count. Fully missing positive-weight columns raise. Zero-weight
columns remain ignored. See [fitted imputation](preprocessing.md#imputation).
Missing query values use the same fitted fills, including `search_by_id`.
Fills appear in `report()['transform']['imputation']`; remove/restore never refits.

```python
sets = CatalogSnapshot.build(
    [1, 2, 3], categorical=[[['drama']], [['drama', 'thriller']], [[]]],
    categorical_names=['genres'], categorical_set_columns=[0],
)
print(sets.search(categorical=[{'thriller', 'mystery'}], k=3))
```

Queries compare actual sets even when the combination or individual labels were
not in the snapshot. No dictionary mutation or brute-force fallback is needed.
Sets match by their members, not by equality of their encoded combination.

`search(numeric=(), categorical=(), k=10, *, exclude_ids=(), allowed_ids=None)` uses
raw values in the original schema. Stored rows and queries use the same fitted
`Scaler`. A scaled query value outside the finite double range raises `ValueError`.
Unknown category strings differ from stored labels. Without imputation, missing
significant query values raise an exception. The service decides how to handle
an unusable query.

`search_by_id(id_, k=10, **filters)` uses a source record and excludes its own ID.
Other IDs with the same representation remain eligible. Source records excluded
from the index return an empty result with a reason.

Results contain `items` as `(record_id, distance)` pairs, `version`, `snapshot_id`,
`activity_id` and `incomplete`. Ordering is by distance, then external ID, including
boundary ties. Filters apply during candidate selection and to each grouped ID.
Fewer than k eligible records produces a shorter list with `incomplete=True`.

`allowed_ids=None` allows all active IDs; an empty collection allows none.
Unknown query-filter IDs are ignored. `remove/restore` validate all IDs before
mutation; unknown IDs reject the call. Repeating a valid operation is harmless.

## Reusable filters

```python
allowed = snapshot.prepare_filter([1001, 1003])
result = snapshot.search_by_id(1001, k=10, allowed_ids=allowed)
```

A prepared filter belongs to one exact snapshot instance. Its fixed ID collection
maps to internal rows and caches one activity mask. Preparation plus the first
mask costs O(V+A) time/memory for V points and A allowed IDs. Repeated queries reuse
the mask until activity changes. Exclusions inspect affected groups. A new snapshot
requires a new prepared filter; the application controls how many filters it retains.

## Updates and persistence

Coordinates remain unchanged until rebuilding. `remove/restore` publish a new
activity state, preserving deleted centers as geometric representatives. A query
holds one consistent activity state. Use mutations through `SnapshotStore` when
replacing snapshots: `replace` transfers current activity for shared IDs so a
background build cannot undo intervening removals or restorations.

An in-flight reader can finish against an old snapshot. If immediate restrictions
must apply at response time, the service checks availability again before display.
This API does not update an existing MST or HDBSCAN hierarchy after removal.

`rebuild(*, version=None, compact=False)` returns an independent snapshot of the
source data. Compaction permanently omits inactive IDs. Use `build` with a new
catalog to introduce new or changed records.

`save` writes a `mixdex.catalog.v1` envelope for legacy scalar-only schemas, or
`mixdex.catalog.v2` when only set columns are declared. Explicit numeric types
or imputation use `mixdex.catalog.v3`, including fitted preprocessing parameters.
Named-record snapshots use `mixdex.catalog.v4` with the original field schema
and the expanded source columns. All formats contain source data,
transforms, activity and a SHA-256 checksum. A same-directory temporary file is
flushed and replaced atomically. This is not an authentication mechanism or a
power-loss durability guarantee. No pickle or binary pointers are stored.

`load` checks format, schema and checksum, rebuilds the tree and verifies that the
reproduced transform matches the saved one. It does not restore native binary
state. Save/load require temporary space and memory for reconstruction; measure
peak usage with both snapshots alive. Checksums do not make untrusted files safe
against excessive resource consumption.

Category dictionaries are fitted by the native encoders exposed through
`mixdex_encoding`; [categorical encoding](preprocessing.md#categorical-encoding) describes their two-level set
representation and query-only unknown codes. Snapshot formats remain v1/v2/v3.
