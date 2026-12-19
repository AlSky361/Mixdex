# Preprocessing

[Project overview](../README.md) · [API index](api.md)

<a id="categorical-encoding"></a>

## Categorical encoding

`mixdex/encoding.hpp` provides standalone C++ `LabelEncoder` and `SetEncoder`.
Python exposes the same native objects through `mixdex` and `mixdex_encoding`.
No Python runtime is required by the C++ implementation.

Each encoder fits one categorical column. It owns a deterministic sorted
vocabulary and assigns dense nonnegative `Code` values starting at zero.
Numeric differences between codes have no meaning. Fitting returns a new object;
encoding and query preparation do not add labels or change existing codes.

### Scalar labels

```python
from mixdex_encoding import LabelEncoder

encoder = LabelEncoder.fit(['series', 'film', 'film'])
assert encoder.classes == ['film', 'series']
assert encoder.transform(['series', 'film']) == [1, 0]
assert encoder.decode(1) == 'series'
```

`encode` and `transform` require known labels and reject unknown values.
`encode_query` returns a known code or the sentinel `len(classes)` for an unseen
label. This sentinel is only for comparison with the fitted stored vocabulary.
Different unknown labels share it: it must not be used to compare two unknown
raw labels or to build a new stored dataset. Use `encode` for stored values.

Python labels must be strings; bytes, numbers, booleans and None are rejected.
An empty string is a valid label. C++ uses `std::string` label identity; Python
Unicode labels are represented as UTF-8. Lexicographic ordering of valid UTF-8
labels preserves the previous catalog's Unicode ordering. Ordering is deterministic,
not locale-sensitive or semantic. Encoders are independent for different columns.

### Set-valued labels

`SetEncoder` maintains two levels:

- `classes`: distinct canonical whole sets, addressed by stored column codes;
- `member_classes`: distinct member labels, addressed inside each set.

`dictionary` is the list of sorted unique member-code vectors in whole-set-code
order. Pass it directly to `Dataset::set_category_sets`.

```python
from mixdex_encoding import SetEncoder

encoder = SetEncoder.fit([[], ['a'], ['b', 'a', 'a']])
assert encoder.classes == [[], ['a'], ['a', 'b']]
assert encoder.member_classes == ['a', 'b']
assert encoder.dictionary == [[], [0], [0, 1]]
assert encoder.encode(['b', 'a']) == 2
query = encoder.encode_query(['a', 'new'])
assert query.code == 3
assert query.members == [0, 2]
```

Stored sets are sorted and deduplicated. A known empty set differs from a missing
value. A novel query set carries both a whole-set code and its actual members:
known labels keep their codes; distinct unseen labels receive distinct codes
outside the member vocabulary. These unknown member codes are local to one query,
so they cannot be compared across independently encoded external queries.

This preserves partial overlap: `{a,new}` remains at Jaccard distance 1/2 from
`{a}`. The whole-set sentinel alone cannot represent that overlap. Query member
vectors are sorted, unique and nonnegative, as required by native search.

### Native use

```cpp
#include <mixdex/encoding.hpp>
#include <mixdex/types.hpp>

auto encoder = mixdex::SetEncoder::fit({{}, {"a"}, {"a", "b"}});
mixdex::Dataset data({}, {0, 1, 2}, 3, 0, 1,
                     {mixdex::FeatureType::Categorical}, {}, {"tags"});
data.set_category_sets(0, encoder.dictionary());
auto query = encoder.encode_query({"a", "new"});
// query.members is the actual set for RowView::cat_sets.
```

Unknown stored labels throw `std::invalid_argument`. Invalid decode codes throw
`std::out_of_range`. Class counts and query-only codes are checked against the
signed 32-bit index range. Empty fitted vocabularies are permitted, but have no
known values; decoding or stored encoding consequently rejects every code/label.
Python properties return detached lists. C++ accessors borrow encoder-owned data.
Read-only calls can share an encoder; assignment/destruction must not race readers.
The native Python wrapper converts inputs while holding the GIL and releases it
for fitting, batches and set queries; those regions access no Python objects.

### Integration and cost

`mixdex_encoding.category_value` validates raw Python categories and delegates
set canonicalization to C++. `mixdex_preprocessing` keeps an import alias for
compatibility, but owns only numeric preparation and imputation. CatalogSnapshot
selects active/nonconstant columns, fits encoders, groups representations, scales
numbers and constructs the index. Recommendation ranking remains outside Mixdex.

Scalar fitting deduplicates before sorting: expected O(n + u log u) dictionary
work for n labels and u distinct classes, assuming bounded label cost. Lookup
uses unordered maps with expected constant bucket work; hashing/comparing strings
also depends on their lengths. Worst-case hash behavior is not guaranteed constant.
Persistent dictionary storage follows unique classes, not repeated fitting rows.
Set work also depends on member counts and byte lengths; sorted unique inputs
have a linear canonicalization path. Set-map keys use byte-length prefixes to
avoid ambiguities from concatenation, empty labels or embedded zero bytes.
No universal latency improvement is asserted for the Python/native boundary.

Catalog snapshot formats v1/v2/v3 retain their existing category arrays, member
ordering and source/transform layout. Loading still rebuilds and checks the
transform. Standalone applications can serialize `classes` and reconstruct with
`fit`; they must preserve which column and vocabulary an encoded value belongs to.

The dense per-column integer convention is also described by
[scikit-learn OrdinalEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OrdinalEncoder.html).
Mixdex implements its own encoders; set dictionaries and query-local unknown
members follow the contracts above. GIL handling follows the
[pybind11 guidance](https://pybind11.readthedocs.io/en/stable/advanced/misc.html#global-interpreter-lock-gil).

<a id="imputation"></a>

## Fitted imputation

Imputation is a separate Python preprocessing step. The reusable
`mixdex_preprocessing.Imputer`
accepts raw row matrices; `CatalogSnapshot.build(..., impute=True)` fits and
applies it before encoding, row merging, feature removal and scaling.
The default `impute=False` preserves existing exclusion behavior.

### Fitting rules

Each source object contributes once to each observed column, including objects
missing a different column. Fit before deduplication: repeated representations
still describe separate source objects. Feature weights control relevance, not
observation multiplicity. Zero-weight columns are ignored and later removed.

- Numeric: the 0.5 quantile of observed values. Continuous uses MedianUnbiased
  (Hyndman–Fan type 8); Discrete uses InvertedCDF (type 1). These are the same
  methods used by native scaling. Discrete fills are observed values; this type
  does not require integer-valued data.
- Scalar categorical: the most frequent observed string. Ties choose the
  lexicographically smallest label, independently of input order.
- Set categorical: let k be the InvertedCDF 0.5 quantile of known set sizes.
  Count how many objects contain each element; repeats within one object count
  once. Select k elements by descending frequency, then ascending label. Store
  the resulting set in canonical label order. Each set column fits its own k.

Missing sets do not affect sizes or counts. Known empty sets do: their size is
zero, and they remain empty during transform. With known sizes 0 and 2, k=0
(the lower median); a missing set is consequently filled with the empty set.
This is a selected heuristic, not a proven Jaccard-optimal representative or a
claim of improved recommendation quality.

None denotes missing. For consistency with the existing catalog contract,
numeric NaN and infinity are also normalized to missing. Fully missing active
columns raise: there is no observed median, mode or size distribution. An empty
catalog therefore cannot fit an imputer. No synthetic fallback is inserted.

### Reuse and persistence

`Imputer.fit` creates a fitted object. `transform` returns detached numeric and
categorical row matrices; it does not encode labels, remove columns or refit.
`transform_row` uses the same fills for one external query. `parameters()` returns
detached JSON-compatible fill values and observation counts.

```python
from mixdex_preprocessing import Imputer

imputer = Imputer.fit(
    numeric=[[1, 1], [9, 9], [None, None]],
    numeric_types=['Continuous', 'Discrete'],
    categorical=[[['a']], [['a', 'b', 'c']], [None]],
    categorical_set_columns=[0],
)
numeric, categorical = imputer.transform_row([None, None], [None])
# numeric == [5.0, 1.0]; categorical == [('a',)]
```

Catalog snapshots store original missing values, fitted fills, types and counts
in readable JSON v3. Loading rebuilds from the original source and checks the
reproduced transform against the saved parameters. v1/v2 snapshots remain
readable; they retain their formats when no new preprocessing options are used.
Logical remove/restore never refits. Explicit rebuild may refit; compaction fits
on the remaining source objects, so it can change fills and distances. Compacting
away every observed value of an active column raises like a fresh build.

Fills and scales are fixed within one snapshot. Distances and bounds apply to
the resulting complete representations, which can coincide for distinct source
objects. No coordinates are excluded separately for individual pairs. The
existing conservative handling of Jaccard lower bounds remains unchanged.

### Cost and evidence

Numeric medians reuse native `quantiles_select` with expected linear selection
work per column. Modes use frequency tables. Set fitting counts canonicalized
elements and selects top-k with a heap: O(U log k) selection for U distinct
elements (O(U) for k<=1), plus input canonicalization and output ordering. This
adds preprocessing work; unchanged average search performance is not asserted.
Queries only substitute fitted values; they do not scan the source catalog.

Numeric methods: [NumPy quantile documentation](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html),
which cites Hyndman and Fan, *Sample Quantiles in Statistical Packages* (1996).
Median/mode imputation: [scikit-learn SimpleImputer](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html).
Fit on training data only and reuse at evaluation/query time:
[scikit-learn guidance](https://scikit-learn.org/stable/common_pitfalls.html).
The frequency-set rule above is the author's chosen design, not attributed to
these sources.

<a id="quantiles-and-scaling"></a>

## Quantiles and scaling

`mixdex/quantile.hpp` implements Hyndman–Fan type 1 (`InvertedCDF`) for
`NumericType::Discrete` and type 8 (`MedianUnbiased`) for
`NumericType::Continuous`. These are sample quantile conventions, not a test
of whether the input happens to contain integers.

See [quantile definitions](distance-bounds.md#quantiles) for the formulas.

For type 1, each rank boundary `k / n` is represented as a `double`. A
probability equal to that boundary selects order statistic `k`. The next
representable probability above it selects the next order statistic.

### C++ calls

- `quantiles(x_sorted, ps, method)` requires sorted, finite input. It checks
  the method, length, probabilities and accessed values, without scanning
  the whole input. Checking only accessed values does not validate the
  complete array. For q probabilities, time and result storage are O(q).
- `quantiles_select(x_work, ps, method)` accepts unsorted, finite input and
  reorders the working array. All values and probabilities are validated
  before reordering; invalid arguments leave the array unchanged.
- Both require input length to fit `int`. Nonempty probabilities require
  nonempty input; empty probabilities return an empty result. The selection
  path still validates finite input in this case. Invalid methods and
  numeric types throw `std::invalid_argument`, including Release builds.

Selection sorts and deduplicates the required order-statistic indices, then
uses `std::nth_element` on progressively shorter suffixes. With r distinct
indices (r <= min(2q, n)), expected work is O(n + q log q + r*n), and extra
storage is O(q). For a fixed set of probabilities, such as the seven used by
scaling, expected work is O(n). No worst-case linear bound is claimed.

### Python and preprocessing

`mixdex.quantiles` validates one-dimensional, sorted, finite input in O(n)
before calling C++; total time is O(n + q). `mixdex.quantiles_select` copies
the input and delegates validation to C++. Neither modifies the Python input.

Standalone scaling rejects nonfinite values through the same native
selection path. Imputation and scaling share these quantile conventions;
`method_for` rejects an invalid numeric type before fitting the scale.

Catalog snapshot loading retains its exact preprocessing compatibility
check. Old fixtures remain unchanged. A snapshot whose preprocessing relied
on a corrected numerical defect may be rejected and must be rebuilt from
its source data; no silent migration or relaxed comparison is applied.

### Scaling

`fit_scale_params` and `scale_feature` fit numeric medians and widths.
The transform is `(x - median) / width`. See the [design decision](decisions/0002-numeric-scaling.md)
for the effect on distances and the trade-offs of the width selection.
`Scaler::fit` fits all numeric columns; reuse its parameters for stored and
external rows. Width selection tries IQR, then the interdecile range, then
max - min. A width must be positive and finite. The scaled minimum, scaled
maximum and their difference must also be finite. Otherwise fitting tries
the next width. Empty, nonfinite and constant inputs are invalid. If no
width works for a finite nonconstant column, fitting reports overflow.
`ScaleLevel` records which width was selected. Scaling does not refit on each
query.

The [C++ declarations](../include/mixdex/scale.hpp) specify the exception
conditions for each entry point. If subtraction overflows, transformation tries
`value / scale - median / scale`. A nonfinite result raises `std::overflow_error`.
The native Python bindings expose invalid input as `mixdex.InvalidArgument`, a
`ValueError` subclass, and arithmetic overflow from scaling as
`mixdex.RuntimeError`, a `RuntimeError` subclass.

`Scaler::transform` rebuilds and validates the Dataset. Finite coordinates can
round to identical values. If that creates duplicate rows or a disallowed
constant feature, validation fails. `transform_rows` returns a numeric block
and permits repeated rows. In the catalog, rows with identical scaled
representations are grouped before building the index.

`scale` returns a copy of an empty Dataset. `Scaler::transform` also returns
a copy once the numeric feature count matches. `Scaler::fit` requires rows.

Distance kernels recover intermediate overflow with a binary-scaled accumulator.
They retain the original calculation when its result is finite. If the final
normalized result is unrepresentable, the `noexcept` kernels return positive
infinity. This is overflow recovery, not a correctly rounded arithmetic or
underflow guarantee. See [range checks](distance-bounds.md#floating-point-range).
