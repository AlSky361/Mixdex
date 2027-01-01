# Numeric and C++ contracts

[Project overview](../README.md) · [API index](api.md)

## Reproducibility

Use identical ordered rows, feature and category codes, weights, parameters and
seed. The CMake targets disable floating-point contraction on GCC and Clang
and select strict floating-point arithmetic on MSVC. Use IEEE binary64 with
round-to-nearest and gradual underflow.

- BallTree keeps the first maximum in feature scan order (numeric first).
  Median partitions break value ties by row index. Each child retains increasing
  row order until its own split, so center sums and equal-distance center
  choices follow row order. Construction reuses one temporary index per row.
- For independent iterations, parallel_for rethrows the exception from the
  lowest failing index after workers join. Callback side effects and execution
  order are unspecified.
- Use deterministic MST mode (the default) for reproducible tied edges.
  Timing, traversal counters and the explicitly relaxed MST mode are excluded.
- Synthetic samples use the high 53 bits of MT19937-64, a polar transform
  and a fixed [logarithm series](https://dlmf.nist.gov/4.6.E4).
  Seeds from versions using a standard-library normal distribution can
  produce different samples. Archive input data for historical comparisons.

<a id="numeric-types-and-errors"></a>

## Numeric types and errors

Library-authored comments, error messages and warnings use English.

Mixdex uses `std::int32_t` for `Idx` and `Code`, `std::uint64_t` for
`Count`, and `std::size_t` for buffer sizes. Supported targets require a
32-bit `int` because several C++ and Python interfaces expose `int` directly.
Changing signed statistics to unsigned statistics requires recompiling C++ clients.

- A required row index must satisfy `0 <= i < n`.
- `kInvalidIdx == -1` means absence only in fields that explicitly allow it,
  such as missing children in a tree. It is not an accepted row index.
- Prepared category codes are nonnegative. Dataset construction reserves the
  largest code because category counts need `max_code + 1`.
- Negative category inputs retain their existing missing-value behavior:
  `Strict` rejects them; `Clean` removes affected rows. Imputation is a separate
  preprocessing step. Numerical non-finite values retain the Dataset policy.
- Noise labels, unlabeled training entries and automatic parameters have their
  own documented `-1` conventions. They are not row indices.

Both Dataset constructors accept zero rows with a valid feature schema. Metadata is retained, coordinate buffers are empty, and
categorical code counts are zero. No cleanup warnings are emitted for an
initially empty dataset. Column views are empty and do not offset an empty
buffer. There are no valid row indices. A malformed empty schema is still
rejected; this storage contract does not make an empty dataset valid input to
every algorithm or to fitting a Scaler.

`DatasetPolicy::KeepConstants` keeps constant columns while retaining the
strict checks for missing values and duplicate rows. Use it for prepared
coordinates whose distances to external queries must be preserved. Unknown
policy values throw `std::invalid_argument` before cleanup or warnings.

For stored-row queries, `BallTree` and `BruteForceSearch` check the query
index against the borrowed Dataset before accessing coordinates. An invalid
index throws `std::invalid_argument`, even for an empty Dataset. Direct
`Dataset::row` and column accessors still require valid indices.

The classifier and LOF reject out-of-range neighbor indices from custom
searches with `std::invalid_argument` before using them to access labels
or training statistics. LOF requires exactly `k` neighbors. The classifier
can vote with fewer labeled neighbors and returns `kUnlabeled` if none are found.

Low-level supporting containers have explicit preconditions:

- `FixedMaxHeap` retains at most its capacity, ordered by (distance, index).
  `max_distance` is a pruning cutoff: positive infinity until full, and also
  when empty. `farthest` returns the actual farthest retained distance, or zero
  when empty. Insertions require a nonnegative distance (positive infinity is
  allowed, NaN is not) and a nonnegative index; Debug builds assert this.
  Construction can throw allocation/length exceptions. If `reset` fails to
  allocate, retained entries and logical capacity are unchanged; an internal
  buffer may already have reserved more space. Successful reset clears entries
  while reusing storage; geometric buffer growth avoids allocating at every
  one-element capacity increase. Top-k selection takes O(k) initial heap construction
  and O(log k) per accepted replacement, with O(k) storage.
- `UF(n)` accepts zero and rejects negative n with `std::invalid_argument`
  before constructing its buffers. Element indices must be in [0,n); Debug
  builds assert this, while Release keeps the unchecked `noexcept` fast path.
  `find_compress`, `same`, `unite` and `flatten` modify parent links.
  Concurrent `find_root` calls require that no thread modifies the structure.
  Union by size and path splitting use O(n) storage; the amortized operation
  bound is described in the [method references](references.md#supporting-structures).

Dataset row and feature counts must fit the signed index range. Buffer products,
edge counts and cluster IDs have separate limits; a valid row count alone does
not establish that a derived structure fits. Checked narrowing throws
`std::length_error`, invalid arguments throw `std::invalid_argument`, and counter
overflow throws `std::overflow_error`. Python maps these to its corresponding
exceptions. Integers outside the range of a bound C++ argument are rejected by
the binding before the algorithm runs.

`Scaler::transform_rows` checks the buffer product before reading the block.
Zero rows accept an empty numeric buffer. See the
[scaling contract](preprocessing.md#scaling) for error handling.

`build_full_mreach_edges` in C++ and `full_mreach_edges` in Python keep
the complete graph in memory. They require one core distance per row and
reject the request before allocating edges if n(n - 1)/2 exceeds the signed
index limit used by Boruvka or the edge vector's capacity limit. With 32-bit
indices, 65,537 rows already exceed the index limit. Smaller complete graphs
still need quadratic memory and may exhaust the available RAM.

The integer rules follow the C++ working draft:
[`std::in_range`](https://eel.is/c++draft/utility.intcmp),
[representability of expression results](https://eel.is/c++draft/expr.pre), and
[unsigned arithmetic](https://eel.is/c++draft/basic.fundamental).

`parallel_for` accepts zero work and rejects negative counts. `chunk_begin`
requires a nonnegative total, a positive partition count, and a partition
boundary from zero through the partition count, inclusive.

Statistics never intentionally wrap. Task-local DT-Boruvka counters mark
exhaustion and report it after the task region; counter reductions are checked.
The optional atomic kNN visit counter checks before publishing an increment.
These checks preserve asymptotic complexity, but profiling has runtime overhead.

`f_equal` treats equal signed infinities as equal, all other pairs containing an
infinity as unequal, and every pair containing NaN as unequal. Finite comparisons
retain the relative/absolute tolerance rule. This is not a transitive equivalence
relation and must not replace exact equality for deduplication or sorting.

<a id="data-views"></a>

## C++ data views

Dataset stores separate row-major numeric and categorical buffers. Rows use
`std::span<const T>`; columns use `StridedSpan<T>`. A view borrows its source and
expires when that storage is destroyed or replaced. It does not freeze the data.

`StridedSpan` addresses element `i` as `pointer[i * stride]`, with stride measured
in elements. Construction and `operator[]` are unchecked: every addressed element
must belong to the source buffer, and offset products must be representable.
`data()` returns only the first element's address; it does not imply contiguity.
`is_contiguous()` is true for at most one element or a unit stride.

| Operation | Contract and cost |
| :--- | :--- |
| `at(i)` | Throws `std::out_of_range` unless `i < size()`; O(1) |
| `subspan(offset, count)` | Checks `offset <= size()` and `count <= size() - offset`; O(1) |
| `to_vector()` | Owns a detached copy; O(n) time and memory for numeric elements |
| `copy_to(T*, step)` | Unchecked destination capacity; O(n) assignments |
| `copy_to(std::span<T>, step)` | Checks destination extent and positive step for nonempty copies before writing; O(n) |

A valid empty subspan retains the original base pointer and stride. It never
computes a physical end address beyond the backing array. Its `data()` must not
be interpreted as the original slice boundary. Empty copies do no work and
accept empty destinations. Source and destination must not overlap.

The destination span covers the entire writable backing range, including gaps:

```cpp
#include <span>
#include <mixdex/utils/strided_span.hpp>

const int rows[]{1, 2, 3, 4, 5, 6};
mixdex::StridedSpan<int> column(rows + 1, 3, 2); // 2, 5.
int output[3]{};
column.copy_to(std::span<int>(output), 2); // 2, 0, 5.
```

`StridedIterator` is a read-only forward iterator. It supports independent
multipass traversal, postfix increment, `std::distance` and ranges algorithms.
It stores a logical position, so `end()` does not construct a strided end pointer.
It is not a random-access or contiguous iterator; `std::distance` takes O(n).
Equality includes the source pointer, stride and position.

Pointer copying remains noexcept for nonthrowing element assignments; assignments
of user-defined elements can propagate exceptions. Checked operations can throw.
For built-in numeric types, view creation, indexing and iterator increments are
O(1), with O(1) view storage and no allocation.

### Sources

- [C++ pointer arithmetic](https://eel.is/c++draft/expr.add).
- [Forward iterator requirements](https://eel.is/c++draft/iterator.concept.forward).
- [Copy algorithm preconditions](https://eel.is/c++draft/alg.copy).

<a id="c-graph-utilities"></a>

## C++ graph utilities

`Graph::add_edge` reserves storage before publishing a new edge. An allocation
failure preserves existing edge IDs, deletion flags, and adjacency entries.
Reservations can invalidate pointers or iterators into these vectors.
`get_edges()` and `incident_edges()` include removed edges to retain stable IDs.
`boruvka(graph)` builds a minimum spanning forest from active edges.
`mst_edge_recall(candidate, reference)` divides the number of shared
unordered endpoint pairs by the number of distinct reference pairs.
Weights are ignored. An empty reference yields zero. This follows the
[set-based definition of recall](https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-unranked-retrieval-sets-1.html).

`UFMembers` exposes the usual disjoint-set queries and maintains member lists.
`unite(a, b)` returns the representative, including when both vertices already
belong to one component. It can throw on allocation failure without changing
the partition or member lists. The base `UF` is private so unions always
maintain those lists. Use `UF` directly when member lists are unnecessary.
