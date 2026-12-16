# Distance, bounds and quantiles

[Project overview](../README.md) · [API index](api.md)

Scope: exact arithmetic unless stated otherwise.

## Composite distance and safe bounds

Partition active indices into N (numeric), C (scalar categorical), S (finite sets).
All weights are positive and fixed; W is their sum. Numeric coordinates already
use fixed positive scales. Define

    D(x,y) = [sum_N w_j |x_j-y_j| + sum_C w_j 1[x_j!=y_j]
              + sum_S w_j d_J(x_j,y_j)] / W.

d_J(A,B)=|A symmetric_difference B|/|A union B|, with d_J(empty,empty)=0.
The similarity coefficient is J=1-d_J, so J(empty,empty)=1. Do not use
the same J symbol for both similarity and distance.
The distance d_J is a metric on finite sets; see
[Kosub, 2016](https://arxiv.org/abs/1612.02696v1) and the
[method references](references.md#distance-and-preprocessing).
Each component obeys the triangle inequality. Multiplication by positive weights,
addition and division by fixed W preserve it. Zero distance identifies equal
representations; separate record IDs need not be distinct points.

For a point and a node, use the distance to the numeric bounding box and add w_j
for each absent scalar category. For two nodes, the scalar contribution is w_j
when their category sets are disjoint. For a set feature, use the set bound below.
Normalize once by the same total W after adding all contributions in feature order.

Do NOT apply the scalar absent-category bound to set codes: different sets can
have Jaccard distance less than one. In particular {a} and {a,b} have distance 1/2.
The implementation skips set columns in scalar-category bounds.

### Set cardinalities

Leaves store the smallest and largest canonical set size per set column.
Parents combine child extrema and take the bitwise union of member masks.
Each node stores two sizes and a 64-bit mask per set column, plus one vector
per node. The extra work per column is O(N + nodes) to build the summaries
and O(1) per comparison. Each mask inspects at most 64 member codes.

For two size intervals [a,b] and [c,d], let u = min(b,d), v = max(a,c).
The size-only bound before weighting is zero if u >= v, otherwise (v-u)/v.
For a known query of size m use [m,m]. Explicit query members take precedence
over a code. An unknown code alone contributes one against indexed sets.

For nonempty union, Jaccard similarity is bounded by the smaller cardinality
divided by the larger one ([Deng et al., §2.1, p. 361](https://www.vldb.org/pvldb/vol9/p360-deng.pdf#page=2)).
For disjoint intervals this ratio is at most u/v and v is positive. Overlap
allows equal sizes, including two empty sets. Nested sets at the closest
sizes attain the bound when only interval membership is known.

### Possible members

For canonical member codes from 0 through 63, each bit records whether the
member occurs anywhere in a node. These are member codes, distinct from
dictionary IDs denoting entire sets. An out-of-range code or a saturated
mask disables the refinement. A query uses its actual members.

For intervals [a,b] and [c,d], let t be the minimum of b, d and the number
of shared possible members. Without usable masks take t = min(b,d).
Put w = max(a,t) + max(c,t) - t. Use zero for w = 0 and (w-t)/w otherwise.

For intersection size i <= t the union has at least
max(a,i) + max(c,i) - i members. The resulting similarity upper bound
increases up to min(a,c), then grows as i / max(a,c), then stays at one.
If two empty sets are allowed the distance bound is zero. At i = t choose
t shared members and extend each set to its lower size limit if needed.
When both need extending, all shared members have already been selected,
so the remaining pools are disjoint. The bound is therefore tight for
independently admissible sets under these summaries. It need not be attained
by stored rows. Dropping the masks recovers the size-only formula.

Nonnegative 32-bit member codes give at most 2^31 distinct members.
The gap numerator, denominator and exact Jaccard counts are representable
in binary64. Monotone division preserves the inequality when both distances
use integer differences before division. Use the same downward product rule
as for numeric terms. Ordinary unfiltered kNN orders children by the box
and scalar terms alone, then prunes with the complete bound.

The node-to-node mutual reachability bound is the maximum of the mixed
bounding-box estimate and each node's minimum core distance. Every pair of
points satisfies all three component bounds.

Potential later improvement: a Jaccard ball gives max(0,d_J(q,c)-r), directly by
triangle inequality. It requires its own radii, rounding guard and measurements;
it is not enabled here.

Dictionary sets must be distinct after sorting/deduplication. Otherwise different
codes could represent the same set and bypass Dataset duplicate handling.
Unknown codes are isolated points at distance one from every known set and other
unknown codes (except themselves). Triangle inequality holds since known d_J is
at most one. Unknown codes are not an encoding of a new partially overlapping set.

Audit obligations: disjoint index partition, fixed denominator, empty-set case,
canonical dictionaries, projection/remapping, scaling, stale index rejection,
point/node and node/node finite checks. Tests do not replace the derivation.

Notation: set inclusion allowing equality is written as A subseteq B. Probabilistic
notes use M[Z] and D[Z] for expectation and variance and F_Z(t)=P{Z<t}.
The symbol D(x,y) above denotes a distance, not the variance operator.

<a id="floating-point-range"></a>

## Floating-point range

The ordinary distance expression is retained when it produces a finite result.
Otherwise a private accumulator stores a nonnegative binary fraction and an
integer exponent. Products and additions align those exponents; normalization
materializes the final result only after multiplying by the stored inverse W.
If subtraction of finite coordinates overflows, its operands have opposite
signs, so their absolute values can be accumulated separately. The fallback
takes O(d) work and O(1) storage, in addition to set-comparison work. It can
still return positive infinity when the final result exceeds the double range.
It does not promise correct rounding or recover ordinary-path underflow.

The range guard in `src/distance_range.hpp` prevents mixing this recovered
arithmetic with a geometric bound derived from the original operation order.
The following argument assumes binary64, round-to-nearest, gradual underflow,
finite complete coordinates, validated weights, and no fast-math reassociation.
The guard certifies absence of overflow in the ordinary distance expression.

1. Let r be the stored rounded inverse of the finite sequential weight sum W.
   Positive summands imply each weight is at most W. With b=nextafter(r,0),
   b <= 1/W. If frexp(b) has exponent e, each weight is at most the power
   P_w=2^(1-e). Without explicit weights use P_w=1.
2. Let M be the maximum of one and the absolute rounded differences between
   the query and both bbox endpoints, or the opposing endpoints of two boxes.
   If frexp(M) has exponent a, a conservative bound for both cross distances
   and internal node differences is 2^(a+1). The latter also covers radii,
   because centers are stored points. Reject a nonfinite endpoint difference
   or an unrepresentable coordinate-difference envelope.
3. Every weighted component is bounded by P=2^(a+1)*P_w. Numeric coordinates
   use the envelope above; categorical distances are at most one. A positive
   prefix of t components is at most t*P by monotone rounding, since that
   dyadic upper bound is representable. The dimension count has at most
   31 significant bits, so d*P is exact whenever finite. Checking that d*P
   and (d*P)*r are finite excludes product, sum and normalization overflow.
4. A cheap sufficient case handles M <= 2^256 and
   2^-256 <= r <= 2^256. Then coordinate differences are bounded by 2^258,
   weights by 2^257, d < 2^31, and normalized prefixes by 2^802, safely
   below binary64 overflow. These powers are range budgets, not model parameters.
5. If the guard fails, point/node geometry returns zero; node/node
   mutual reachability retains only the minimum-core-distance bound.
   Pure categorical data need no guard: every component is at most one,
   and their sequential weighted sum is bounded by the validated W.

### Bounding-box estimates

For a query coordinate q and node interval [lo, hi], compute
`max(0, q - hi, lo - q)`. With monotone rounding this is at most the rounded
absolute difference from q to any stored coordinate in the interval.
For two node intervals [a_lo, a_hi] and [b_lo, b_hi], use
`max(0, b_lo - a_hi, a_lo - b_hi)`. This bounds the rounded absolute
difference for every pair of stored coordinates in the two intervals.

For a nonzero numeric or set term with nonunit weight, use the representable
predecessor of the rounded product toward zero. It is at most both the exact
product and the rounded product. A zero or unit contribution or a unit weight makes
the product exact. A scalar category contributes either its weight or zero,
also exact. Therefore each prefix of the bound stays below the corresponding
prefix of the ordinary distance by monotonicity, whether the distance uses
separate multiplication and addition or a fused multiply-add. The shared
positive normalization is applied once, after accumulation. The bounding-box
estimates support gradual underflow. The former ball estimates could
overestimate distances when their relative rounding allowance rounded to zero.

The arithmetic takes O(d) work for d active features, plus scalar-category
membership checks for one node or intersection checks for two nodes.
See [Goldberg on gradual underflow](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html)
and [Clang's floating-point contraction options](https://clang.llvm.org/docs/UsersManual.html#cmdoption-ffp-contract).

The numeric early cutoff uses the same dyadic-prefix argument for its remaining
categorical additions. It completes the distance if the guard fails.
The range guard adds constant work to a bound. A lower bound can lead to more
distance evaluations when it prunes fewer nodes.

Primitive contracts: Microsoft CRT documentation for
[`frexp`](https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/frexp?view=msvc-170)
and [`ldexp`](https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/ldexp?view=msvc-170).

<a id="quantiles"></a>

## Quantile definitions

`mixdex/quantile.hpp` implements Hyndman–Fan type 1 (`InvertedCDF`) for
`NumericType::Discrete` and type 8 (`MedianUnbiased`) for
`NumericType::Continuous`. These are sample quantile conventions, not a test
of whether the input happens to contain integers.

For sorted values x[1], ..., x[n] and a probability p in [0, 1], let
j = floor(n*p + m) and g = n*p + m - j. Indices outside [1, n] select the
nearest endpoint. The result is (1 - gamma)*x[j] + gamma*x[j + 1], where:

| Method | m | gamma |
| --- | --- | --- |
| Type 1 | 0 | 0 when g == 0, otherwise 1 |
| Type 8 | (p + 1)/3 | g |

p = 0 and p = 1 return the minimum and maximum exactly. Type 1 selects an
observed value; type 8 interpolates. No application comparison tolerance is
used to widen a rank boundary. As with other double implementations, n*p
and interpolation are subject to floating-point rounding.

Repeated endpoints and zero/one interpolation weights return the endpoint
directly, preserving constant subnormal values. Other interpolation keeps the
weighted-sum operation order used by existing snapshots. If this produces a
nonfinite value or leaves the endpoint interval, `std::lerp` provides the
finite, bounded fallback. This does not promise correctly rounded quantiles
for every possible floating-point input.

- Hyndman, R. J.; Fan, Y. (1996). *Sample Quantiles in Statistical Packages*.
  The American Statistician 50(4), 361–365.
  [Author record](https://robjhyndman.com/publications/quantiles/),
  [definitions and method numbering in R](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/quantile.html).
- C++ working draft: [`std::lerp` guarantees](https://eel.is/c++draft/c.math.lerp),
  [`std::nth_element` and its complexity](https://eel.is/c++draft/alg.nth.element).
- [NumPy quantile documentation](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html)
  supplies an independent reference in the Python tests.

<a id="parallel-boruvka"></a>

## Parallel Boruvka invariants

Each Boruvka round reads a fixed union-find
partition. Merge/compression and counter reduction happen only after all tasks
have joined. No task updates union-find during candidate search.

Each component has an independent best edge, ordered by
(weight, min(endpoint), max(endpoint)) in deterministic mode. Its mutex serializes
all reads/writes of that edge during search. Relaxed atomic weights are pruning
hints; the definitive edge comparison occurs under the mutex.

Within a round the best weight never increases. An older larger weight can only
retain unnecessary candidates. Deterministic mode admits equal weights so the
endpoint tie-break is not skipped. Round reset precedes the next parallel region;
all workers must see the new round state through the region synchronization.

The two endpoint components are updated separately. No operation assumes an
atomic pair of updates: an intermediate state simply retains more work for the
component not yet updated. Locks are never nested, so these updates cannot form
a lock-order cycle. Distinct components do not share one global critical
section. Mutex storage is O(number of points), alongside the existing candidate
and atomic-weight arrays.

This argument depends on immutable UF during search and the task-join boundary.
It does not establish safety if a future change merges components inside a task.
Finite tests check edge/weight determinism across thread counts and full HDBSCAN
results; their agreement is not a substitute for those synchronization invariants.

API validation and preprocessing contracts: [Quantiles and scaling](preprocessing.md#quantiles-and-scaling).
