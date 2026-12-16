# Use conservative bounds for floating-point pruning

**Status** · Accepted

## Context

A lower bound proved in real arithmetic can exceed the distance computed in
binary64. An unsafe comparison may discard a closer neighbor or an edge needed
by a minimum spanning tree. A fixed tolerance has no uniform meaning across scales.

## Decision

Use numeric interval gaps, scalar category membership and set cardinality gaps
refined by possible member masks
with conservative arithmetic.
Check the numeric range before trusting geometric terms. When the check fails,
use zero for point-to-node geometry and retain only applicable core-distance
bounds for mutual reachability. A radius computed in floating point cannot establish safe pruning on its own.

## Consequences

The fallback can open more nodes. Correctness depends on the specified rounding
and evaluation assumptions. Revisit the derivation before enabling reassociation,
changing the scalar type or adding another distance component.

## Verification

Read the [range argument](../distance-bounds.md#floating-point-range) alongside
[the guard](../../src/distance_range.hpp), [numeric stress cases](../../tests/test_numeric_extremes.py)
and [tree bounds](../../src/index/ball_tree_bounds.cpp).
