# Use a fixed weighted distance across feature types

**Status** · Accepted

## Context

An integer category code identifies a label. Subtracting two codes would make the
distance depend on vocabulary order. Comparing whole sets as labels would make
partial overlap indistinguishable from disjoint sets.

## Decision

Use absolute differences for numeric coordinates, mismatch indicators for scalar
categories and Jaccard distance for sets. Fix the active columns and total weight
before indexing. Resolve missing values during preparation. Never change the
denominator for an individual pair.

## Consequences

The same geometry applies to every candidate and query. Different IDs can map
to one point. Two empty sets match, while a missing set carries no such meaning.
Rebuild after a weight change because it can alter neighbor order and invalidate stored bounds.

## Verification

See the [metric and assumptions](../distance-bounds.md#composite-distance-and-safe-bounds),
[set-distance tests](../../tests/test_set_distance.py) and [weight tests](../../tests/cpp/test_weights.cpp).
