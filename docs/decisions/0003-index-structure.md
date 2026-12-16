# Separate tree partitioning from pruning

**Status** · Accepted

## Context

Searching every point provides a reference answer but repeats work for many
queries. A numeric partition alone cannot measure agreement between labels.
A useful split and a safe reason to skip a subtree are different requirements.

## Decision

Keep an exhaustive search path and a binary BallTree over the same prepared
data. Use feature dispersion to select a split and the median position to
divide the rows. Base pruning on admissible bounds for the requested distance.
A split on a set code cannot justify a scalar mismatch bound for that set.
For example, two different codes can represent sets with a nonempty intersection.

The [density hierarchy](../../src/density/hierarchy.cpp) constructs a BallTree
directly for exact dual-tree Boruvka, which needs node bounds and child links.
Approximate mode builds a neighbor graph through the search interface.

Search factories, Index and the exact density hierarchy use
`BallTree::Summaries::SearchOnly`. They skip center selection, both radii
and lists of set codes. Scalar code lists, set summaries and minimum core
distances remain available. Direct construction in C++ and Python retains
full diagnostics by default. In C++ check `has_diagnostics()` before
inspecting a tree obtained through a search factory.

## Consequences

The tree can exploit informative features while keeping the leaf scans exact.
Weak bounds can still lead to a full scan plus traversal overhead. Use a
representative query workload to compare search costs before relying on a speedup.

## Verification

Compare the [search factory](../../src/index/factory.cpp), [partitioning](../../src/index/ball_tree.cpp)
and [bound calculations](../../src/index/ball_tree_bounds.cpp). Check [external queries](../../tests/test_external_query.py)
and [index tests](../../tests/test_index.py).
