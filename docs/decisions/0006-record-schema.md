# Prepare named records before search

**Status** · Accepted

## Context

The same integer can be an identifier, an ordered level or a time on a cycle.
Inferring the comparison from the storage type would silently change distances.
Dispatching on every logical type for every candidate would also couple the
search loops to application schemas.

## Decision

Use explicit field specifications. Fit the transforms once and convert supported
fields into the numeric, scalar-category and set representations already used
by the distance kernel. Reuse the fitted transforms for external queries.

Use the same [binary cuts](../../src/data/record_coordinates.hpp) for cycles
and ordinal ranks in C++ and Python. Keep label validation, grouping of
external IDs and snapshot persistence in their respective APIs. The C++ dataset
requires unique prepared rows. The catalog groups IDs that share coordinates.

## Consequences

The application chooses semantics and weights. New field types must preserve
the intended distance and weight contribution when expanded. If a representation
cannot do that, it needs a separate distance and bound analysis.

## Verification

See [named records](../catalog.md#named-records), [native preparation](../../src/data/record_schema.cpp),
[Python cases](../../tests/test_catalog_schema.py), [C++ cases](../../tests/cpp/test_record_schema.cpp) and the
[shared fixture](../../tests/fixtures/record_distances.tsv).
