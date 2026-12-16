# Keep catalog activity separate from index geometry

**Status** · Accepted

## Context

Multiple record IDs can share one point. Physically deleting a point when one
ID disappears could hide other records and invalidate the tree during queries.

## Decision

Keep coordinates fixed for the lifetime of a snapshot. Publish an updated
activity state on remove or restore. A query keeps one state throughout its
search. Use SnapshotStore when replacing a snapshot so shared IDs retain their
latest activity.

## Consequences

Record removal avoids immediate tree reconstruction. Inactive rows can still
occupy memory and contribute geometric representatives. Rebuild to change
geometry. Existing spanning trees and clustering results are unaffected by
activity changes and need separate recomputation if membership changes.

## Verification

See [update semantics](../catalog.md#updates-and-persistence),
[snapshot](../../python/_mixdex_catalog/snapshot.py), [store](../../python/_mixdex_catalog/storage.py),
[persistence](../../python/_mixdex_catalog/persistence.py) and [catalog tests](../../tests/test_catalog.py).
