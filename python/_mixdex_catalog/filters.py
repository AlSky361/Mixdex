"""Reusable allowlists bound to one snapshot."""

import threading

import numpy as np


class PreparedFilter:
    """Snapshot-bound reusable allowlist; caches only one activity revision.

    Create with snapshot.prepare_filter. Membership is fixed; activity is not.
    """

    __slots__ = ("_owner", "_allowed", "_ids", "_rows", "_lock", "_cache")

    def __init__(self, owner, allowed, row_by_id):
        self._owner = owner
        self._allowed = frozenset(allowed)
        self._ids = tuple(self._allowed & row_by_id.keys())
        self._rows = np.fromiter(
            (row_by_id[i] for i in self._ids), dtype=np.int32, count=len(self._ids)
        )
        self._rows.flags.writeable = False
        self._lock = threading.Lock()
        self._cache = None

    def _mask(self, inactive, activity_id, n_rows):
        with self._lock:
            if self._cache is not None and self._cache[0] == activity_id:
                return self._cache[1]
            mask = np.zeros(n_rows, dtype=np.uint8)
            if inactive:
                keep = np.fromiter(
                    (i not in inactive for i in self._ids), dtype=np.bool_, count=len(self._ids)
                )
                mask[self._rows[keep]] = 1
            else:
                mask[self._rows] = 1
            mask.flags.writeable = False
            self._cache = (activity_id, mask)
            return mask
