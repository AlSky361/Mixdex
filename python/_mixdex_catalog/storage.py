"""Atomic replacement of live catalog snapshots."""

import threading

from .snapshot import CatalogSnapshot


class SnapshotStore:
    """Publishes a complete snapshot; in-flight requests retain their old reference."""

    def __init__(self, snapshot):
        if not isinstance(snapshot, CatalogSnapshot):
            raise TypeError("snapshot required")
        self._lock = threading.Lock()
        self._snapshot = snapshot

    def current(self):
        with self._lock:
            return self._snapshot

    def replace(self, snapshot):
        if not isinstance(snapshot, CatalogSnapshot):
            raise TypeError("snapshot required")
        with self._lock:
            old = self._snapshot
            if old is not snapshot:
                locks = sorted((old._lock, snapshot._lock), key=id)
                with locks[0], locks[1]:
                    # Activity of shared IDs comes from the live store, not the
                    # possibly older state captured when rebuilding started.
                    inactive = (snapshot._activity[0] - old._id_set) | (
                        old._activity[0] & snapshot._id_set
                    )
                    snapshot._publish_activity(inactive)
            self._snapshot = snapshot
        return old

    def search(self, *args, **kwargs):
        return self.current().search(*args, **kwargs)

    def remove(self, ids):
        with self._lock:
            self._snapshot.remove(ids)

    def restore(self, ids):
        with self._lock:
            self._snapshot.restore(ids)

    def search_record(self, *args, **kwargs):
        return self.current().search_record(*args, **kwargs)

    def search_by_id(self, *args, **kwargs):
        return self.current().search_by_id(*args, **kwargs)

    def stats(self):
        return self.current().stats()
