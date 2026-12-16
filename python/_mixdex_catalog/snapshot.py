"""Build and query one catalog snapshot."""

import threading

import numpy as np

import mixdex
from mixdex_schema import _RecordSchema
from .filters import PreparedFilter
from .source import checked_ids, prepare_source
from .persistence import checksum, json_copy, read_snapshot, write_snapshot
from .transform import _CatalogTransform


class CatalogSnapshot:
    """Owns an immutable dataset/index; publishes copy-on-write activity masks.

    New or changed records enter through build/rebuild. No in-place geometry updates.
    Numeric types default to continuous. None is missing; imputation is opt-in.
    """

    def __init__(self):
        raise TypeError("use CatalogSnapshot.build, from_records or load")

    @classmethod
    def build(
        cls,
        ids,
        numeric=None,
        categorical=None,
        *,
        numeric_names=None,
        categorical_names=None,
        weights=None,
        version="",
        leaf_size=40,
        categorical_set_columns=(),
        numeric_types=None,
        impute=False,
    ):
        return cls._build(
            ids,
            numeric,
            categorical,
            numeric_names=numeric_names,
            categorical_names=categorical_names,
            weights=weights,
            version=version,
            leaf_size=leaf_size,
            categorical_set_columns=categorical_set_columns,
            numeric_types=numeric_types,
            impute=impute,
        )

    @classmethod
    def from_records(cls, ids, records, *, schema, weights=None, version="", leaf_size=40):
        """Build from named fields and weights on the original features."""
        record_schema = _RecordSchema(schema)
        numeric, categorical = [], []
        for record in records:
            num_row, cat_row = record_schema.encode(record)
            numeric.append(num_row)
            categorical.append(cat_row)
        return cls._build(
            ids,
            numeric,
            categorical,
            weights=record_schema.coordinate_weights(weights),
            version=version,
            leaf_size=leaf_size,
            record_schema=record_schema,
            **record_schema.layout(),
        )

    @classmethod
    def _build(cls, ids, numeric=None, categorical=None, *, record_schema=None, **options):
        source, types = prepare_source(
            ids, numeric, categorical, record_schema=record_schema, **options
        )
        obj = object.__new__(cls)
        obj._record_schema = record_schema
        constant_columns = (
            record_schema.constant_columns if record_schema is not None else frozenset()
        )
        obj._source = json_copy(source)
        obj._snapshot_id = checksum(obj._source)
        obj._filter_owner = object()
        obj._ids = tuple(source["ids"])
        obj._id_set = frozenset(obj._ids)
        obj._lock = threading.RLock()
        obj._version = source["version"]
        obj._transform, obj._data, obj._groups, obj._excluded = _CatalogTransform.fit(
            obj._source,
            source["numeric"],
            source["categorical"],
            types,
            constant_columns,
        )
        obj._index = (
            None
            if obj._data is None
            else mixdex.Index(
                obj._data,
                mixdex.SearchMethod.BallTree,
                source["leaf_size"],
            )
        )
        obj._id_to_row = {id_: row for row, group in enumerate(obj._groups) for id_ in group}
        obj._publish_activity(frozenset())
        return obj

    @property
    def version(self):
        return self._version

    def _publish_activity(self, inactive):
        mask = np.array(
            [any(id_ not in inactive for id_ in g) for g in self._groups], dtype=np.uint8
        )
        mask.flags.writeable = False
        self._activity = (inactive, mask)
        self._activity_id = checksum(sorted(inactive))

    def remove(self, ids):
        """Logical deletion; unknown IDs reject the whole operation."""
        ids = checked_ids(ids)
        if not set(ids) <= self._id_set:
            raise KeyError("unknown external ID")
        with self._lock:
            self._publish_activity(self._activity[0] | frozenset(ids))

    def restore(self, ids):
        ids = checked_ids(ids)
        if not set(ids) <= self._id_set:
            raise KeyError("unknown external ID")
        with self._lock:
            self._publish_activity(self._activity[0] - frozenset(ids))

    def report(self):
        """Returns a detached report; rows refer to this snapshot only."""
        parameters = self._transform.parameters
        kept = set(parameters["numeric_columns"]) | {
            len(self._source["numeric_names"]) + j for j in parameters["categorical_columns"]
        }
        names = self._source["numeric_names"] + self._source["categorical_names"]
        dropped = [
            dict(
                position=j,
                name=name,
                reason=(
                    "zero_weight"
                    if self._source["weights"][j] == 0
                    else "no_valid_rows" if not self._groups else "constant"
                ),
            )
            for j, name in enumerate(names)
            if j not in kept
        ]
        return dict(
            dropped_features=dropped,
            source_to_row=[self._id_to_row.get(i) for i in self._ids],
            id_to_row=dict(self._id_to_row),
            groups=[list(g) for g in self._groups],
            excluded=dict(self._excluded),
            transform=json_copy(parameters),
        )

    def stats(self):
        with self._lock:
            inactive, mask = self._activity
        return dict(
            version=self.version,
            snapshot_id=self._snapshot_id,
            films=len(self._ids),
            indexed_points=len(self._groups),
            indexed_films=len(self._id_to_row),
            active_films=len(self._id_to_row.keys() - inactive),
            inactive_films=len(inactive),
            excluded_films=len(self._excluded),
            active_points=int(mask.sum()),
            informative_features=self._transform.feature_count,
        )

    def prepare_filter(self, allowed_ids):
        """Compile a reusable allowlist for this exact snapshot, not a future rebuild."""
        return PreparedFilter(
            self._filter_owner, frozenset(checked_ids(allowed_ids)), self._id_to_row
        )

    def search(self, numeric=(), categorical=(), k=10, *, exclude_ids=(), allowed_ids=None):
        """Exact top-k distinct eligible record IDs, sorted by (distance, ID).

        Filter objects are fixed for one call. Unknown exclusion IDs are ignored.
        A returned incomplete flag means fewer than k eligible records were found.
        """
        if type(k) is not int or not 1 <= k < 2**31:
            raise ValueError("k must be positive int32")
        a, b, sets = self._transform.query(numeric, categorical)
        excluded = frozenset(checked_ids(exclude_ids))
        prepared = (
            allowed_ids
            if isinstance(allowed_ids, PreparedFilter)
            else (None if allowed_ids is None else self.prepare_filter(allowed_ids))
        )
        if prepared is not None and prepared._owner is not self._filter_owner:
            raise ValueError("prepared filter belongs to another snapshot; prepare it again")
        allowed = None if prepared is None else prepared._allowed
        with self._lock:
            inactive, mask = self._activity
            activity_id = self._activity_id
        if prepared is not None:
            mask = prepared._mask(inactive, activity_id, len(self._groups))

        def eligible(id_):
            return (
                id_ not in inactive and id_ not in excluded and (allowed is None or id_ in allowed)
            )

        if self._index is None:
            return dict(
                items=[],
                version=self.version,
                snapshot_id=self._snapshot_id,
                activity_id=activity_id,
                incomplete=True,
            )
        # The precise activity/allowlist mask is reused; inspect only rows affected
        # by per-request exclusions (including partial duplicate groups).
        affected = {self._id_to_row[i] for i in excluded if i in self._id_to_row}
        excluded_rows = sorted(r for r in affected if not any(eligible(i) for i in self._groups[r]))
        points = mixdex.knn_filtered(
            self._index, a, b, k, mask, excluded_rows, categorical_sets=sets, include_ties=True
        )
        excluded_row_set = set(excluded_rows)
        films = [
            (id_, distance)
            for row, distance in points
            if mask[row] and row not in excluded_row_set
            for id_ in self._groups[row]
            if eligible(id_)
        ]
        films.sort(key=lambda pair: (pair[1], pair[0]))
        return dict(
            items=films[:k],
            version=self.version,
            snapshot_id=self._snapshot_id,
            activity_id=activity_id,
            incomplete=len(films) < k,
        )

    def search_record(self, record, k=10, **filters):
        """Search using the named fields supplied to from_records."""
        if self._record_schema is None:
            raise ValueError("record search requires a record schema")
        numeric, categorical = self._record_schema.encode(record)
        return self.search(numeric, categorical, k, **filters)

    def search_by_id(self, id_, k=10, **filters):
        (id_,) = checked_ids([id_])
        if id_ not in self._id_set:
            raise KeyError(id_)
        if id_ in self._excluded:
            with self._lock:
                activity_id = self._activity_id
            return dict(
                items=[],
                version=self.version,
                snapshot_id=self._snapshot_id,
                activity_id=activity_id,
                incomplete=True,
                reason=self._excluded[id_],
            )
        pos = self._ids.index(id_)
        excluded = set(filters.pop("exclude_ids", ())) | {id_}
        return self.search(
            self._source["numeric"][pos],
            self._source["categorical"][pos],
            k,
            exclude_ids=excluded,
            **filters,
        )

    def save(self, path):
        """Atomically save the source, fitted parameters and current activity."""
        with self._lock:
            inactive, _ = self._activity
        write_snapshot(path, self._source, self._transform.parameters, inactive)

    @classmethod
    def load(cls, path):
        """Validate a saved snapshot and rebuild its fitted index."""
        payload = read_snapshot(path)
        source = payload["source"]
        obj = cls._from_source(source)
        if obj._transform.parameters != payload["transform"]:
            raise ValueError("snapshot preprocessing is incompatible with this library")
        obj.remove(payload["inactive"])
        return obj

    @classmethod
    def _from_source(cls, source):
        if "record_schema" not in source:
            return cls.build(**source)
        source = dict(source)
        schema = _RecordSchema.from_state(source.pop("record_schema"))
        if source["impute"] is not False or any(
            source[key] != value for key, value in schema.layout().items()
        ):
            raise ValueError("record schema does not match the stored columns")
        return cls._build(**source, record_schema=schema)

    def rebuild(self, *, version=None, compact=False):
        """Builds a new independent snapshot. compact=True permanently drops inactive IDs."""
        source = json_copy(self._source)
        with self._lock:
            inactive = self._activity[0]
        if compact:
            kept = [i for i, id_ in enumerate(self._ids) if id_ not in inactive]
            for key in ("ids", "numeric", "categorical"):
                source[key] = [source[key][i] for i in kept]
        if version is not None:
            source["version"] = version
        obj = type(self)._from_source(source)
        if not compact:
            obj.remove(inactive)
        return obj
