"""Fit catalog coordinates and apply the same transforms to queries."""

import math
from numbers import Real

import numpy as np

import mixdex
from mixdex_encoding import LabelEncoder, SetEncoder, category_value as _category
from mixdex_preprocessing import Imputer
from .persistence import json_copy


def _dataset(num, cat, names, types, *, keep_constants=False):
    n = len(num) if num else len(cat)
    nn = len(num[0]) if num else 0
    nc = len(cat[0]) if cat else 0
    constructor = mixdex.Dataset._from_prepared_columns if keep_constants else mixdex.Dataset
    return constructor(
        [v for row in num for v in row],
        [v for row in cat for v in row],
        n,
        nn,
        nc,
        [mixdex.FeatureType.Numeric] * nn + [mixdex.FeatureType.Categorical] * nc,
        list(types),
        names,
    )


def _group_rows(rows):
    """Group identical representations in first occurrence order."""
    positions = {}
    numeric, categorical, groups = [], [], []
    for num, cat, ids in rows:
        key = (tuple(num), tuple(cat))
        if key not in positions:
            positions[key] = len(groups)
            numeric.append(list(num))
            categorical.append(list(cat))
            groups.append([])
        groups[positions[key]].extend(ids)
    return numeric, categorical, groups


class _CatalogTransform:
    """Fit and apply the feature transform for one catalog geometry."""

    def __init__(self, source, constant_columns):
        self._constant_columns = constant_columns
        self._source_shape = (len(source["numeric_names"]), len(source["categorical_names"]))
        self._set_columns = frozenset(source.get("categorical_set_columns", ()))
        self._imputer = None
        self._scaler = None

    @classmethod
    def fit(cls, source, num, cat, types, constant_columns):
        transform = cls(source, constant_columns)
        if source.get("impute", False):
            transform._imputer = Imputer.fit(
                num,
                cat,
                numeric_types=types,
                categorical_set_columns=source["categorical_set_columns"],
                weights=source["weights"],
            )
            num, cat = transform._imputer.transform(num, cat)
        data, groups, excluded = transform._fit_rows(source, num, cat, types)
        return transform, data, groups, excluded

    def _fit_rows(self, source, num, cat, types):
        ids = source["ids"]
        w = source["weights"]
        names_n = source["numeric_names"]
        names_c = source["categorical_names"]
        nn, nc = len(names_n), len(names_c)
        excluded = {}
        valid = []
        pos_n = [j for j in range(nn) if w[j] > 0]
        pos_c = [j for j in range(nc) if w[nn + j] > 0]
        for i, id_ in enumerate(ids):
            if any(num[i][j] is None for j in pos_n) or any(cat[i][j] is None for j in pos_c):
                excluded[id_] = "missing_features"
            else:
                valid.append(i)
        keep_n = [j for j in pos_n if valid and any(num[i][j] != num[valid[0]][j] for i in valid)]
        keep_c = [
            j
            for j in pos_c
            if valid
            and (j in self._constant_columns or any(cat[i][j] != cat[valid[0]][j] for i in valid))
        ]
        keep_constants = not self._constant_columns.isdisjoint(keep_c)
        encoders = tuple(
            (SetEncoder if j in self._set_columns else LabelEncoder).fit([cat[i][j] for i in valid])
            for j in keep_c
        )
        maps = [encoder.classes for encoder in encoders]
        raw_n, raw_c, groups = _group_rows(
            (
                [num[i][j] for j in keep_n],
                [encoder.encode(cat[i][j]) for encoder, j in zip(encoders, keep_c)],
                (ids[i],),
            )
            for i in valid
        )
        medians, scales, levels = [], [], []
        self._keep_n, self._keep_c = tuple(keep_n), tuple(keep_c)
        self._encoders = encoders
        self._set_positions = frozenset(p for p, j in enumerate(keep_c) if j in self._set_columns)
        kept_weights = [w[j] for j in keep_n] + [w[nn + j] for j in keep_c]
        kept_names = [names_n[j] for j in keep_n] + [names_c[j] for j in keep_c]
        kept_types = [types[j] for j in keep_n]
        data, ordered_groups = None, ()
        if groups:
            raw = _dataset(raw_n, raw_c, kept_names, kept_types, keep_constants=keep_constants)
            if keep_n:
                scaler = mixdex.Scaler.fit(raw)
                medians, scales = list(scaler.medians), list(scaler.scales)
                levels = [int(v.value) for v in scaler.levels]
                scaled = scaler.transform_rows(np.asarray(raw_n, dtype=np.float64)).tolist()
                self._scaler = scaler
            else:
                scaled = raw_n
            # Floating-point scaling can collapse formerly different coordinates.
            final_n, final_c, final_groups = _group_rows(zip(scaled, raw_c, groups))
            data = _dataset(final_n, final_c, kept_names, kept_types, keep_constants=keep_constants)
            if kept_weights:
                data.set_weights(kept_weights)
            for p in self._set_positions:
                data.set_category_sets(p, encoders[p].dictionary)
            ordered_groups = tuple(tuple(sorted(g)) for g in final_groups)
        parameters = dict(
            numeric_columns=keep_n,
            categorical_columns=keep_c,
            categories=maps,
            medians=medians,
            scales=scales,
            levels=levels,
            weights=kept_weights,
            names=kept_names,
        )
        if "numeric_types" in source:
            parameters["numeric_types"] = [t.name for t in types]
            parameters["imputation"] = (
                self._imputer.parameters() if self._imputer is not None else None
            )
        self.parameters = json_copy(parameters)
        return data, ordered_groups, excluded

    @property
    def feature_count(self):
        return len(self._keep_n) + len(self._keep_c)

    def query(self, numeric, categorical):
        a, b = list(numeric), list(categorical)
        if (len(a), len(b)) != self._source_shape:
            raise ValueError("query must match source schema, before feature removal")
        if self._imputer is not None:
            a, b = self._imputer.transform_row(a, b)
        out_n = []
        for j in self._keep_n:
            v = a[j]
            if (not isinstance(v, Real) or isinstance(v, (bool, np.bool_))) or not math.isfinite(v):
                raise ValueError("query has missing numeric features; use service fallback")
            out_n.append(v)
        if self._scaler is not None:
            try:
                out_n = self._scaler.transform_rows(np.asarray([out_n], dtype=np.float64))[
                    0
                ].tolist()
            except mixdex.RuntimeError as error:
                raise ValueError("query scaling overflow") from error
        out_c = []
        out_sets = [[] for _ in self._keep_c] if self._set_positions else []
        for p, j in enumerate(self._keep_c):
            value = _category(b[j], j in self._set_columns)
            if value is None:
                raise ValueError("query has missing categorical features")
            if p in self._set_positions:
                encoded = self._encoders[p].encode_query(value)
                out_c.append(encoded.code)
                out_sets[p] = encoded.members
            else:
                out_c.append(self._encoders[p].encode_query(value))
        return out_n, out_c, out_sets
