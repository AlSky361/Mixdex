"""Validate catalog inputs and normalize the source representation."""

from mixdex_encoding import category_value as _category
from mixdex_preprocessing import feature_weights, numeric_value, resolve_numeric_types, set_columns


def checked_ids(values):
    result = tuple(values)
    if any(type(i) is not int or not -(2**63) <= i < 2**63 for i in result):
        raise ValueError("IDs must be signed 64-bit integers")
    return result


def prepare_source(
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
    record_schema=None,
):
    """Validate input and retain canonical labels until the stored JSON copy is made."""
    ids = checked_ids(ids)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate external ID")
    if type(leaf_size) is not int or leaf_size < 1:
        raise ValueError("leaf_size must be positive")
    if not isinstance(version, str):
        raise ValueError("version must be a string")
    if type(impute) is not bool:
        raise ValueError("impute must be boolean")
    n = len(ids)
    num = [[] for _ in ids] if numeric is None else [list(r) for r in numeric]
    cat = [[] for _ in ids] if categorical is None else [list(r) for r in categorical]
    if len(num) != n or len(cat) != n:
        raise ValueError("one row per ID is required")
    nn = len(num[0]) if n else len(numeric_names or [])
    nc = len(cat[0]) if n else len(categorical_names or [])
    if any(len(r) != nn for r in num) or any(len(r) != nc for r in cat):
        raise ValueError("ragged feature matrix")
    names_n = (
        list(numeric_names) if numeric_names is not None else [f"numeric_{i}" for i in range(nn)]
    )
    names_c = (
        list(categorical_names)
        if categorical_names is not None
        else [f"categorical_{i}" for i in range(nc)]
    )
    names = names_n + names_c
    if (
        len(names_n) != nn
        or len(names_c) != nc
        or any(not isinstance(x, str) for x in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("feature names must be unique strings matching the schema")
    if not nn + nc:
        raise ValueError("at least one source feature is required")
    w = list(feature_weights(weights, nn + nc))
    types = resolve_numeric_types(numeric_types, nn)
    # Normalize nonfinite source numbers to missing; persist missing as JSON null.
    num = [[numeric_value(v) for v in row] for row in num]
    columns = set_columns(categorical_set_columns, nc)
    cat = [[_category(v, j in columns) for j, v in enumerate(row)] for row in cat]
    source = dict(
        ids=list(ids),
        numeric=num,
        categorical=cat,
        numeric_names=names_n,
        categorical_names=names_c,
        weights=w,
        version=version,
        leaf_size=leaf_size,
    )
    extended = impute or numeric_types is not None
    if columns or extended:
        source["categorical_set_columns"] = list(columns)
    if extended:
        source.update(numeric_types=[t.name for t in types], impute=impute)
    if record_schema is not None:
        source["record_schema"] = record_schema.state()
    return source, types
