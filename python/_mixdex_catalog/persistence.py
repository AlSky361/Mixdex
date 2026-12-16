"""Read and write the versioned snapshot envelope."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

_FORMAT = "mixdex.catalog.v1"
_SET_FORMAT = "mixdex.catalog.v2"
_PREPROCESS_FORMAT = "mixdex.catalog.v3"
_RECORD_FORMAT = "mixdex.catalog.v4"


def _json(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def json_copy(value):
    return json.loads(_json(value))


def checksum(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def write_snapshot(path, source, parameters, inactive):
    if "record_schema" in source:
        format_ = _RECORD_FORMAT
    elif "numeric_types" in source:
        format_ = _PREPROCESS_FORMAT
    elif source.get("categorical_set_columns"):
        format_ = _SET_FORMAT
    else:
        format_ = _FORMAT
    payload = dict(format=format_, source=source, transform=parameters, inactive=sorted(inactive))
    envelope = dict(payload=payload, sha256=checksum(payload))
    path = Path(path)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as f:
            temp = f.name
            f.write(_json(envelope))
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        temp = None
    finally:
        if temp is not None:
            os.unlink(temp)


def _unique_pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(_):
    raise ValueError("nonfinite JSON")


def read_snapshot(path):
    with open(path, encoding="utf-8") as file:
        envelope = json.load(file, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    if not isinstance(envelope, dict) or set(envelope) != {"payload", "sha256"}:
        raise ValueError("invalid snapshot envelope")
    payload = envelope["payload"]
    if checksum(payload) != envelope["sha256"]:
        raise ValueError("snapshot checksum mismatch")
    formats = (_FORMAT, _SET_FORMAT, _PREPROCESS_FORMAT, _RECORD_FORMAT)
    if not isinstance(payload, dict) or set(payload) != {
        "format",
        "source",
        "transform",
        "inactive",
    }:
        raise ValueError("invalid snapshot payload")
    if payload["format"] not in formats:
        raise ValueError("unsupported snapshot format")
    source = payload["source"]
    expected = {
        "ids",
        "numeric",
        "categorical",
        "numeric_names",
        "categorical_names",
        "weights",
        "version",
        "leaf_size",
    }
    if payload["format"] in (_SET_FORMAT, _PREPROCESS_FORMAT, _RECORD_FORMAT):
        expected.add("categorical_set_columns")
    if payload["format"] in (_PREPROCESS_FORMAT, _RECORD_FORMAT):
        expected.update(("numeric_types", "impute"))
    if payload["format"] == _RECORD_FORMAT:
        expected.add("record_schema")
    if not isinstance(source, dict) or set(source) != expected:
        raise ValueError("invalid snapshot source")
    return payload
