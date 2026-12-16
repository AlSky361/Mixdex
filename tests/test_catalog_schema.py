"""Check the geometry and lifecycle of schema-based catalog snapshots."""
from dataclasses import dataclass
from itertools import accumulate
import json
from pathlib import Path

import pytest

import mixdex

from mixdex_catalog import CatalogSnapshot, SnapshotStore
from helpers import rehash_snapshot
from mixdex_schema import (
    Category, CategorySet, Cyclic, Numeric, Ordinal, _Coordinate, _FEATURE_TYPES, _Feature,
)


def cyclic_steps(a, b, period):
    difference = abs(a - b)
    return min(difference, period - difference)


@pytest.mark.parametrize("period", [2, 8, 24])
def test_cycle_matches_every_pair(period):
    hours = range(period)
    catalog = CatalogSnapshot.from_records(
        hours, ({"hour": hour} for hour in hours),
        schema={"hour": Cyclic(period)}, leaf_size=1,
    )
    for query in hours:
        items = catalog.search_record({"hour": query}, k=period)["items"]
        expected = sorted(hours, key=lambda hour: (cyclic_steps(query, hour, period), hour))
        assert [hour for hour, _ in items] == expected
        assert [distance for _, distance in items] == pytest.approx(
            [cyclic_steps(query, hour, period) / (period // 2) for hour in expected]
        )


def test_narrow_cycle_keeps_query_distances_through_snapshot_lifecycle(tmp_path):
    catalog = CatalogSnapshot.from_records(
        [8, 9, 10, 11], [{"hour": hour} for hour in [8, 9, 10, 10]],
        schema={"hour": Cyclic()}, leaf_size=1,
    )
    query = {"hour": 23}
    expected = [(8, 9 / 12), (9, 10 / 12), (10, 11 / 12), (11, 11 / 12)]
    assert catalog.stats()["indexed_points"] == 3
    assert catalog.report()["dropped_features"] == []
    assert catalog.search_by_id(8, k=1)["items"] == [(9, pytest.approx(1 / 12))]
    catalog.remove([10])
    del expected[2]
    path = tmp_path / "hours.json"
    catalog.save(path)
    restored = CatalogSnapshot.load(path)
    for variant in (catalog, restored, restored.rebuild(compact=True)):
        items = SnapshotStore(variant).search_record(query)["items"]
        assert [i for i, _ in items] == [i for i, _ in expected]
        assert [d for _, d in items] == pytest.approx([d for _, d in expected])
    copy_path = tmp_path / "restored.json"
    restored.save(copy_path)
    assert copy_path.read_bytes() == path.read_bytes()


def test_single_observed_hour_keeps_the_whole_cycle():
    view = CatalogSnapshot.from_records([1, 2], [{"hour": 3}, {"hour": 3}],
                                        schema={"hour": Cyclic()})
    assert view.stats()["indexed_points"] == 1
    assert view.search_record({"hour": 15})["items"] == [(1, 1.0), (2, 1.0)]


def test_weights_belong_to_input_features_and_keep_the_existing_metrics():
    rows = [
        {"hour": 23, "visits": 0, "day": "workday", "genres": {"comedy"}},
        {"hour": 1, "visits": 2, "day": "holiday", "genres": {"comedy", "drama"}},
        {"hour": 6, "visits": 4, "day": "holiday", "genres": set()},
    ]
    catalog = CatalogSnapshot.from_records(
        [101, 102, 103], rows,
        schema={"hour": Cyclic(), "visits": Numeric("Discrete"), "day": Category(),
                "genres": CategorySet()},
        weights={"hour": 3, "visits": 2, "day": 0.5}, leaf_size=1,
    )
    query = {"hour": 0, "visits": 1, "day": "holiday", "genres": {"drama"}}
    transform = catalog.report()["transform"]
    assert sum(transform["weights"]) == pytest.approx(6.5)
    scale, = transform["scales"]

    def distance(row):
        jaccard = 1 - len(query["genres"] & row["genres"]) / len(query["genres"] | row["genres"])
        return (3 * cyclic_steps(query["hour"], row["hour"], 24) / 12
                + 2 * abs(query["visits"] - row["visits"]) / scale
                + 0.5 * (query["day"] != row["day"]) + jaccard) / 6.5

    expected = sorted(zip([101, 102, 103], map(distance, rows)), key=lambda pair: pair[1])
    items = catalog.search_record(query)["items"]
    assert [i for i, _ in items] == [i for i, _ in expected]
    assert [d for _, d in items] == pytest.approx([d for _, d in expected])


def test_missing_values_and_zero_weight_follow_catalog_rules():
    rows = [{"hour": 1, "tag": "a"}, {"hour": None, "tag": "b"}]
    schema = {"hour": Cyclic(), "tag": Category()}
    catalog = CatalogSnapshot.from_records([1, 2], rows, schema=schema)
    assert catalog.report()["excluded"] == {2: "missing_features"}
    with pytest.raises(ValueError, match="missing categorical"):
        catalog.search_record({"hour": None, "tag": "b"})

    catalog = CatalogSnapshot.from_records([1, 2], rows, schema=schema, weights={"hour": 0})
    assert catalog.search_record({"hour": None, "tag": "b"}, k=1)["items"] == [(2, 0.0)]
    with pytest.raises(ValueError, match="missing field"):
        catalog.search_record({"tag": "b"})


@pytest.mark.parametrize("value", [-1, 24, 1.0, True])
def test_invalid_cycle_values_are_rejected(value):
    with pytest.raises(ValueError, match="cyclic values"):
        CatalogSnapshot.from_records([1], [{"hour": value}], schema={"hour": Cyclic()})


def test_invalid_schema_options_are_rejected():
    with pytest.raises(ValueError, match="even integer"):
        Cyclic(7)
    with pytest.raises(ValueError, match="schema field names"):
        CatalogSnapshot.from_records([1], [{"hour": 1}], schema={"hour": Cyclic()},
                                     weights={"unknown": 2})


@pytest.mark.parametrize(("schema", "match"), [
    ({}, "schema must map"),
    ({"": Cyclic()}, "nonempty strings"),
    ({"hour": object()}, "unsupported feature spec"),
])
def test_bad_schema_definitions(schema, match):
    with pytest.raises(ValueError, match=match):
        CatalogSnapshot.from_records([], [], schema=schema)


def test_records_must_be_named():
    with pytest.raises(ValueError, match="records must map"):
        CatalogSnapshot.from_records([1], [[0]], schema={"hour": Cyclic()})


def test_positive_weight_must_survive_block_expansion():
    with pytest.raises(ValueError, match="coordinate weight for 'hour' underflows"):
        CatalogSnapshot.from_records(
            [1], [{"hour": 0, "tag": "a"}],
            schema={"hour": Cyclic(), "tag": Category()}, weights={"hour": 5e-324},
        )


def test_record_search_requires_a_record_schema():
    catalog = CatalogSnapshot.build([1], [[1]])
    with pytest.raises(ValueError, match="requires a record schema"):
        catalog.search_record({"hour": 0})


@pytest.mark.parametrize(("path_parts", "value", "match"), [
    (("extra",), 1, "invalid snapshot payload"),
    (("source", "record_schema"), {}, "invalid record schema"),
    (("source", "record_schema"), [None], "invalid record feature"),
    (("source", "record_schema", 0, "name"), None, "invalid record feature"),
    (("source", "record_schema", 0, "kind"), "unknown", "unsupported record feature"),
    (("source", "record_schema", 0, "extra"), 1, "invalid parameters"),
    (("source", "record_schema", 0, "period"), 8, "does not match the stored columns"),
])
def test_load_rejects_invalid_record_metadata(tmp_path, path_parts, value, match):
    path = tmp_path / "records.json"
    CatalogSnapshot.from_records([1], [{"hour": 0}], schema={"hour": Cyclic()}).save(path)
    envelope = json.loads(path.read_text())
    payload = envelope["payload"]
    target = payload
    for part in path_parts[:-1]:
        target = target[part]
    target[path_parts[-1]] = value
    rehash_snapshot(envelope)
    path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match=match):
        CatalogSnapshot.load(path)


@pytest.mark.parametrize(("levels", "gaps"), [
    ((1, 2, 3, 4), None),
    (("0+", "6+", "12+", "16+", "18+"), (6, 6, 4, 2)),
])
def test_ordinal_distances_match_cumulative_positions(levels, gaps):
    ids = list(range(len(levels)))
    catalog = CatalogSnapshot.from_records(
        ids, [{"level": level} for level in levels],
        schema={"level": Ordinal(levels, gaps)}, leaf_size=1,
    )
    positions = list(accumulate(gaps or (1,) * (len(levels) - 1), initial=0))
    total = positions[-1]
    for i, level in enumerate(levels):
        distances = dict(catalog.search_record({"level": level}, k=len(levels))["items"])
        assert [distances[j] for j in ids] == pytest.approx(
            [abs(positions[i] - position) / total for position in positions]
        )


def test_ordinal_keeps_unseen_levels_and_the_original_feature_weight(tmp_path):
    catalog = CatalogSnapshot.from_records(
        [1, 2], [{"stage": "low", "group": "a"}, {"stage": "medium", "group": "b"}],
        schema={"stage": Ordinal(["low", "medium", "high"], [1, 3]), "group": Category()},
        weights={"stage": 2},
        leaf_size=1,
    )
    path = tmp_path / "ordinal.json"
    catalog.save(path)
    restored = CatalogSnapshot.load(path)
    query = {"stage": "high", "group": "b"}
    items = restored.search_record(query)["items"]
    assert [ident for ident, _ in items] == [2, 1]
    assert [distance for _, distance in items] == pytest.approx([0.5, 1.0])


@pytest.mark.parametrize(("levels", "gaps", "match"), [
    (["only"], None, "at least two labels"),
    ("low", None, "at least two labels"),
    ([False, True], None, "strings or integers"),
    (["low", "low"], None, "must be distinct"),
    (["low", "high"], 2, "gaps must be a list or tuple"),
    (["low", "high"], [float("inf")], "positive finite step"),
    (["low", "medium", "high"], [1, 0], "gaps must be positive"),
    (["low", "medium", "high"], [5e-324, 1e308], "normalized ordinal gap underflows"),
])
def test_invalid_ordinal_spec(levels, gaps, match):
    with pytest.raises(ValueError, match=match):
        Ordinal(levels, gaps)


def test_absent_and_unknown_ordinal_values_are_distinct():
    catalog = CatalogSnapshot.from_records(
        [1, 2], [{"stage": "low"}, {"stage": None}],
        schema={"stage": Ordinal(["low", "high"])},
    )
    assert catalog.report()["excluded"] == {2: "missing_features"}
    with pytest.raises(ValueError, match="not a declared ordinal level"):
        catalog.search_record({"stage": "unknown"})
    with pytest.raises(ValueError, match="strings or integers"):
        catalog.search_record({"stage": True})


@dataclass(frozen=True)
class Composite(_Feature):
    kind = "test_composite"
    width = 3

    @staticmethod
    def coordinates():
        return (_Coordinate(is_set=True), _Coordinate(numeric_type="Discrete"), _Coordinate())

    @staticmethod
    def encode(value):
        return tuple(value)


def split_mixed_field(record):
    members, length, label = record["mixed"]
    return {"tag": record["tag"], "members": members, "length": length,
            "label": label, "extra": record["extra"]}


def test_registered_field_can_emit_mixed_coordinates(monkeypatch, tmp_path):
    monkeypatch.setitem(_FEATURE_TYPES, Composite.kind, Composite)
    specs = {"tag": Category(), "mixed": Composite(), "extra": Numeric("Discrete")}
    columns = {
        "tag": Category(),
        "members": CategorySet(),
        "length": Numeric("Discrete"),
        "label": Category(),
        "extra": Numeric("Discrete"),
    }
    records = [
        {"tag": "a", "mixed": (["x"], 10, "t"), "extra": 7},
        {"tag": "b", "mixed": ([], 15, "s"), "extra": 9},
        {"tag": "b", "mixed": (["x", "y"], 20, "s"), "extra": 12},
    ]
    query = {"tag": "b", "mixed": (["x", "new"], 14, "s"), "extra": 8}


    ids = [1, 2, 3]
    catalog = CatalogSnapshot.from_records(ids, records, schema=specs, weights={"mixed": 6})
    reference = CatalogSnapshot.from_records(
        ids, map(split_mixed_field, records), schema=columns, weights={"members": 2, "length": 2, "label": 2},
    )
    expected = reference.search_record(split_mixed_field(query), k=3)
    result = catalog.search_record(query, k=3)
    assert result["items"] == expected["items"]

    path = tmp_path / "mixed.json"
    catalog.save(path)
    assert CatalogSnapshot.load(path).search_record(query, k=3) == result
    with pytest.raises(ValueError, match="encoded field 'mixed' must have 3 coordinates"):
        catalog.search_record({**query, "mixed": ([], 14)})


@pytest.mark.parametrize(("coordinates", "message"), [
    ((), "invalid coordinate layout"),
    ((_Coordinate(),), "invalid coordinate layout"),
    ((_Coordinate(numeric_type="Discrete", is_set=True), _Coordinate()), "categorical options"),
    ((_Coordinate(numeric_type="Discrete", keep_constant=True), _Coordinate()), "categorical options"),
])
def test_registered_field_layout_is_validated(monkeypatch, coordinates, message):
    @dataclass(frozen=True)
    class Invalid(_Feature):
        kind = "test_invalid"
        width = 2

        @staticmethod
        def coordinates():
            return coordinates

    monkeypatch.setitem(_FEATURE_TYPES, Invalid.kind, Invalid)
    with pytest.raises(ValueError, match=message):
        CatalogSnapshot.from_records([1], [{"field": 1}], schema={"field": Invalid()})

def test_shared_record_distances():
    """Compare the catalog with the same weighted distances as PreparedRecords."""
    schema = {"hour": Cyclic(8), "genre": Category(), "rank": Ordinal(("low", "mid", "high"), (1, 3)),
              "tags": CategorySet(), "number": Numeric()}
    records = [
        {"hour": 7, "genre": "a", "rank": "low", "tags": ["x"], "number": 0},
        {"hour": 1, "genre": "b", "rank": "high", "tags": [], "number": 8},
        {"hour": 3, "genre": "b", "rank": "high", "tags": ["x", "y"], "number": 20},
    ]
    snapshot = CatalogSnapshot.from_records(
        range(3), records, schema=schema, weights={"hour": 2, "rank": 2, "tags": 3}, leaf_size=1,
    )
    fixture = Path(__file__).parent / "fixtures" / "record_distances.tsv"
    rows = fixture.read_text(encoding="utf-8").splitlines()[1:]
    assert rows
    for line in rows:
        hour, rank, number, *expected = line.split()
        query = {"hour": int(hour), "rank": rank, "number": float(number),
                 "genre": "a", "tags": ["new", "x", "x"]}
        actual = dict(snapshot.search_record(query, k=3)["items"])
        assert set(actual) == set(range(3))
        assert [actual[i] for i in range(3)] == pytest.approx(list(map(float, expected)), abs=1e-14)


def test_cyclic_width_must_fit_the_native_index():
    with pytest.raises(ValueError, match="feature limit"):
        Cyclic(1 << 32)


@pytest.mark.parametrize("position,half", [(0, 0), (-1, 1), (2, 1)])
def test_invalid_cyclic_cut(position, half):
    with pytest.raises(ValueError, match="invalid cyclic"):
        mixdex._cyclic_labels(position, half)


@pytest.mark.parametrize("rank,width", [(0, 0), (-1, 1), (2, 1)])
def test_invalid_ordinal_cut(rank, width):
    with pytest.raises(ValueError, match="invalid ordinal"):
        mixdex._ordinal_labels(rank, width)
