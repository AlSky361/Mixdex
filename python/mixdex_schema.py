"""Specs that map named record fields to Mixdex coordinates."""
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from numbers import Integral

from mixdex import _cyclic_labels, _ordinal_labels
from mixdex_preprocessing import feature_weights, resolve_numeric_types


@dataclass(frozen=True, slots=True)
class _Coordinate:
    numeric_type: str | None = None
    is_set: bool = False
    keep_constant: bool = False


_NUMERIC = 0
_CATEGORICAL = 1


class _Feature:
    numeric_type = None
    width = 1
    is_set = False
    keep_constants = False

    @staticmethod
    def encode(value):
        return (value,)

    def coordinates(self):
        return (_Coordinate(self.numeric_type, self.is_set, self.keep_constants),) * self.width

    def coordinate_weight(self, weight, part):
        return weight / self.width


@dataclass(frozen=True)
class Numeric(_Feature):
    """Uses the fitted numeric scale and absolute difference."""

    kind = "numeric"
    numeric_type: str = "Continuous"

    def __post_init__(self):
        resolved, = resolve_numeric_types([self.numeric_type], 1)
        object.__setattr__(self, "numeric_type", resolved.name)


@dataclass(frozen=True)
class Category(_Feature):
    """Uses equality of string labels."""

    kind = "category"


@dataclass(frozen=True)
class CategorySet(_Feature):
    """Uses Jaccard distance on sets of labels."""

    kind = "category_set"
    is_set = True


@dataclass(frozen=True)
class Cyclic(_Feature):
    """Uses normalized shortest-arc distance on an even integer cycle."""

    kind = "cyclic"
    keep_constants = True
    period: int = 24

    def __post_init__(self):
        if type(self.period) is not int or self.period < 2 or self.period % 2:
            raise ValueError("cyclic period must be an even integer of at least 2")
        if self.width > (1 << 31) - 1:
            raise ValueError("cyclic period exceeds the feature limit")

    @property
    def width(self):
        return self.period // 2

    def encode(self, value):
        if value is None:
            return (None,) * self.width
        if not isinstance(value, Integral) or isinstance(value, bool) or not 0 <= value < self.period:
            raise ValueError(f"cyclic values must be integers in [0, {self.period})")
        return tuple(_cyclic_labels(int(value), self.width))


def _ordinal_label(value):
    return isinstance(value, str) or (isinstance(value, Integral) and not isinstance(value, bool))


@dataclass(frozen=True)
class Ordinal(_Feature):
    """Uses normalized differences along an explicitly ordered scale."""

    kind = "ordinal"
    keep_constants = True
    levels: tuple[str | int, ...]
    gaps: tuple[float, ...] | None = None

    def __post_init__(self):
        if not isinstance(self.levels, (list, tuple)) or len(self.levels) < 2:
            raise ValueError("ordinal levels must be a list or tuple of at least two labels")
        if any(not _ordinal_label(level) for level in self.levels):
            raise ValueError("ordinal levels must be strings or integers")
        levels = tuple(level if isinstance(level, str) else int(level) for level in self.levels)
        if len(set(levels)) != len(levels):
            raise ValueError("ordinal levels must be distinct")
        object.__setattr__(self, "levels", levels)

        if self.gaps is not None and not isinstance(self.gaps, (list, tuple)):
            raise ValueError("ordinal gaps must be a list or tuple")
        try:
            gaps = feature_weights(self.gaps, self.width)
        except (OverflowError, ValueError) as error:
            raise ValueError("ordinal gaps require one positive finite step per adjacent pair") from error
        if 0.0 in gaps:
            raise ValueError("ordinal gaps must be positive")
        total = sum(gaps)
        fractions = tuple(gap / total for gap in gaps)
        if 0.0 in fractions:
            raise ValueError("normalized ordinal gap underflows")
        object.__setattr__(self, "gaps", gaps)
        object.__setattr__(self, "_fractions", fractions)

    @property
    def width(self):
        return len(self.levels) - 1

    def encode(self, value):
        if value is None:
            return (None,) * self.width
        if not _ordinal_label(value):
            raise ValueError("ordinal values must be strings or integers")
        try:
            rank = self.levels.index(value)
        except ValueError as error:
            raise ValueError(f"value {value!r} is not a declared ordinal level") from error
        return tuple(_ordinal_labels(rank, self.width))

    def coordinate_weight(self, weight, part):
        return weight * self._fractions[part]


_FEATURE_TYPES = {
    feature.kind: feature for feature in (Numeric, Category, CategorySet, Cyclic, Ordinal)
}


@dataclass(frozen=True, slots=True)
class _FieldRoute:
    name: str
    encode: Callable
    width: int
    block: int | None
    numeric_parts: tuple[int, ...]
    categorical_parts: tuple[int, ...]


class _RecordSchema:
    """Compiles ordered field specs to numeric and categorical blocks."""

    def __init__(self, schema):
        if not isinstance(schema, Mapping) or not schema:
            raise ValueError("schema must map field names to feature specs")
        if any(not isinstance(name, str) or not name for name in schema):
            raise ValueError("feature names must be nonempty strings")
        supported_types = set(_FEATURE_TYPES.values())
        if any(type(spec) not in supported_types for spec in schema.values()):
            raise ValueError("unsupported feature spec")

        self.fields = tuple(schema.items())
        routes = []
        columns = ([], [])
        for name, spec in self.fields:
            parts = ([], [])
            coordinates = spec.coordinates()
            if not coordinates or len(coordinates) != spec.width:
                raise ValueError(f"field {name!r} has an invalid coordinate layout")
            for part, coordinate in enumerate(coordinates):
                block = _NUMERIC if coordinate.numeric_type is not None else _CATEGORICAL
                if block == _NUMERIC and (coordinate.is_set or coordinate.keep_constant):
                    raise ValueError(f"field {name!r} uses categorical options on a numeric coordinate")
                columns[block].append((name, spec, part, coordinate))
                parts[block].append(part)
            if not parts[_CATEGORICAL]:
                block = _NUMERIC
            elif not parts[_NUMERIC]:
                block = _CATEGORICAL
            else:
                block = None
            routes.append(_FieldRoute(name, spec.encode, len(coordinates), block,
                                      tuple(parts[_NUMERIC]), tuple(parts[_CATEGORICAL])))

        self._routes = tuple(routes)
        self.numeric, self.categorical = map(tuple, columns)
        self.constant_columns = frozenset(
            j for j, (_, _, _, coordinate) in enumerate(self.categorical) if coordinate.keep_constant
        )

    def encode(self, record):
        if not isinstance(record, Mapping):
            raise ValueError("records must map field names to values")
        blocks = ([], [])
        for route in self._routes:
            if route.name not in record:
                raise ValueError(f"record is missing field {route.name!r}")
            values = route.encode(record[route.name])
            if len(values) != route.width:
                raise ValueError(f"encoded field {route.name!r} must have {route.width} coordinates")
            if route.block is not None:
                blocks[route.block].extend(values)
            else:
                blocks[_NUMERIC].extend(values[part] for part in route.numeric_parts)
                blocks[_CATEGORICAL].extend(values[part] for part in route.categorical_parts)
        return blocks

    def layout(self):
        return dict(
            numeric_names=[f"{name}[{part}]" for name, _, part, _ in self.numeric],
            categorical_names=[f"{name}[{part}]" for name, _, part, _ in self.categorical],
            numeric_types=[coordinate.numeric_type for _, _, _, coordinate in self.numeric],
            categorical_set_columns=[
                j for j, (_, _, _, coordinate) in enumerate(self.categorical) if coordinate.is_set
            ],
        )

    def coordinate_weights(self, weights):
        weights = {} if weights is None else weights
        names = [name for name, _ in self.fields]
        if not isinstance(weights, Mapping) or weights.keys() - set(names):
            raise ValueError("weights must map schema field names to numbers")
        logical_weights = feature_weights([weights.get(name, 1.0) for name in names], len(names))
        logical = dict(zip(names, logical_weights))
        result = []
        for name, spec, part, _ in (*self.numeric, *self.categorical):
            weight = spec.coordinate_weight(logical[name], part)
            if logical[name] > 0 and weight == 0:
                raise ValueError(f"coordinate weight for {name!r} underflows")
            result.append(weight)
        return result

    def state(self):
        return [dict(name=name, kind=spec.kind, **asdict(spec)) for name, spec in self.fields]

    @classmethod
    def from_state(cls, state):
        if not isinstance(state, list):
            raise ValueError("invalid record schema")
        specs = {}
        for item in state:
            if not isinstance(item, dict):
                raise ValueError("invalid record feature")
            args = dict(item)
            name, kind = args.pop("name", None), args.pop("kind", None)
            if not isinstance(name, str) or name in specs or not isinstance(kind, str):
                raise ValueError("invalid record feature")
            factory = _FEATURE_TYPES.get(kind)
            if factory is None:
                raise ValueError(f"unsupported record feature kind {kind!r}")
            try:
                specs[name] = factory(**args)
            except TypeError as error:
                raise ValueError(f"invalid parameters for record feature {name!r}") from error
        return cls(specs)
