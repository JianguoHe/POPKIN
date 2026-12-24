"""Field definitions shared by the config constructors and parameter reference."""

from copy import deepcopy
from dataclasses import MISSING, dataclass, field, fields
from functools import wraps
from math import isfinite
from numbers import Integral, Real
from operator import ge, gt, le, lt
from types import UnionType
from typing import NamedTuple, dataclass_transform, get_args, get_origin


class Choice(NamedTuple):
    """Meaning and optional literature identifier for an accepted option."""

    doc: str
    doi: str | None = None


def parameter(*, doc, default=MISSING, default_factory=MISSING, unit=None, choices=None,
              ge=None, gt=None, le=None, lt=None, example=MISSING, context=None,
              baseline=None, binary_only=False):
    """Declare one keyword. Mutable defaults are copied independently for each run."""
    if choices is not None:
        if not isinstance(choices, dict) or default not in choices:
            raise ValueError("Document each choice, including the default")
        if any(not isinstance(c, Choice) or not c.doc.strip() for c in choices.values()):
            raise ValueError("Every option needs a nonempty Choice description")
    metadata = dict(unit=unit, choices=choices or {}, ge=ge, gt=gt, le=le, lt=lt,
                    example=example, context=context, baseline=baseline, binary_only=binary_only)
    if default_factory is not MISSING:
        return field(default_factory=default_factory, doc=doc, metadata=metadata)
    if isinstance(default, (dict, list)):
        return field(default_factory=lambda: deepcopy(default), doc=doc, metadata=metadata)
    return field(default=default, doc=doc, metadata=metadata)


def _matches(value, annotation):
    origin = get_origin(annotation)
    if origin is UnionType:
        return any(_matches(value, t) for t in get_args(annotation))
    if annotation in (float, int):
        return not isinstance(value, bool) and isinstance(value, Real if annotation is float else Integral)
    if origin is tuple:
        types = get_args(annotation)
        if types and types[-1] is Ellipsis:
            return isinstance(value, tuple) and all(_matches(x, types[0]) for x in value)
        return (isinstance(value, tuple) and len(types) == len(value)
                and all(_matches(x, t) for x, t in zip(value, types)))
    if origin is list:
        return isinstance(value, list) and all(_matches(x, get_args(annotation)[0]) for x in value)
    if origin is dict:
        key_type, value_type = get_args(annotation)
        return isinstance(value, dict) and all(
            _matches(k, key_type) and _matches(v, value_type) for k, v in value.items()
        )
    return isinstance(value, origin or annotation)


def type_label(f):
    if get_origin(f.type):
        return str(f.type).replace("collections.abc.", "").replace("pathlib.", "")
    return f.type.__name__


_LIMITS = {">=": ge, ">": gt, "<=": le, "<": lt}


def limits(f):
    """Use the same inclusivity and text in validation errors and in help."""
    for key, symbol in (("ge", ">="), ("gt", ">"), ("le", "<="), ("lt", "<")):
        bound = f.metadata[key]
        if bound is not None:
            yield symbol, bound


def _validate(f, value, owner):
    label = f"{owner}.{f.name}"
    if not _matches(value, f.type):
        raise TypeError(f"{label} expects {type_label(f)}, got {value!r}")
    options = f.metadata["choices"]
    if options and isinstance(value, str) and value not in options:
        raise ValueError(f"{label} must be one of {tuple(options)!r}, got {value!r}")
    if value is None:
        return
    if isinstance(value, Real) and not isinstance(value, bool):
        if not isfinite(value):
            raise ValueError(f"{label} must be finite")
        for symbol, bound in limits(f):
            if not _LIMITS[symbol](value, bound):
                raise ValueError(f"{label} must be {symbol} {bound}, got {value!r}")
    if isinstance(value, tuple) and (not all(map(isfinite, value)) or value[0] >= value[1]):
        raise ValueError(f"{label} needs a finite increasing pair, got {value!r}")
    baseline = f.metadata["baseline"]
    if isinstance(value, dict) and baseline is not None:
        unknown = value.keys() - baseline.keys()
        if unknown:
            raise ValueError(f"{label} has unknown keys {unknown!r}. Available keys: {list(baseline)}")


@dataclass_transform(kw_only_default=True, frozen_default=True, field_specifiers=(parameter,))
def configuration(cls):
    """Keep a typed dataclass signature and explain misplaced keywords before running."""
    cls = dataclass(frozen=True, kw_only=True)(cls)
    init = cls.__init__
    accepted = {f.name for f in fields(cls)}

    @wraps(init)
    def checked(self, **kwargs):
        for key in kwargs:
            if key not in accepted:
                from .reference import keyword_error

                raise TypeError(keyword_error(cls, key, kwargs[key]))
        init(self, **kwargs)

    cls.__init__ = checked
    return cls


class Options:
    def __post_init__(self):
        for f in fields(self):
            _validate(f, getattr(self, f.name), type(self).__name__)
