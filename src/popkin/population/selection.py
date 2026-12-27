"""Source selection on labelled stellar and binary evolution tracks."""

import ast
import builtins
from functools import lru_cache

import numpy as np

from popkin.tracks import type_mapping


@lru_cache(maxsize=128)
def _filter_code(condition):
    tree = ast.parse(condition.strip(), mode="eval")
    names = frozenset(node.id for node in ast.walk(tree) if isinstance(node, ast.Name))
    return compile(tree, "<target>", "eval"), names


def check_condition(label, condition, sample):
    """Check columns and common vector filters without calling user functions."""

    if condition is None or (isinstance(condition, str) and not condition):
        return
    if not isinstance(condition, str):
        raise ValueError(f"{label} must be a filter expression string")
    try:
        tree = ast.parse(condition.strip(), mode="eval")
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        unknown = names.difference(sample.dtype.names, vars(builtins))
        if "type" in names and "type" not in sample.dtype.names:
            unknown.add("type")
        if unknown:
            raise ValueError(f"unknown track columns {sorted(unknown)}")
        # Do not invoke user functions or evaluate attributes during preflight.
        if not any(isinstance(n, (ast.Call, ast.Attribute, ast.Subscript, ast.Lambda, ast.comprehension))
                   for n in ast.walk(tree)):
            with np.errstate(all="ignore"):
                search_star(sample, condition)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Compare) or len(node.ops) != 1:
                continue
            field, value = node.left, node.comparators[0]
            if not isinstance(field, ast.Name) or not isinstance(value, ast.Constant):
                continue
            if field.id in ("type", "type1", "type2") and value.value not in type_mapping:
                raise ValueError(f"unknown stellar type {value.value!r}")
            if field.id == "state" and value.value not in ("detached", "semidetached", "contact", "disrupted"):
                raise ValueError(f"unknown binary state {value.value!r}")
    except (SyntaxError, TypeError, ValueError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"{label} invalid filter {condition!r}: {exc}") from exc


def search_star(data, condition=None, required_events=None):
    """A condition selects rows. An event list requires any listed event on the track."""
    if required_events and not np.isin(data["event"], required_events).any():
        return np.zeros(len(data), dtype=bool)
    if not condition:
        return np.ones(len(data), dtype=bool)

    code, names = _filter_code(condition)
    # Load only the columns used by this filter. Avoid constructing every
    # column view for each role and target on a wide track.
    fields = data.dtype.fields
    namespace = {name: data[name] for name in names if name in fields}
    mask = eval(code, namespace)
    if not isinstance(mask, np.ndarray) or mask.shape != (len(data),):
        raise ValueError("condition must return one boolean per track row")
    if mask.dtype != bool:
        raise ValueError(f"condition must return boolean values, got {mask.dtype} for {condition!r}")
    return mask


def search_popsin_source(star_data, target, *, present=None):
    """An explicitly requested event remains eligible at its original time."""
    events = target.get("events")
    mask = search_star(star_data, target.get("star"), events)
    if present is None:
        return mask
    eligible = present | np.isin(star_data["event"], events) if events else present
    return mask & eligible


def search_popbin_source(star1_data, star2_data, binary_data, target, *, present=None):
    """Test both assignments of stellar conditions and events, retaining native column order."""
    events = target.get("events") or {}
    binary_events = events.get("binary")
    binary = search_star(binary_data, target.get("binary"), binary_events)
    if not binary.any():
        return binary

    first, second = target.get("star1"), target.get("star2")
    first_events, second_events = events.get("star1"), events.get("star2")
    eligible = present
    if present is not None and binary_events:
        eligible = present | np.isin(binary_data["event"], binary_events)
    if not (first or second or first_events or second_events):
        return binary if eligible is None else binary & eligible

    def assignment(primary, companion):
        mask = binary
        allowed = eligible
        for data, condition, required in ((primary, first, first_events), (companion, second, second_events)):
            if required:
                occurred = np.isin(data["event"], required)
                if not occurred.any():
                    return np.zeros(len(binary), dtype=bool)
                if allowed is not None:
                    allowed = allowed | occurred
            if condition:
                # A boolean column such as "bound" may be a view into the track.
                mask = mask & search_star(data, condition)
        return mask if allowed is None else mask & allowed

    return assignment(star1_data, star2_data) | assignment(star2_data, star1_data)
