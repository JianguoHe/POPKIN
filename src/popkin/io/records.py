"""Column operations on structured NumPy arrays."""

import numpy as np


def merge_structured_data(arrays):
    """Fast merge of multiple structured arrays

    Args:
        arrays: List of structured arrays, e.g., [structured_array_1, structured_array_2, ...]

    Returns:
        Merged structured array
    """
    if not arrays:
        raise ValueError("merge_structured_data requires at least one array")

    n = len(arrays[0])
    if any(len(arr) != n for arr in arrays):
        raise ValueError("all arrays must have the same length")

    new_dtype = []
    seen = set()

    for arr in arrays:
        for name in arr.dtype.names:
            if name in seen:
                raise ValueError(f"duplicate field name: {name}")
            seen.add(name)

            field_dtype = arr.dtype.fields[name][0]
            if field_dtype.shape:
                new_dtype.append((name, field_dtype.base, field_dtype.shape))
            else:
                new_dtype.append((name, field_dtype))

    result = np.empty(n, dtype=new_dtype)

    for arr in arrays:
        for name in arr.dtype.names:
            result[name] = arr[name]

    return result


def select_structured_data(arr, cols, mask=None):
    """Select fields from a structured array, optionally filtering rows by mask."""
    dtype = [(col, arr.dtype[col]) for col in cols]

    if mask is None:
        out = np.empty(len(arr), dtype=dtype)
        for col in cols:
            out[col] = arr[col]
        return out

    idx = np.flatnonzero(mask)
    out = np.empty(len(idx), dtype=dtype)

    for col in cols:
        np.take(arr[col], idx, axis=0, out=out[col])

    return out
