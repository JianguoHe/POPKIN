"""Shared internal utilities for POPKIN drivers and model helpers."""

import os
import fcntl
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np
from numba import njit
from numba.experimental import jitclass
from scipy import integrate
from popkin.constants import type_mapping
from popkin.config.controls_default import (
    jit_enabled as _default_jit_enabled,
    metallicity_range_for_pop,
    population_evolution_Z_min,
    population_evolution_Z_max,
)


# ---------------------------------------------------------------------------
# JIT configuration helpers
# ---------------------------------------------------------------------------


def _load_jit_enabled():
    try:
        import inlist  # type: ignore
    except ModuleNotFoundError as e:
        if e.name != "inlist":
            raise
        return _default_jit_enabled

    return bool(getattr(inlist, "jit_enabled", _default_jit_enabled))


jit_enabled = _load_jit_enabled()

def conditional_njit(func):
    """Apply njit only when jit_enabled is true."""
    return njit(func) if jit_enabled else func


def conditional_jitclass(spec):
    """Apply jitclass only when jit_enabled is true."""
    def decorator(cls):
        return jitclass(spec)(cls) if jit_enabled else cls

    return decorator


# ---------------------------------------------------------------------------
# Evolution data conversion
# ---------------------------------------------------------------------------


def evolution_reached_endpoint(track):
    """Return whether the requested end time has a saved state."""
    times = track.data["time"]
    return bool(times.size and np.isclose(
        times[-1], track.max_evolution_time_myr, rtol=0., atol=1e-8,
    ))


def process_single_star_data(star):
    """Process single star evolution data

    Args:
        star: Single star instance

    Returns:
        Structured array
    """
    star_data = star.data

    # Build new dtype
    exclude_fields = {'event', 'type'}
    new_dtype_fields = []
    for name in star_data.dtype.names:
        if name not in exclude_fields:
            new_dtype_fields.append((name, star_data.dtype[name]))

    # Add new fields
    new_dtype_fields.extend([
        ('event', 'U16'),
        ('type', 'U8'),
    ])

    # Create result array
    result = np.zeros(len(star_data), dtype=new_dtype_fields)
    for name in star_data.dtype.names:
        if name not in exclude_fields:
            result[name] = star_data[name]

    # Process events
    events = star_data['event']
    mask_event = events != b'None'
    result['event'][mask_event] = events[mask_event].astype('U16')

    # Process type mapping
    result['type'] = type_mapping[star_data['type']]

    return result


def process_binary_star_data(binary, star1, star2):
    """Process binary star evolution data

    Args:
        binary: Binary instance
        star1: Primary star instance
        star2: Secondary star instance

    Returns:
        Structured array
    """
    binary_data = binary.data
    star1_data = star1.data
    star2_data = star2.data

    # Build new dtype
    exclude_fields = {'event', 'state', 'type1', 'type2'}
    new_dtype_fields = []

    for name in binary_data.dtype.names:
        if name not in exclude_fields:
            new_dtype_fields.append((name, binary_data.dtype[name]))

    # Add new fields
    new_dtype_fields.extend([
        ('v1_kick_x', 'f8'),
        ('v1_kick_y', 'f8'),
        ('v1_kick_z', 'f8'),
        ('v2_kick_x', 'f8'),
        ('v2_kick_y', 'f8'),
        ('v2_kick_z', 'f8'),
        ('event', 'U16'),
        ('state', 'U16'),
        ('type1', 'U8'),
        ('type2', 'U8'),
        ('bound', 'bool'),
    ])

    # Create result array
    result = np.zeros(len(binary_data), dtype=new_dtype_fields)
    for name in binary_data.dtype.names:
        if name not in exclude_fields:
            result[name] = binary_data[name]

    # Copy kick velocity vectors (v1_kick/v2_kick)
    result['v1_kick_x'] = star1_data['v_kick_x']
    result['v1_kick_y'] = star1_data['v_kick_y']
    result['v1_kick_z'] = star1_data['v_kick_z']

    result['v2_kick_x'] = star2_data['v_kick_x']
    result['v2_kick_y'] = star2_data['v_kick_y']
    result['v2_kick_z'] = star2_data['v_kick_z']

    # Process events
    events = binary_data['event']
    mask_event = events != b'None'
    result['event'][mask_event] = events[mask_event].astype('U16')

    # Process state
    result['bound'] = (result['ecc'] >= 0) & (result['ecc'] < 1)
    result['state'] = binary_data['state'].astype('U16')

    # Process type mapping
    result['type1'] = type_mapping[binary_data['type1']]
    result['type2'] = type_mapping[binary_data['type2']]

    return result


# ---------------------------------------------------------------------------
# Structured-array helpers
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# One-dimensional distribution sampling
# ---------------------------------------------------------------------------


def sample_1d_distribution(
        pdf,
        value_range,
        n,
        *,
        sample_space="linear",
        pdf_space="linear",
        normalization_range=None,
        seed=None,
        jitter=False,
):
    """Generate one-dimensional sampling points and probability weights.

    Parameters
    ----------
    pdf : callable
        Probability density function. It may be passed as a lambda.

        If pdf_space="linear", pdf(x) is the density with respect to dx.
        If pdf_space="ln", pdf(ln(x)) is the density with respect to dln(x).
        If pdf_space="log10", pdf(log10(x)) is the density with respect to
        dlog10(x). Coordinate conversions are handled internally.
    value_range : tuple
        Physical range (xmin, xmax) to sample.
    n : int
        Number of points.
    sample_space : {"linear", "ln", "log10"}
        Coordinate used to divide the sampling range into cells.
    pdf_space : {"linear", "ln", "log10"}
        Coordinate with respect to which pdf is defined, independent of
        sample_space. Both ranges must be positive when either space is
        logarithmic.
    normalization_range : tuple or None
        Full physical range used for normalization. If omitted, the sampled
        range is normalized locally and the returned weights sum to one.
        If supplied, the returned weights retain their probability relative
        to the full support range.
    seed : int, numpy.random.Generator, or None
        Random seed or shared generator used only when ``jitter=True``.
        An existing generator continues its sequence across calls.
    jitter : bool
        If True, draw one random point inside each cell. If False, use cell
        boundaries-inclusive grid points.

    Returns
    -------
    numpy.ndarray
        Two-column array containing [sample_point, probability_weight].
    """
    xmin, xmax = map(float, value_range)
    if not np.isfinite(xmin) or not np.isfinite(xmax) or xmin >= xmax:
        raise ValueError("value_range must contain finite bounds with xmin < xmax")
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")

    local_normalization = normalization_range is None
    if normalization_range is None:
        support_min, support_max = xmin, xmax
    else:
        support_min, support_max = map(float, normalization_range)
        if (not np.isfinite(support_min) or not np.isfinite(support_max)
                or support_min >= support_max):
            raise ValueError(
                "normalization_range must contain finite bounds with lower < upper"
            )
        if xmin < support_min or xmax > support_max:
            raise ValueError("value_range must lie inside normalization_range")

    transform = {
        "linear": lambda x: np.asarray(x, dtype=float),
        "ln": np.log,
        "log10": np.log10,
    }
    inverse = {
        "linear": lambda y: np.asarray(y, dtype=float),
        "ln": np.exp,
        "log10": lambda y: 10.0 ** y,
    }

    # Derivatives of the coordinate transforms and their inverses.
    dy_dx = {
        "linear": lambda x: 1.0,
        "ln": lambda x: 1.0 / x,
        "log10": lambda x: 1.0 / (x * np.log(10.0)),
    }
    dx_dy = {
        "linear": lambda y: 1.0,
        "ln": np.exp,
        "log10": lambda y: np.log(10.0) * 10.0 ** y,
    }

    if sample_space not in transform:
        raise ValueError("sample_space must be 'linear', 'ln', or 'log10'")
    if pdf_space not in transform:
        raise ValueError("pdf_space must be 'linear', 'ln', or 'log10'")

    if sample_space != "linear" and support_min <= 0:
        raise ValueError("logarithmic sample_space requires positive range values")
    if pdf_space != "linear" and support_min <= 0:
        raise ValueError("logarithmic pdf_space requires positive range values")

    y_min, y_max = transform[sample_space]([xmin, xmax])
    if jitter:
        y_edges = np.linspace(y_min, y_max, n + 1)
        rng = np.random.default_rng(seed)
        y_points = rng.uniform(y_edges[:-1], y_edges[1:])
    else:
        y_points = np.linspace(y_min, y_max, n)
        if n == 1:
            y_points[0] = 0.5 * (y_min + y_max)
            y_edges = np.array([y_min, y_max])
        else:
            y_edges = np.empty(n + 1)
            y_edges[0] = y_points[0]
            y_edges[-1] = y_points[-1]
            y_edges[1:-1] = 0.5 * (y_points[:-1] + y_points[1:])

    def integrand(y):
        # Recover the physical value x from the sampling coordinate y.
        x = float(inverse[sample_space](y))

        # Evaluate the density in the PDF's own coordinate u.
        pdf_coordinate = float(transform[pdf_space](x))

        raw_density = pdf(pdf_coordinate)
        pdf_density = np.asarray(raw_density)
        if pdf_density.ndim != 0:
            raise ValueError(
                "pdf must return a scalar when called by the integration routine"
            )
        pdf_density = float(pdf_density)

        # Step 1: Convert to density per unit x: p_x = p_u * du/dx.
        physical_density = pdf_density * float(dy_dx[pdf_space](x))

        # Step 2: Convert to density per unit y: p_y = p_x * dx/dy.
        sampling_density = physical_density * float(dx_dy[sample_space](y))

        if not np.isfinite(sampling_density) or sampling_density < 0:
            raise ValueError("pdf must return finite, non-negative values")
        return sampling_density

    weights = np.array([
        integrate.quad(integrand, y_edges[i], y_edges[i + 1])[0]
        for i in range(n)
    ])
    selected_mass = weights.sum()
    if selected_mass <= 0:
        raise ValueError("The integrated pdf is zero over value_range")

    if local_normalization:
        denominator = selected_mass
    else:
        support_y_min, support_y_max = transform[sample_space](
            [support_min, support_max]
        )
        denominator = integrate.quad(
            integrand, support_y_min, support_y_max
        )[0]
        if denominator <= 0:
            raise ValueError(
                "The integrated pdf is zero over normalization_range"
            )

    points = inverse[sample_space](y_points)
    return np.column_stack((points, weights / denominator))


# ---------------------------------------------------------------------------
# Target filtering
# ---------------------------------------------------------------------------


def search_star(
        data: np.ndarray,
        condition: str | None = None,
        required_events: list[str] | None = None
) -> np.ndarray:
    """
    Filter star data and return a boolean mask

    Parameters:
    -----------
    data : np.ndarray
        Star data
    condition : str | None
        Numerical filter condition, must return boolean values

        Supported operations:
        1. Comparison: <, >, <=, >=, ==, !=
        2. Logical: &, |, ~
        3. Direct boolean column: 'bound' or '~bound'

        Examples:
          - Comparison: "type == 'MS'"
          - Range: "(mass >= 5) & (mass <= 8)"
          - Boolean column: "bound" / "~bound"
          - Combination: "bound & (ecc >= 0.1)"
    required_events : List[str] | None
        Required event list, succeeds if any event exists in the data

    Returns:
    --------
    np.ndarray
        Boolean mask array, length equals len(data)
    """
    # Check if any required event exists
    if required_events and 'event' in data.dtype.names:
        if not np.any(np.isin(data['event'], required_events)):
            return np.zeros(len(data), dtype=bool)

    # Execute numerical filter
    if condition:
        namespace = {name: data[name] for name in data.dtype.names}
        mask = eval(condition, namespace)
        # Validate that condition returns boolean values
        if mask.dtype != bool:
            raise ValueError(
                f"condition must return boolean values, but got {mask.dtype}\n"
                f"  Your input: {condition}\n"
                f"  Hint: Please use comparison operators (<, >, <=, >=, ==, !=, &, |, ~)\n"
            )
    else:
        mask = np.ones(len(data), dtype=bool)

    return mask


def search_popsin_source(
        star_data: np.ndarray,
        target: dict,
) -> np.ndarray:
    """
    Search single population synthesis targets with filtering.

    Parameters:
    -----------
    star_data : np.ndarray
        Star dataset
    target : dict
                Configuration dictionary for the target source

    Returns:
    --------
    np.ndarray
        Boolean mask for the stars that satisfy the condition.
        Length equals len(star_data).
    """
    # Get filter condition
    star_condition = target.get('star')

    # Get event requirements
    star_events = target.get('events')

    # Search star
    mask = search_star(star_data, star_condition, star_events)

    return mask


def search_popbin_source(
        star1_data: np.ndarray,
        star2_data: np.ndarray,
        binary_data: np.ndarray,
        target: dict,
) -> np.ndarray:
    """
    Search binary population synthesis targets with automatic role matching.

    Parameters:
    -----------
    star1_data : np.ndarray
        Primary star dataset
    star2_data : np.ndarray
        Secondary star dataset
    binary_data : np.ndarray
        Binary system dataset
    target : dict
        Configuration dictionary for the target source

    Returns:
    --------
    np.ndarray
        Boolean mask for the binary systems that satisfy either combination.
        Length equals len(binary_data).
    """
    # Get filter conditions
    star1_condition = target.get('star1')
    star2_condition = target.get('star2')
    binary_condition = target.get('binary')

    # Get event requirements
    events = target.get('events')
    star1_events = events.get('star1') if events else None
    star2_events = events.get('star2') if events else None
    binary_events = events.get('binary') if events else None

    # Search star1/star2
    # Combination 1: star1_data uses star1 condition, star2_data uses star2 condition
    mask_star1_1 = search_star(star1_data, star1_condition, star1_events)
    mask_star2_2 = search_star(star2_data, star2_condition, star2_events)
    # Combination 2: star1_data uses star2 condition, star2_data uses star1 condition
    mask_star1_2 = search_star(star1_data, star2_condition, star2_events)
    mask_star2_1 = search_star(star2_data, star1_condition, star1_events)

    # Search binary systems
    mask_binary = search_star(binary_data, binary_condition, binary_events)

    # Combine masks for both combinations
    mask_1 = mask_star1_1 & mask_star2_2
    mask_2 = mask_star1_2 & mask_star2_1
    mask = (mask_1 | mask_2) & mask_binary

    return mask


# ---------------------------------------------------------------------------
# Naming, geometry, and small physical conversions
# ---------------------------------------------------------------------------


def get_metallicity_str(z):
    """Convert metallicity value to filename suffix

    Examples:
        0.02  -> 'Z002'
        0.009 -> 'Z0009'
        0.0001 -> 'Z00001'
    """
    s = f"{z:.9f}".rstrip('0')
    num = s[2:]
    return f"Z0{num}"


def population_output_name(filename, environment, Z):
    """Keep the target name for the Milky Way; distinguish other runs by Z."""
    if environment in {"milky_way", "cosmos"} and Z is None:
        return filename
    return f"{filename}_{get_metallicity_str(Z)}"


def _valid_metallicity(z):
    return isinstance(z, Real) and not isinstance(z, (bool, np.bool_)) and 0 < z < 1


@dataclass(frozen=True)
class PopulationMetallicityBatch:
    """One population-synthesis run at continuous or fixed metallicity."""

    mode: Literal["continuous", "fixed", "discrete"]
    value: float | None = None
    bounds: tuple[float, float] | None = None

    def __post_init__(self):
        if self.mode == "continuous":
            if self.value is not None or self.bounds is None:
                raise ValueError("continuous batches require bounds and no fixed value")
        elif self.mode in {"fixed", "discrete"}:
            if self.value is None or self.bounds is not None:
                raise ValueError(f"{self.mode} batches require one value and no bounds")
        else:
            raise ValueError(f"unsupported metallicity batch mode: {self.mode}")

    @property
    def label(self):
        if self.mode == "continuous":
            return "continuous Z"
        return f"Z={self.value}"


@dataclass(frozen=True)
class PopulationMetallicityPlan:
    """Validated metallicity mode and its batches for POPSIN/POPBIN."""

    mode: Literal["continuous", "fixed", "discrete"]
    bounds: tuple[float, float] | None = None
    values: tuple[float, ...] = ()

    def __post_init__(self):
        if self.mode == "continuous":
            if self.bounds is None or self.values:
                raise ValueError("continuous plans require bounds and no fixed values")
        elif self.mode == "fixed":
            if self.bounds is not None or len(self.values) != 1:
                raise ValueError("fixed plans require exactly one value and no bounds")
        elif self.mode == "discrete":
            if self.bounds is not None or not self.values:
                raise ValueError("discrete plans require one or more values and no bounds")
        else:
            raise ValueError(f"unsupported population metallicity mode: {self.mode}")

    @property
    def setting(self):
        """Bounds for continuous sampling, or the value of a single fixed batch."""
        if self.mode == "continuous":
            return self.bounds
        if self.mode == "fixed":
            return self.values[0]
        return None

    @property
    def batches(self):
        """Return explicit run descriptors, with no None-as-mode sentinel."""
        if self.mode == "continuous":
            return (PopulationMetallicityBatch("continuous", bounds=self.bounds),)
        return tuple(
            PopulationMetallicityBatch(self.mode, value=value)
            for value in self.values
        )

    @property
    def description(self):
        if self.mode == "continuous":
            return f"continuous Z in {self.bounds}"
        if self.mode == "fixed":
            return f"fixed Z={self.values[0]}"
        return f"discrete Z tracks={self.values}"


def population_metallicity_setup(environment, metallicity_settings):
    """Create a validated metallicity plan for the selected environment."""
    if not isinstance(metallicity_settings, Mapping):
        raise ValueError("metallicity_range_for_pop must be a dictionary")

    default = metallicity_range_for_pop.get(environment)
    setting = metallicity_settings.get(environment, default)
    config_key = f"metallicity_range_for_pop[{environment!r}]"
    if environment in ("milky_way", "cosmos"):
        if (isinstance(setting, tuple) and len(setting) == 2
                and all(map(_valid_metallicity, setting)) and setting[0] < setting[1]):
            return PopulationMetallicityPlan(
                mode="continuous", bounds=tuple(map(float, setting)),
            )
        raise ValueError(f"{config_key} must give an increasing (Z_min, Z_max) tuple in (0, 1)")

    values = setting if isinstance(setting, list) else [setting]
    if not values or not all(map(_valid_metallicity, values)):
        raise ValueError(f"{config_key} must give a fixed Z or a nonempty list of Z values in (0, 1)")
    values = [float(z) for z in values]
    if len({get_metallicity_str(z) for z in values}) != len(values):
        raise ValueError(f"Metallicities in {config_key} must have distinct output file suffixes")
    if isinstance(setting, list):
        return PopulationMetallicityPlan(mode="discrete", values=tuple(values))
    return PopulationMetallicityPlan(mode="fixed", values=(values[0],))


def population_track_metallicities(index, fixed_Z, enrichment_samples):
    """Resolve one track's birth/evolution Z and its sampling density.

    ``enrichment_samples`` is ``(Z_birth_by_system, proposal_pdf_by_system)``;
    when absent, every system uses the batch's ``fixed_Z``.
    """
    if enrichment_samples is None:
        Z_birth, proposal_pdf = fixed_Z, None
    else:
        Z_birth = float(enrichment_samples[0][index])
        proposal_pdf = float(enrichment_samples[1][index])

    evolution_Z = min(max(Z_birth, population_evolution_Z_min), population_evolution_Z_max)
    return Z_birth, evolution_Z, proposal_pdf


def random_rotation_matrix(random_seed=None):
    """Generate a Haar-uniform random rotation matrix."""
    rng = np.random.default_rng(random_seed)

    q = rng.normal(size=4)
    q /= np.linalg.norm(q)

    w, x, y, z = q

    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ])


def rotate_velocity_offset_to_galactocentric(v_offset, random_seed=None):
    """Rotate an offset velocity into local Galactocentric cylindrical components."""

    # If input offset velocity is invalid
    if np.isnan(v_offset).any():
        return np.zeros(3)

    # Generate random rotation matrix
    rotation_matrix = random_rotation_matrix(random_seed=random_seed)

    # Rotate the pre-SN center-of-mass-frame offset into the local (vR, vT, vz) basis.
    v_gal = rotation_matrix @ v_offset

    return v_gal


# ---------------------------------------------------------------------------
# File I/O helpers
# ---------------------------------------------------------------------------


def atomic_append_csv(target_file, df):
    """Append a DataFrame to a CSV file with an exclusive file lock.

    The file is locked immediately after low-level opening to avoid a race
    window between checking file size and writing rows.
    """
    # Open at the file-descriptor level.
    fd = os.open(str(target_file), os.O_WRONLY | os.O_CREAT)

    try:
        # Lock before wrapping the descriptor as a Python file object.
        fcntl.flock(fd, fcntl.LOCK_EX)

        # Read the true file size from the descriptor.
        file_size = os.fstat(fd).st_size

        # Move to the end for append semantics.
        os.lseek(fd, 0, os.SEEK_END)

        # Convert to a file object and write rows.
        with os.fdopen(fd, 'a') as f:
            if file_size == 0:
                df.to_csv(f, header=True, index=False)
            else:
                df.to_csv(f, header=False, index=False)

    except Exception:
        # Close manually only on error; normal completion is handled by fdopen.
        os.close(fd)
        raise


# ---------------------------------------------------------------------------
# Miscellaneous physical conversions
# ---------------------------------------------------------------------------


def calculate_metallicity_from_feh(fe_h):
    """Calculate metallicity Z from [Fe/H] following Bertelli et al. (1994)."""
    return 10 ** (0.977 * fe_h - 1.699)
