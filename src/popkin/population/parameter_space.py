"""Single and binary parameter-space builders and the reserved triple API."""

import numpy as np

from ..config.controls_default import (
    m_range as DEFAULT_MASS_RANGE,
    m1_range as DEFAULT_M1_RANGE,
    m2_range as DEFAULT_M2_RANGE,
    n_grid_popsin as DEFAULT_N_GRID_POPSIN,
    n_grid_popbin as DEFAULT_N_GRID_POPBIN,
    parameter_space_sampling_method as DEFAULT_SAMPLING_METHOD,
    parameter_space_random_seed as DEFAULT_RANDOM_SEED,
    log10_P_min,
    log10_P_max,
    log10_P_index,
    sep_min,
    sep_max,
)
from ..utils import (
    sample_1d_distribution,
)


def _resolve_population(population):
    if population is None:
        from .stellarpop import StellarPopulationModel

        return StellarPopulationModel()
    if (not hasattr(population, "imf") or not hasattr(population, "binary_config")
            or not all(callable(getattr(population, name, None)) for name in
                       ("frac_single", "frac_binary", "frac_triple"))):
        raise TypeError(
            "population must provide imf, binary_config, and "
            "frac_single, frac_binary, and frac_triple methods"
        )
    return population


def _primary_mass_grid(population, mass_range, n_grid, *, jitter=False, rng=None):
    """Return primary masses and IMF weights relative to the full support."""
    distribution = sample_1d_distribution(
        population.imf,
        mass_range,
        n_grid,
        sample_space="ln",
        pdf_space="linear",
        normalization_range=(
            population.imf.mass_min,
            population.imf.mass_max,
        ),
        seed=rng,
        jitter=jitter,
    )
    lower, upper = map(float, mass_range)
    masses = np.clip(distribution[:, 0], lower, upper)
    # Restore exact endpoints for fixed grids after the logarithmic round trip.
    if not jitter and n_grid > 1:
        masses[0], masses[-1] = lower, upper
    imf_weights = distribution[:, 1]

    return masses, imf_weights


def create_single_star_parameter_space(
        population=None,
        mass_range: tuple[float, float] = DEFAULT_MASS_RANGE,
        n_grid: int = DEFAULT_N_GRID_POPSIN,
        *,
        sampling_method: str = DEFAULT_SAMPLING_METHOD,
        random_seed: int | None = DEFAULT_RANDOM_SEED,
) -> np.ndarray:
    """Generate an IMF-weighted single-star mass grid.

    The returned weights are the IMF probability relative to the IMF's full
    support, multiplied by the single-star fraction at each mass. A restricted
    mass_range therefore retains its probability relative to the full IMF.

    sampling_method="grid" uses fixed points and includes both endpoints
    when n_grid > 1. "jitter" draws one uniformly random point per ln(mass)
    cell, retaining the integrated probability of each cell. random_seed
    controls reproducibility; None selects fresh random draws.

    Returns
    -------
    numpy.ndarray
        Two-column array containing [mass, single_star_weight].
    """
    if sampling_method not in {"grid", "jitter"}:
        raise ValueError("sampling_method must be 'grid' or 'jitter'")
    jitter = sampling_method == "jitter"
    rng = np.random.default_rng(random_seed)
    population = _resolve_population(population)
    masses, imf_weights = _primary_mass_grid(
        population,
        mass_range,
        n_grid,
        jitter=jitter,
        rng=rng,
    )
    weights = imf_weights * population.frac_single(masses)
    return np.column_stack((masses, weights))


def _secondary_mass_grid(
        population, m1, m2_range, m1_range, n_grid, *, jitter=False, rng=None):
    """Sample uniform secondary masses using ln(m2) as the coordinate.

    Weights are relative to the full conditional range [IMF mass_min, m1].
    A restricted m2_range retains its probability within that full range.
    """
    m1 = float(m1)
    mass_min = float(population.imf.mass_min)
    m2_min, m2_max = map(float, m2_range)

    # Handle the degenerate lower boundary, allowing for floating-point roundoff.
    if np.isclose(m1, mass_min, rtol=1e-12, atol=0.0):
        if m2_min <= mass_min <= m2_max:
            return np.array([mass_min]), np.array([1.0])
        return np.empty(0), np.empty(0)

    lower = max(m2_min, mass_min)
    upper = min(m2_max, m1)
    if upper <= lower or np.log(upper) <= np.log(lower):
        return np.empty(0), np.empty(0)

    if n_grid == 1:
        n_secondary = 1
    else:
        largest_upper = min(float(m1_range[1]), m2_max)
        if largest_upper <= lower:
            return np.empty(0), np.empty(0)

        # Keep a similar logarithmic spacing for different primary masses.
        target_spacing = np.log(largest_upper / lower) / (n_grid - 1)
        n_secondary = min(
            n_grid,
            max(2, int(np.ceil(np.log(upper / lower) / target_spacing)) + 1),
        )

    samples = sample_1d_distribution(
        lambda m2: 1.0,
        (lower, upper),
        n_secondary,
        sample_space="ln",
        pdf_space="linear",
        normalization_range=(mass_min, m1),
        seed=rng,
        jitter=jitter,
    )
    masses = np.clip(samples[:, 0], lower, upper)
    if not jitter and n_secondary > 1:
        masses[0], masses[-1] = lower, upper
    return masses, samples[:, 1]


def _orbit_parameter_grid(
        orbit_scheme, orbit_param_range, n_grid, *, jitter=False, rng=None):
    """Return orbital grid points and probabilities relative to full support."""
    if orbit_scheme == "sana2012":
        normalization_range = (10.0 ** log10_P_min, 10.0 ** log10_P_max)
        value_range = (
            normalization_range
            if orbit_param_range is None
            else orbit_param_range
        )
        samples = sample_1d_distribution(
            lambda log10_period: log10_period ** log10_P_index,
            value_range,
            n_grid,
            sample_space="log10",
            pdf_space="log10",
            normalization_range=normalization_range,
            seed=rng,
            jitter=jitter,
        )
    elif orbit_scheme == "hurley2002":
        normalization_range = (sep_min, sep_max)
        value_range = (
            normalization_range
            if orbit_param_range is None
            else orbit_param_range
        )
        samples = sample_1d_distribution(
            lambda _log_separation: 1.0,
            value_range,
            n_grid,
            sample_space="ln",
            pdf_space="ln",
            normalization_range=normalization_range,
            seed=rng,
            jitter=jitter,
        )
    else:
        raise ValueError(
            "orbit_scheme must be 'sana2012' or 'hurley2002'"
        )

    lower, upper = map(float, value_range)
    orbit_values = np.clip(samples[:, 0], lower, upper)
    if not jitter and n_grid > 1:
        orbit_values[0], orbit_values[-1] = lower, upper
    return orbit_values, samples[:, 1]


def _sample_eccentricities(scheme, n_points, random_seed):
    rng = np.random.default_rng(random_seed)
    if scheme == "zero":
        return np.zeros(n_points)
    if scheme == "uniform":
        return rng.choice(np.arange(0.0, 1.0, 0.1), size=n_points)
    if scheme == "thermal":
        return np.sqrt(rng.random(n_points))
    raise ValueError(
        "eccentricity_scheme must be 'zero', 'uniform', or 'thermal'"
    )


def create_binary_star_parameter_space(
        population=None,
        m1_range: tuple[float, float] = DEFAULT_M1_RANGE,
        m2_range: tuple[float, float] = DEFAULT_M2_RANGE,
        orbit_param_range: tuple[float, float] | None = None,
        n_grid: int = DEFAULT_N_GRID_POPBIN,
        random_seed: int | None = DEFAULT_RANDOM_SEED,
        *,
        sampling_method: str = DEFAULT_SAMPLING_METHOD,
) -> np.ndarray:
    """Generate a binary-star grid with a conditional secondary-mass range.

    For each primary, m2 has a uniform density over [IMF mass_min, m1].
    Sampling is restricted to the intersection of this support and m2_range,
    with weights normalized over the full conditional support. A restricted
    m2_range therefore retains its probability within that support. Companion
    points use ln(m2) as the sampling coordinate, and their number grows with
    the logarithmic width of the sampled interval, capped at n_grid. At the IMF
    lower boundary, the conditional distribution reduces to a single point.

    The primary IMF weights are relative to its full support, then multiplied
    by the mass-dependent binary fraction. Orbital weights are relative to the
    full model support, so a restricted orbit_param_range retains its
    probability relative to that full support. Eccentricity is sampled once
    per grid row and is not an additional weighted grid dimension.

    Orbit and eccentricity schemes are read from population.binary_config.

    sampling_method="grid" includes both endpoints of each sampled interval
    when it contains more than one point. "jitter" draws one uniformly random
    coordinate point per one-dimensional cell, retaining its integrated
    probability. Mass coordinates are ln(mass); the orbit coordinate is
    log10(period) or ln(separation), according to the orbit scheme.
    random_seed controls all random draws, including eccentricity in either
    mode. A shared generator advances through the draws without restarting
    its sequence for each primary. None selects fresh random draws.

    Returns
    -------
    numpy.ndarray
        Five-column array containing
        [m1, m2, orbit, eccentricity, weight].
    """
    if sampling_method not in {"grid", "jitter"}:
        raise ValueError("sampling_method must be 'grid' or 'jitter'")
    jitter = sampling_method == "jitter"
    rng = np.random.default_rng(random_seed)
    population = _resolve_population(population)
    orbit_scheme = population.binary_config.orbit_scheme
    eccentricity_scheme = population.binary_config.ecc_scheme

    m2_min, m2_max = map(float, m2_range)
    if (not np.isfinite(m2_min) or not np.isfinite(m2_max)
            or m2_min <= 0 or m2_min >= m2_max):
        raise ValueError(
            "m2_range must contain finite positive bounds with lower < upper"
        )
    m2_range = (m2_min, m2_max)

    m1_values, m1_imf_weights = _primary_mass_grid(
        population,
        m1_range,
        n_grid,
        jitter=jitter,
        rng=rng,
    )
    binary_fractions = population.frac_binary(m1_values)
    orbit_values, orbit_weights = _orbit_parameter_grid(
        orbit_scheme,
        orbit_param_range,
        n_grid,
        jitter=jitter,
        rng=rng,
    )

    blocks = []
    for m1, imf_weight, binary_fraction_value in zip(
            m1_values,
            m1_imf_weights,
            binary_fractions):
        primary_weight = imf_weight * binary_fraction_value
        if primary_weight <= 0:
            continue

        m2_values, m2_weights = _secondary_mass_grid(
            population,
            m1,
            m2_range,
            m1_range,
            n_grid,
            jitter=jitter,
            rng=rng,
        )
        if len(m2_values) == 0:
            continue

        m2_grid, orbit_grid = np.meshgrid(
            m2_values,
            orbit_values,
            indexing="ij",
        )
        weight_grid = (
            primary_weight
            * m2_weights[:, None]
            * orbit_weights[None, :]
        )
        blocks.append(np.column_stack((
            np.full(m2_grid.size, m1),
            m2_grid.ravel(),
            orbit_grid.ravel(),
            weight_grid.ravel(),
        )))

    if not blocks:
        raise ValueError(
            "No binary systems can be formed within the requested mass ranges"
        )

    mass_orbit_grid = np.concatenate(blocks, axis=0)
    eccentricities = _sample_eccentricities(
        eccentricity_scheme,
        len(mass_orbit_grid),
        rng,
    )
    return np.column_stack((
        mass_orbit_grid[:, :3],
        eccentricities,
        mass_orbit_grid[:, 3],
    ))


def create_triple_star_parameter_space(
        population=None,
        m1_range: tuple[float, float] = DEFAULT_M1_RANGE,
        m2_range: tuple[float, float] = DEFAULT_M2_RANGE,
        m3_range: tuple[float, float] | None = None,
        *,
        inner_orbit_param_range: tuple[float, float] | None = None,
        outer_orbit_param_range: tuple[float, float] | None = None,
        n_grid: int = DEFAULT_N_GRID_POPBIN,
        random_seed: int | None = DEFAULT_RANDOM_SEED,
        sampling_method: str = DEFAULT_SAMPLING_METHOD,
):
    """Reserve the initial triple parameter-space generation interface.

    Physical distributions, stability criteria, sampling strategy, and output
    columns will be defined by the triple implementation. This function does
    not generate a grid and always raises NotImplementedError.
    """
    raise NotImplementedError(
        "Triple-star parameter-space generation is not implemented yet. "
        "Only the configuration and calling interface are available."
    )


__all__ = [
    "create_single_star_parameter_space",
    "create_binary_star_parameter_space",
    "create_triple_star_parameter_space",
]
