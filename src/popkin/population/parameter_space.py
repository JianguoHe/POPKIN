"""Construct full weighted grids from a stellar population and explicit cuts."""

import numpy as np

from ..config import model_defaults as model
from ..runtime.logger import get_logger
from . import low_q, popkin2026
from .distributions import orbit_grid
from .sampling import draw_cells, sample_mass_cells

logger = get_logger(__name__)


def orbit_bounds(config):
    """Translate a POPBIN window once to days or solar radii."""
    active, unused, bounds = config.orbit_window()
    if getattr(config, active) is None and getattr(config, unused) is not None:
        logger.warning(
            "%s ignores %s=%s. No %s was supplied. Using the default %s=%s %s.",
            config.binary_orbit_scheme, unused, getattr(config, unused), active, active, bounds,
            "R_sun" if config.uses_separation else "log10(P/day)", extra={"console": True},
        )
    low, high = bounds
    if config.uses_separation:
        if low < model.sep_min or high > model.sep_max:
            raise ValueError(f"sep_range must be within [{model.sep_min}, {model.sep_max}]")
        return bounds
    support = (model.popkin2026_log10_period_range if config.binary_orbit_scheme == "popkin2026"
               else (model.log10_P_min, model.log10_P_max))
    if config.binary_orbit_scheme != "raghavan2010" and (low < support[0] or high > support[1]):
        raise ValueError(f"log10_period_range must be within {support}")
    try:
        return 10.**low, 10.**high
    except OverflowError as exc:
        raise ValueError("log10_period_range must yield finite periods in days") from exc


def _primary_grid(population, mass_range, n, rng, *, ratios=None, window=None, tail=False):
    """Integrate the primary IMF times system fraction and conditional selection."""
    imf = population.imf
    binary = population.binary
    lo, hi = map(float, mass_range)
    if not imf.mass_min <= lo < hi <= imf.mass_max:
        raise ValueError("Primary mass range must lie within the IMF support")
    breaks = list(imf.breaks)
    if population.binary_fraction == "haaften2013":
        breaks.append(100.)
    if binary.extend_ratio or tail:
        breaks.extend((*low_q.MASS_KNOTS, imf.mass_min / low_q.BOUNDARY))
    limit = np.inf
    if ratios is not None:
        low, high = ratios
        lo = max(lo, imf.mass_min / high)
        if lo >= np.nextafter(hi, 0.):
            raise ValueError("No binary systems within m1_range and q_range above the stellar mass floor")
        breaks.extend(imf.mass_min / q for q in (binary.q_min, low, high) if q > 0.)
        if binary.conditional_period:
            limit = popkin2026.upper_primary_mass(window[0])
            hi = min(hi, limit)
            if lo >= hi:
                raise ValueError("No inner binaries in the requested mass and period ranges")

    def density(log_m):
        m = np.exp(log_m)
        per_log_mass = imf(m) * m
        if ratios is None:
            return per_log_mass * population.frac_single(m)
        result = per_log_mass * population.frac_binary(m)
        if tail:
            selected = binary.low_share(m) * low_q.selected_probability(m, imf.mass_min, low, high, window)
            return result * selected
        if binary.extend_ratio:
            result *= 1. - binary.low_share(m)
        if window == popkin2026.SUPPORT and low <= binary.q_min and high == 1.:
            return result
        if not binary.popkin_ratio and window == popkin2026.SUPPORT:
            return result * binary.native_probability(m, low * m, high * m)
        # Bound memory for the joint quadrature over M1, q and log period.
        selected = np.empty_like(result)
        for start in range(0, len(m), 64):
            section = slice(start, start + 64)
            law = popkin2026.JointDistribution(m[section], imf.mass_min)
            if binary.popkin_ratio:
                selected[section] = law.moment(low, high, window)
            else:
                selected[section] = law.mixed_probability(binary.mass_ratio, low, high, window)
        return result * selected

    if ratios is not None and (binary.popkin_ratio or binary.conditional_period or tail):
        knots = list(popkin2026.mass_knots(imf, window, ratios))
        if binary.extend_ratio or tail:
            knots.extend(low_q.MASS_KNOTS)
            knots.append(imf.mass_min / low_q.CLOSE_MIN)
        cuts = np.log(knots)
        nodes, areas = draw_cells(density, np.log([lo, hi]), n, cuts, rng)
        masses, weights = np.clip(np.exp(nodes[0]), lo, hi), areas[0]
        if rng is None and n > 1:
            masses[0], masses[-1] = lo, hi
            # At the limiting mass the feasible period window has zero width.
            if hi == limit:
                masses[-1] = hi * (lo / hi)**(0.25 / (n - 1))
            if tail and lo <= imf.mass_min / high * (1. + 1.e-14):
                # The low branch is open at q=0.1. Avoid representing a
                # finite first cell by the point where its support vanishes.
                masses[0] = lo * (hi / lo)**(0.25 / (n - 1))
    else:
        masses, weights = sample_mass_cells(
            density, (lo, hi), n, breaks=breaks, jitter=rng is not None, rng=rng,
        )
    if not np.isfinite(weights).all() or (weights < 0.).any():
        raise ValueError("System probabilities must be finite and non-negative")
    selected = weights > 0.
    if not selected.any() and not tail:
        kind = "single" if ratios is None else "binary"
        raise ValueError(f"No {kind} systems have positive probability in the requested ranges")
    return masses[selected], weights[selected]


def single_grid(population, mass_range, n_grid, jitter, rng):
    """Integrate the IMF and single fraction in each logarithmic mass cell."""
    return np.column_stack(_primary_grid(population, mass_range, n_grid, rng if jitter else None))


def binary_grid(population, m1_range, q_range, orbit_param_range, n_grid, jitter, rng):
    """Build [M1, M2, period or separation, e, weight], counting each cut once."""
    binary = population.binary
    low, high = binary.selected_ratios(q_range, m1_range[1])
    if not binary.split_at_boundary or low >= low_q.BOUNDARY:
        return _branch_grid(population, m1_range, (low, high), orbit_param_range, n_grid, jitter, rng)

    # High and low q can have disjoint primary support, different period
    # laws and very different weights. Integrate each nonempty branch once.
    blocks = []
    if high > low_q.BOUNDARY:
        blocks.append(_branch_grid(population, m1_range, (low_q.BOUNDARY, high),
                                   orbit_param_range, n_grid, jitter, rng))
    upper = min(high, low_q.BOUNDARY)
    last = m1_range[1]
    if binary.conditional_period:
        window = popkin2026.period_window(orbit_param_range)
        last = min(last, popkin2026.upper_primary_mass(window[0]))
    if population.imf.mass_min / upper < last * (1. - 1.e-14):
        blocks.append(_branch_grid(population, m1_range, (low, upper),
                                   orbit_param_range, n_grid, jitter, rng, tail=True))
    if not blocks:
        raise ValueError("No binary systems within m1_range, q_range and the orbital window")
    if not any(len(block) for block in blocks):
        raise ValueError("No binary systems have positive probability in the requested ranges")
    return np.concatenate(blocks) if len(blocks) > 1 else blocks[0]


def _branch_grid(population, m1_range, ratios, orbit_param_range, n_grid, jitter, rng, *, tail=False):
    binary = population.binary
    low, high = ratios
    coordinates = rng if jitter else None
    # A shared orbital grid carries its own cut. Only conditional periods
    # require the period acceptance inside the primary and q integrals.
    window = popkin2026.period_window(orbit_param_range) if binary.conditional_period else popkin2026.SUPPORT
    primaries, probabilities = _primary_grid(
        population, m1_range, n_grid, coordinates, ratios=ratios, window=window, tail=tail,
    )
    if not len(primaries):
        return np.empty((0, 5))
    if not binary.conditional_period:
        orbits, orbit_weights = orbit_grid(binary.orbit_scheme, orbit_param_range, n_grid, coordinates)

    # Allocate the output once. Shorter accessible q intervals need fewer cells.
    floors = np.maximum(low, population.imf.mass_min / primaries)
    width = np.log(high / max(low, population.imf.mass_min / m1_range[1]))
    if width <= 1.e-14 or n_grid == 1:
        counts = np.ones(len(primaries), dtype=int)
    else:
        intervals = (n_grid - 1) * np.log(high / floors) / width
        counts = np.clip(1 + np.ceil(intervals).astype(int), 2, n_grid)
        counts[high <= floors * (1. + 1.e-14)] = 1
    result = np.empty((counts.sum() * n_grid, 5))
    cursor = 0
    for m, prob, lo, count in zip(primaries, probabilities, floors, counts, strict=True):
        law = None
        if not tail and (binary.popkin_ratio or binary.conditional_period):
            law = popkin2026.JointDistribution(m, population.imf.mass_min)
        selected = window
        if binary.conditional_period:
            selected = (window[0], min(window[1], popkin2026.inner_limit(m)))
        if tail:
            m2, weights = low_q.companion_grid(
                m, max(m * lo, population.imf.mass_min), m * high, count, coordinates, selected,
            )
        elif high <= lo * (1. + 1.e-14):
            # A fixed primary grid may touch the stellar floor at q_max.
            q, weights = np.array([max(lo, high)]), np.ones(1)
        elif binary.popkin_ratio or window != popkin2026.SUPPORT:
            q, weights = popkin2026.ratio_grid(law, lo, high, selected, count, coordinates, ratio=binary.mass_ratio)
        else:
            q, weights = binary.mass_ratio.grid(lo, high, count, coordinates)
        if binary.conditional_period and tail:
            orbits, orbit_weights = low_q.period_grid(m, m2, selected, n_grid, coordinates)
        elif binary.conditional_period:
            orbits, orbit_weights = popkin2026.period_grid(law, q, selected, n_grid, coordinates)
        end = cursor + count * n_grid
        block = result[cursor:end].reshape(count, n_grid, 5)
        block[:, :, 0] = m
        if not tail:
            m2 = np.maximum(m * q, population.imf.mass_min)
        block[:, :, 1] = m2[:, None]
        block[:, :, 2] = orbits
        block[:, :, 4] = prob * weights[:, None] * orbit_weights
        cursor = end

    if population.config.uses_separation:
        result[:, 3] = binary.sample_eccentricities(
            result[:, 0], separations=result[:, 2], m2=result[:, 1], rng=rng,
        )
    else:
        result[:, 3] = binary.sample_eccentricities(result[:, 0], result[:, 2], rng=rng)
    return result
