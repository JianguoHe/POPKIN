"""Individual binary birth laws for mass ratio, orbital size and eccentricity.

The coupled mass-ratio and period density lives in popkin2026.py.
"""

import numpy as np
from scipy.special import ndtr, ndtri

from ..config.model_defaults import (
    log10_P_index, log10_P_max, log10_P_min, sep_max, sep_min,
    raghavan_log10_period_mean, raghavan_log10_period_sigma,
)
from ..constants import day_per_year, sep_to_period
from .sampling import grid_cells


def ratio_bounds(bounds):
    values = np.asarray(bounds, dtype=float)
    if values.shape != (2,) or not 0. <= values[0] < values[1] <= 1.:
        raise ValueError("q_range must satisfy 0 <= lower < upper <= 1")
    return tuple(values)


class MassRatioDistribution:
    """Power law in q, truncated at the minimum stellar mass for each primary."""

    def __init__(self, scheme, mass_min):
        self.mass_min = mass_min
        self.q_min, self.power = {"uniform": (0., 1.), "sana2012": (0.1, 0.9)}[scheme]

    def mean_companion_mass(self, primary):
        mass_min = self.mass_min
        if self.q_min == 0.:
            return 0.5 * (primary + mass_min)
        q0 = np.maximum(self.q_min, mass_min / primary)
        k = self.power
        log_q = np.log(q0)
        numerator = primary * k / (k + 1.) * np.expm1((k + 1.) * log_q)
        mean = np.divide(numerator, np.expm1(k * log_q), where=q0 < 1.,
                         out=np.array(primary, dtype=float, copy=True))
        return mean.item() if mean.ndim == 0 else mean

    def probability(self, primary, lower, upper):
        """Probability of the supplied absolute companion mass interval."""
        mass_min = self.mass_min
        floor = np.maximum(mass_min, self.q_min * primary)
        left = np.maximum(floor, lower)
        right = np.minimum(upper, primary)
        k = self.power
        if k == 1.:
            width = primary - floor
            allowed = np.maximum(0., right - left)
        else:
            # Evaluate b**k - a**k accurately for tight cuts near equal masses.
            width = floor**k * np.expm1(k * np.log1p((primary - floor) / floor))
            allowed = left**k * np.expm1(k * np.log1p(np.maximum(0., right - left) / left))
        # At the minimum primary mass q = 1 is a point mass.
        probability = np.asarray(left <= right, dtype=float)
        np.divide(allowed, width, out=probability, where=width > 0.)
        return probability.item() if probability.ndim == 0 else probability

    def grid(self, lower, upper, count, rng):
        """Conditional distribution within the selected companion interval."""
        power = self.power
        jitter = rng is not None
        nodes, boundaries = grid_cells(np.log(lower), np.log(upper), count, jitter)
        edges = np.exp(boundaries)
        edges[0], edges[-1] = lower, upper
        # Integrate from the lower edge to avoid subtracting nearly equal powers.
        cumulative = edges if power == 1. else np.expm1(power * np.log1p((edges - lower) / lower))
        if jitter:
            masses = rng.uniform(cumulative[:-1], cumulative[1:])
            if power != 1.:
                masses = np.clip(lower * np.exp(np.log1p(masses) / power), lower, upper)
        else:
            masses = np.exp(nodes)
            if count > 1:
                masses[0], masses[-1] = lower, upper
        return masses, np.diff(cumulative) / (cumulative[-1] - cumulative[0])


def orbit_grid(orbit_scheme, orbit_param_range, n_grid, rng):
    """Integrate the model in its own coordinate and invert the cell CDF for jitter."""
    jitter = rng is not None
    if orbit_scheme == "raghavan2010":
        lower, upper = ((10.**log10_P_min, 10.**log10_P_max) if orbit_param_range is None
                        else map(float, orbit_param_range))
        if not 0. < lower < upper < np.inf:
            raise ValueError("Period range must be finite, positive and increasing")
        nodes, edges = grid_cells(np.log10(lower), np.log10(upper), n_grid, jitter)
        mu, sigma = raghavan_log10_period_mean, raghavan_log10_period_sigma
        z = (edges - mu) / sigma
        # Reflect the upper tail to retain precision in small probabilities.
        sign = np.where(z[:-1] > 0., -1., 1.)
        left, right = ndtr(sign * z[:-1]), ndtr(sign * z[1:])
        weights = sign * (right - left)
        if np.any(weights <= 0.):
            raise ValueError("The requested period cells are beyond numerical precision")
        if jitter:
            u = rng.random(n_grid)
            quantiles = (1. - u) * left + u * right
            nodes = mu + sigma * sign * ndtri(quantiles)
        values = np.clip(10.**nodes, lower, upper)
        if not jitter and n_grid > 1:
            values[0], values[-1] = lower, upper
        return values, weights
    if orbit_scheme == "sana2012":
        support = (10. ** log10_P_min, 10. ** log10_P_max)
        transform = np.log10
        power = 1. + log10_P_index
    elif orbit_scheme == "hurley2002":
        support = (sep_min, sep_max)
        transform = np.log
        power = 1.
    else:
        raise ValueError("Unknown orbit_scheme")

    lower, upper = support if orbit_param_range is None else map(float, orbit_param_range)
    if not support[0] <= lower < upper <= support[1]:
        raise ValueError("Orbital range must lie within the selected model support")
    nodes, edges = grid_cells(*transform([lower, upper]), n_grid, jitter)
    # The common factor 1/power cancels between each cell and the full support.
    cumulative = edges**power
    full_min, full_max = transform(support)**power
    weights = np.diff(cumulative) / (full_max - full_min)
    if jitter:
        nodes = rng.uniform(cumulative[:-1], cumulative[1:])**(1. / power)
    physical = 10. ** nodes if orbit_scheme == "sana2012" else np.exp(nodes)
    values = np.clip(physical, lower, upper)
    if not jitter and n_grid > 1:
        values[0], values[-1] = lower, upper
    return values, weights


def eccentricities(scheme, primary, orbit, rng, *, separations=False, m2=None):
    """Use days for the Moe fit, deriving them only for a semi-major axis grid."""
    if scheme == "moe2017":
        if separations:
            secondary = np.asarray(m2, dtype=float)
            if secondary.size == 1:
                secondary = secondary.item()
            elif secondary.shape == orbit.shape[:-1]:
                secondary = secondary[..., None]
            elif secondary.shape != orbit.shape:
                raise ValueError("m2 must be a scalar, one mass per row or match the shape of separations")
            if not np.isfinite(secondary).all() or np.any(secondary <= 0.):
                raise ValueError("moe2017 needs positive finite m2 for separations")
            orbit = day_per_year * sep_to_period * np.sqrt(orbit**3 / (primary + secondary))
        return moe2017(primary, orbit, rng.random(orbit.shape))
    shape = orbit.shape
    if scheme == "zero":
        return np.zeros(shape)
    if scheme == "uniform":
        return rng.choice(np.arange(0., 1., 0.1), size=shape)
    if scheme == "thermal":
        return np.sqrt(rng.random(shape))
    if scheme == "sana2012":
        return 0.9 * rng.random(shape)**(1. / 0.58)
    raise ValueError(f"Unknown eccentricity model {scheme!r}")


def moe2017(primary, period, quantiles):
    """Adapt the eccentricity fits in Moe & Di Stefano (2017), eqs. 3, 17 and 18.

    The density rolls off linearly from 0.8 e_max to e_max. Set
    nonintegrable cases to circular and hold slopes at their long-period limits.
    """
    x = np.log10(period)
    result = np.zeros_like(x)
    active = x > 0.5
    x = x[active]
    late = 0.6 - 0.7 / (np.minimum(x, 6.) - 0.5)
    early = 0.9 - 0.2 / (np.minimum(x, 5.) - 0.5)
    blend = np.clip((primary[active] - 3.) / 4., 0., 1.)
    eta = (1. - blend) * late + blend * early
    power = np.zeros_like(eta)
    np.divide(1., 1. + eta, out=power, where=eta > -1.)
    e_max = 1. - (period[active] / 2.)**(-2. / 3.)
    u = quantiles[active]
    # Relative areas for a power law followed by a triangle of width 0.2.
    core = 0.8 / (0.8 + 0.1 * np.maximum(1. + eta, 0.))
    tail = u > core
    draw = np.empty_like(u)
    draw[~tail] = 0.8 * (u[~tail] / core[~tail])**power[~tail]
    draw[tail] = 1. - 0.2 * np.sqrt((1. - u[tail]) / (1. - core[tail]))
    result[active] = np.where(eta > -1., e_max * draw, 0.)
    return result
