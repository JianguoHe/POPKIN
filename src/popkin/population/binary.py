"""Conditional binary sampling in the native orbital coordinate of each model."""

import numpy as np

from ..config import PopulationConfig
from ..runtime.logger import get_logger
from . import low_q, popkin2026
from .distributions import MassRatioDistribution, eccentricities, orbit_grid, ratio_bounds
from .imf import InitialMassFunction

logger = get_logger(__name__)


def _bounds(name, bounds):
    values = np.asarray(bounds, dtype=float)
    if values.shape != (2,) or not 0. < values[0] < values[1] < np.inf:
        raise ValueError(f"{name} must contain two increasing positive finite bounds")
    return tuple(values)


def _count(n):
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")


class BinarySampler:
    """Sample a companion, then periods or semi-major axes, then one e per orbit.

    Obtained as StellarPopulationModel(config).binary. Each call advances
    the same random stream unless a separate NumPy generator is supplied.
    Standalone stages return probabilities relative to the full parent law.
    """

    def __init__(self, config: PopulationConfig, imf: InitialMassFunction):
        self.config = config
        self.imf = imf
        self.mass_ratio = None if self.popkin_ratio else MassRatioDistribution(
            config.binary_mass_ratio_scheme, imf.mass_min,
        )
        self.rng = np.random.default_rng(config.sampling_seed)

    @property
    def popkin_ratio(self):
        return self.config.binary_mass_ratio_scheme == "popkin2026"

    @property
    def conditional_period(self):
        return self.orbit_scheme == "popkin2026"

    @property
    def extend_ratio(self):
        return self.config.binary_low_q_scheme == "survey" and self.q_min > 0.

    @property
    def extend_period(self):
        return self.config.binary_low_q_scheme == "survey" and self.conditional_period

    @property
    def split_at_boundary(self):
        return self.extend_ratio or self.extend_period

    def low_share(self, mass):
        """Fraction of all binaries below q = 0.1 before catalogue cuts."""
        if self.extend_ratio:
            return low_q.share(mass, self.imf.mass_min)
        if self.q_min > 0.:
            return np.zeros_like(mass, dtype=float)
        return self.mass_ratio.probability(np.asarray(mass), 0., low_q.BOUNDARY * mass)

    @property
    def grid_q_min(self):
        """The orbital law can limit the grid without changing the parent mass law."""
        if self.split_at_boundary:
            return 0.
        return 0.1 if self.conditional_period else self.q_min

    def selected_ratios(self, q_range, primary_max):
        """Intersect the requested q window with the two model supports."""
        low, high = ratio_bounds(q_range)
        floor = self.grid_q_min
        if floor >= high:
            raise ValueError("q_range has no overlap with the selected mass-ratio and orbital models")
        if max(low, self.q_min, self.imf.mass_min / primary_max) < floor:
            logger.warning(
                "popkin2026 periods require q >= 0.1. Excluding lower q from the uniform grid "
                "without redistributing its probability. Set q_range=(0.1, %g) to select this explicitly.",
                high, extra={"console": True},
            )
        return max(low, floor), high

    @property
    def orbit_scheme(self):
        return self.config.binary_orbit_scheme

    def _primary(self, m1):
        if np.ndim(m1) or not self.imf.mass_min <= m1 <= self.imf.mass_max:
            raise ValueError("m1 must be one mass within the IMF support")
        return float(m1)

    def _coordinates(self, rng):
        if self.config.sampling_method == "grid":
            return None
        return self.rng if rng is None else rng

    @property
    def q_min(self):
        """Lower mass ratio before enforcing the minimum stellar mass."""
        return 0.1 if self.popkin_ratio else self.mass_ratio.q_min

    def mean_companion_mass(self, primary):
        """Expectation before applying the catalogue mass cuts."""
        if self.popkin_ratio:
            law = popkin2026.JointDistribution(primary, self.imf.mass_min)
            mean = primary * law.moment(0., 1., order=1)
        else:
            mean = self.mass_ratio.mean_companion_mass(primary)
        if self.extend_ratio:
            low_mean = .5 * (self.imf.mass_min + low_q.BOUNDARY * primary)
            mean = mean + self.low_share(primary) * (low_mean - mean)
        return mean

    def companion_probability(self, primary, lower, upper):
        """Fraction of the full companion distribution inside a mass interval."""
        primary = np.asarray(primary, dtype=float)
        selected = self.native_probability(primary, lower, upper)
        if self.extend_ratio:
            low = low_q.interval(primary, self.imf.mass_min, lower / primary, upper / primary)
            selected += self.low_share(primary) * (low - selected)
        return selected

    def native_probability(self, primary, lower, upper):
        if self.popkin_ratio:
            law = popkin2026.JointDistribution(primary, self.imf.mass_min)
            return law.moment(lower / primary, upper / primary)
        return self.mass_ratio.probability(primary, lower, upper)

    def sample_m2(self, m1, n, q_range=(0., 1.), *, rng=None):
        """Return n companion masses and absolute weights for the selected q interval.

        The orbit support is applied here so each companion can be passed
        directly to the configured orbit sampler. Period cuts enter later.
        """
        _count(n)
        m1 = self._primary(m1)
        low, high = self.selected_ratios(q_range, m1)
        lo, hi = max(low * m1, self.imf.mass_min), high * m1
        if self.split_at_boundary and m1 <= 10. * self.imf.mass_min:
            lo = max(lo, low_q.BOUNDARY * m1)
        if self.imf.mass_min == m1 and lo <= hi:
            return np.full(n, m1), np.full(n, 1. / n)
        if lo >= np.nextafter(hi, 0.):
            raise ValueError("q_range contains no companions of positive probability for m1")
        coordinates = self._coordinates(rng)
        if self.split_at_boundary and lo < low_q.BOUNDARY * m1:
            return self._extended_m2(m1, n, lo, hi, coordinates)
        if self.popkin_ratio:
            law = popkin2026.JointDistribution(m1, self.imf.mass_min)
            q, weights = popkin2026.ratio_grid(
                law, max(law.floor, low), high, popkin2026.SUPPORT, n, coordinates,
            )
            masses = np.clip(m1 * q, lo, hi)
            selected = law.moment(low, high)
            if self.extend_ratio:
                selected *= 1. - self.low_share(m1)
        else:
            masses, weights = self.mass_ratio.grid(lo, hi, n, coordinates)
            selected = self.companion_probability(m1, lo, hi)
        if coordinates is None and n > 1:
            masses[0], masses[-1] = lo, hi
        return masses, weights * selected

    def _extended_m2(self, m1, n, lo, hi, rng):
        """Stratify the two disjoint branches without changing the requested count."""
        edge = low_q.BOUNDARY * m1
        end = min(hi, edge)
        p_low = self.companion_probability(m1, lo, end)
        p_high = self.companion_probability(m1, edge, hi) if hi > edge else 0.
        if p_high == 0.:
            count = n
        elif n == 1:
            u = .5 if rng is None else rng.random()
            count = int(u < p_low / (p_low + p_high))
        else:
            count = int(np.clip(round(n * p_low / (p_low + p_high)), 1, n - 1))
        if count:
            masses, weights = low_q.companion_grid(m1, lo, end, count, rng)
            weights *= p_low if count < n else p_low + p_high
            if count == n:
                return masses, weights
        upper, w = self.sample_m2(m1, n - count, (low_q.BOUNDARY, hi / m1), rng=rng)
        if not count:
            return upper, np.array([p_high + p_low])
        return np.r_[masses, upper], np.r_[weights, w]

    def sample_periods(self, m1, m2, n, period_range=None, *, rng=None):
        """Return periods in days and weights for Sana, Raghavan or popkin2026.

        A single companion returns (n,) arrays and k companions return (k, n).
        """
        if self.config.uses_separation:
            raise ValueError("hurley2002 samples semi-major axes. Use sample_separations with sep_range in R_sun.")
        bounds = None if period_range is None else _bounds("period_range", period_range)
        return self._sample_orbits(m1, m2, n, bounds, rng)

    def sample_separations(self, m1, m2, n, sep_range=None, *, rng=None):
        """Return Hurley semi-major axes in solar radii and their cell weights.

        A single companion returns (n,) arrays and k companions return (k, n).
        """
        if not self.config.uses_separation:
            raise ValueError("This model samples periods. Use sample_periods with period_range in days.")
        bounds = None if sep_range is None else _bounds("sep_range", sep_range)
        return self._sample_orbits(m1, m2, n, bounds, rng)

    def _sample_orbits(self, m1, m2, n, bounds, rng):
        _count(n)
        m1 = self._primary(m1)
        secondary = np.asarray(m2, dtype=float)
        if secondary.ndim > 1 or not secondary.size or not np.isfinite(secondary).all():
            raise ValueError("m2 must be a finite scalar or nonempty vector")
        floor = max(self.imf.mass_min, self.grid_q_min * m1)
        if np.any(secondary < np.nextafter(floor, 0.)) or np.any(secondary > m1):
            raise ValueError("m2 is outside the companion support for m1")
        coordinates = self._coordinates(rng)
        if self.conditional_period:
            law = popkin2026.JointDistribution(m1, self.imf.mass_min)
            lo, hi = popkin2026.period_window(bounds)
            hi = min(hi, popkin2026.inner_limit(m1))
            if lo >= hi:
                raise ValueError("period_range has no inner binaries at this m1")
            masses = np.atleast_1d(secondary)
            tail = (masses < low_q.BOUNDARY * m1) & self.extend_period
            values = np.empty((len(masses), n))
            weights = np.empty_like(values)
            if np.any(~tail):
                q = np.maximum(law.floor, masses[~tail] / m1)
                values[~tail], weights[~tail] = popkin2026.period_grid(
                    law, q, (lo, hi), n, coordinates, retain_cut=True,
                )
            if np.any(tail):
                companions = masses[tail]
                periods, w = low_q.period_grid(m1, companions, (lo, hi), n, coordinates)
                accepted = low_q.period_probability(
                    m1, (lo, hi), close_allowed=companions >= low_q.CLOSE_MIN * m1,
                )
                values[tail] = periods
                weights[tail] = w * accepted[:, None]
            if secondary.ndim == 0:
                return values[0], weights[0]
            return values, weights

        # Independent orbit laws share the same grid across all companions.
        values, weights = orbit_grid(self.orbit_scheme, bounds, n, coordinates)
        if secondary.ndim == 0:
            return values, weights
        shape = (secondary.size, n)
        return np.broadcast_to(values, shape).copy(), np.broadcast_to(weights, shape).copy()

    def sample_eccentricities(self, m1, periods=None, *, separations=None, m2=None, rng=None):
        """Return one e per orbit. Pass periods in days or Hurley separations in solar radii.

        Supply m2 for Hurley separations with the period-dependent moe2017 law.
        A vector of secondary masses specifies one mass per separation row.
        """
        if (periods is None) == (separations is None):
            raise ValueError("Supply exactly one of periods or separations")
        if separations is not None and not self.config.uses_separation:
            raise ValueError("Supply periods for this model. Only hurley2002 samples separations.")
        name, values = ("periods", periods) if periods is not None else ("separations", separations)
        orbit = np.atleast_1d(np.asarray(values, dtype=float))
        if not orbit.size or not np.isfinite(orbit).all() or np.any(orbit <= 0.):
            raise ValueError(f"{name} must contain positive finite values")
        primary = np.asarray(m1, dtype=float)
        if primary.size == 1:
            primary = np.broadcast_to(primary.item(), orbit.shape)
        if primary.shape != orbit.shape or not np.isfinite(primary).all() or np.any(primary <= 0.):
            raise ValueError(f"m1 must be a positive scalar or match the shape of {name}")
        rng = self.rng if rng is None else rng
        return eccentricities(self.config.binary_ecc_scheme, primary, orbit, rng,
                              separations=separations is not None, m2=m2)


__all__ = ["BinarySampler"]
