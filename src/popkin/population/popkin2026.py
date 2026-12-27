"""Joint birth law for one inner binary per multiple system.

Masses are in solar masses. x denotes log10(P/day). The density is per
unit q and x, conditional on the primary already having a companion.
See docs/binary_initial_conditions.md for survey limits and adaptations.
"""

import numpy as np
from scipy.special import exprel, ndtr

from ..config.model_defaults import popkin2026_log10_period_range as SUPPORT
from ..constants import day_per_year
from .sampling import draw_cells


# Geometric centers of the mass bins in Offner et al. (2023), Tables 1 and 2.
_M_DWARF = np.sqrt([0.075 * 0.15, 0.15 * 0.30, 0.30 * 0.60])
_SEPARATIONS = np.array([_M_DWARF[0], _M_DWARF[2], np.sqrt(0.75 * 1.25)])
MASS_BREAKS = (*_M_DWARF, 0.6, 0.8, 1.2, 3.5, 6., 6.5, 40.)
# Eqs. 5–15 and 20–23 of Moe & Di Stefano (2017). Other knots move with mass.
# Refine the start of the non-integer inner-orbit power law at x=1.5.
_PERIOD_BREAKS = (1., 1.5, 1.51, 2., 2.5, 3., 3.4, 4., 4.5, 5., 5.5, 5.6, 6.5)
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(12)


def _calibrated_mass(m):
    return np.clip(m, 0.8, 40.)


def inner_limit(m):
    """Zero of the approximate inner-pair probability used by the Moe sampler."""
    return 1.5 + (0.11 * (_calibrated_mass(m) / 10.)**0.56)**(-1. / 1.43)


def upper_primary_mass(x):
    """Largest mass with inner binaries beyond x. The fit freezes above 40."""
    if x < inner_limit(40.):
        return np.inf
    return 10. * (0.11 * (x - 1.5)**1.43)**(-1. / 0.56)


def period_breaks(m):
    return (*_PERIOD_BREAKS, max(1.5, 8. - _calibrated_mass(m)), inner_limit(m))


def mass_breaks(window):
    """Include crossings of the moving period cutoffs with the integration edges."""
    yield from MASS_BREAKS
    for x in (*window, *SUPPORT, *_PERIOD_BREAKS):
        if 1.5 < x < 7.2:
            yield 8. - x
        mass = upper_primary_mass(x)
        if 0.8 < mass < 40.:
            yield mass


def _period_rule(m, window):
    """Composite Gauss–Legendre nodes split at all period-law changes, per mass."""
    lo, hi = window
    fixed = (lo, *(x for x in _PERIOD_BREAKS if lo < x < hi), hi)
    edges = np.broadcast_to(fixed, (*m.shape, len(fixed)))
    moving = np.stack((np.maximum(1.5, 8. - m), inner_limit(m)), axis=-1)
    edges = np.sort(np.concatenate((edges, np.clip(moving, lo, hi)), axis=-1))
    half = 0.5 * np.diff(edges)[..., None]
    x = edges[..., :-1, None] + half * (1. + _NODES)
    return x.reshape(*m.shape, -1), (half * _WEIGHTS).reshape(*m.shape, -1)


def _companion_frequency(m, x):
    """Companions per primary per dex for q > 0.3, before removing outer orbits."""
    logm = np.log10(m)
    short = 0.020 + logm * (0.04 + 0.07 * logm)
    middle = 0.039 + logm * (0.07 + 0.01 * logm)
    wide = 0.078 + logm * (-0.05 + 0.04 * logm)
    return (short + (middle - 0.0126 - short) * np.clip(x - 1., 0., 1.)
            + 0.018 * np.clip(x - 2., 0., 1.4)
            + (wide - middle - 0.0126) * np.clip((x - 3.4) / 2.1, 0., 1.)
            + wide * np.expm1(-0.3 * np.maximum(x - 5.5, 0.)))


def _ratio_parameters(m, x):
    """Slopes below and above q=0.3 and the excess twin fraction above q=0.95."""
    def blend(solar, intermediate, massive):
        return (solar + (intermediate - solar) * np.clip((m - 1.2) / 2.3, 0., 1.)
                + (massive - intermediate) * np.clip((m - 3.5) / 2.5, 0., 1.))

    large = blend(
        -0.5 - 0.3 * np.maximum(x - 5., 0.),
        -0.5 - 0.2 * np.clip(x - 1., 0., 3.5) - 0.4 * np.clip(x - 4.5, 0., 2.),
        -0.5 - 0.9 * np.clip(x - 1., 0., 1.) - 0.3 * np.clip(x - 2., 0., 2.),
    )
    small = blend(
        0.3,
        0.2 - 0.3 * np.clip(x - 2.5, 0., 3.) - 0.2 * np.maximum(x - 5.5, 0.),
        0.1 - 0.15 * np.clip(x - 1., 0., 2.) - 0.5 * np.clip(x - 3., 0., 2.6),
    )
    end = np.maximum(1.5, 8. - m)
    twins = (0.30 - 0.15 * np.log10(m)) * np.clip((end - x) / (end - 1.), 0., 1.)
    return small, large, twins


def _integral(lo, hi, power):
    """Integral of q**power including the logarithmic limit at power = -1."""
    log_width = np.log1p(np.maximum(hi - lo, 0.) / lo)
    return lo**(power + 1.) * log_width * exprel((power + 1.) * log_width)


class _InnerPairs:
    """Joint density before normalization to one effective pair at fixed mass."""

    def __init__(self, m, x):
        # The inner-orbit approximation is from the Moe/COMPAS sampler.
        # Eq. 23 itself counts outer companions as well.
        inner = np.maximum(0., 1. - 0.11 * np.maximum(x - 1.5, 0.)**1.43 * (m / 10.)**0.56)
        freq = inner * _companion_frequency(m, x)
        self.small, self.large, twins = _ratio_parameters(m, x)
        self.large_amp = freq * (1. - twins) / _integral(0.3, 1., self.large)
        self.small_amp = self.large_amp * 0.3**(self.large - self.small)
        self.twin_amp = freq * twins / 0.05

    def density(self, q):
        return (np.where(q < 0.3, self.small_amp * q**self.small, self.large_amp * q**self.large)
                + np.where(q >= 0.95, self.twin_amp, 0.))

    def moment(self, lo, hi, order):
        return (self.small_amp * _integral(lo, np.minimum(hi, 0.3), self.small + order)
                + self.large_amp * _integral(np.maximum(lo, 0.3), hi, self.large + order)
                + self.twin_amp * _integral(np.maximum(lo, 0.95), hi, order))


def _dwarf_parameters(m, q):
    """Transform the measured separation law to log period with the actual total mass."""
    logm = np.log10(m)
    # Table 1 gives gamma_trunc at 1–100 au for the two higher M-dwarf
    # bins only. Extend the nearest fit across the unmeasured late-M bin.
    gamma = np.interp(logm, np.log10(_M_DWARF[1:]), [0.7, 0.1])
    center = np.interp(logm, np.log10(_SEPARATIONS), np.log10([4., 25., 40.]))
    sigma = np.interp(logm, np.log10(_SEPARATIONS), [0.7, 1.3, 1.5])
    mu = np.log10(day_per_year) + 1.5 * center - 0.5 * np.log10(m * (1. + q))
    return gamma, mu, 1.5 * sigma


def _dwarf_moment(m, lo, hi, window, order, point):
    half = 0.5 * (hi - lo)
    q = lo[..., None] + half[..., None] * (1. + _NODES)
    slope, mu, sigma = _dwarf_parameters(m[..., None], q)
    a, b = window
    fraction = ndtr((b - mu) / sigma) - ndtr((a - mu) / sigma)
    return np.where(point, 0.5, half) * np.sum(_WEIGHTS * q**(slope + order) * fraction, axis=-1)


def _inner_moment(m, lo, hi, window, order, point):
    m = _calibrated_mass(m)
    x, weights = _period_rule(m, window)
    pairs = _InnerPairs(m[..., None], x)
    values = pairs.moment(lo[..., None], hi[..., None], order)
    if np.any(point):
        values = np.where(point[..., None], pairs.density(1.), values)
    return np.sum(weights * values, axis=-1)


class JointDistribution:
    """Normalize each branch before blending. Supports scalar or vector primary mass."""

    def __init__(self, mass, mass_min):
        self.mass = np.asarray(mass, dtype=float)
        self.floor = np.clip(mass_min / self.mass, 0.1, 1.)
        self.blend = np.clip(np.log(self.mass / 0.6) / np.log(0.8 / 0.6), 0., 1.)
        # At the exact stellar floor q=1 is a point mass.
        point = self.floor == 1.
        self.dwarf = self.inner = 0.
        if np.any(self.blend < 1.):
            self.dwarf = (1. - self.blend) / _dwarf_moment(self.mass, self.floor, 1., SUPPORT, 0, point)
        if np.any(self.blend > 0.):
            self.inner = self.blend / _inner_moment(self.mass, self.floor, np.ones_like(self.mass), SUPPORT, 0, point)

    def moment(self, lo, hi, window=SUPPORT, order=0):
        """Probability or first raw q moment in the intersection of both cuts."""
        point = (self.floor == 1.) & (lo <= 1.) & (hi >= 1.)
        lo = np.clip(lo, self.floor, 1.)
        hi = np.clip(hi, lo, 1.)
        value = np.zeros_like(lo)
        if np.any(self.dwarf):
            value += self.dwarf * _dwarf_moment(self.mass, lo, hi, window, order, point)
        if np.any(self.inner):
            value += self.inner * _inner_moment(self.mass, lo, hi, window, order, point)
        return value

    def q_density(self, q, window):
        """Integrate over log period, for one primary or one row of q per primary."""
        q = np.asarray(q, dtype=float)
        value = np.zeros_like(q)
        # Broadcast primary quantities along the last (mass-ratio) axis.
        batch = self.mass.ndim > 0
        m = self.mass[..., None] if batch else self.mass
        if np.any(self.dwarf):
            gamma, mu, sigma = _dwarf_parameters(m, q)
            a, b = window
            weight = self.dwarf[..., None] if batch else self.dwarf
            value += weight * q**gamma * (ndtr((b - mu) / sigma) - ndtr((a - mu) / sigma))
        if np.any(self.inner):
            x, weights = _period_rule(_calibrated_mass(self.mass), window)
            if batch:
                x, weights = x[..., None, :], weights[..., None, :]
            pairs = _InnerPairs(_calibrated_mass(m)[..., None], x)
            weight = self.inner[..., None] if batch else self.inner
            value += weight * np.sum(weights * pairs.density(q[..., None]), axis=-1)
        return value

    def period_probability(self, q, window):
        """P(window | M1, q), normalized before any user selection."""
        return self.q_density(q, window) / self.q_density(q, SUPPORT)

    def mixed_probability(self, ratio, lo, hi, window):
        """Integrate an analytic q law times the conditional period acceptance.

        Integrate in q**k where the analytic law is uniform. Split the integral
        at the change of slope and the twin excess. The analytic probability
        includes the full q support, even when the period law excludes q < 0.1.
        """
        lower = np.maximum(self.floor, lo)
        selected = ratio.probability(self.mass, lo * self.mass, hi * self.mass)
        if window == SUPPORT:
            return selected
        k = ratio.power
        left = lower**k
        right = np.maximum(lower, hi)**k
        edges = np.clip(np.array([0., .3, .95, 1.])**k, left[:, None], right[:, None])
        half = .5 * np.diff(edges, axis=1)
        nodes = edges[:, :-1, None] + half[:, :, None] * (1. + _NODES)
        q = nodes.reshape(len(self.mass), -1)**(1. / k)
        acceptance = self.period_probability(q, window).reshape(nodes.shape)
        integral = (half * (acceptance @ _WEIGHTS)).sum(axis=1)
        mean = np.divide(integral, right - left, out=acceptance[:, 0, 0].copy(), where=right > left)
        return selected * mean

    def density(self, q, x):
        """Joint density on the model support for a single primary, before user cuts."""
        q, x = np.asarray(q, dtype=float), np.asarray(x, dtype=float)
        valid = (q >= self.floor) & (q <= 1.) & (x >= SUPPORT[0]) & (x <= SUPPORT[1])
        q = np.clip(q, self.floor, 1.)
        x = np.clip(x, *SUPPORT)
        value = 0.
        if self.dwarf:
            gamma, mu, sigma = _dwarf_parameters(self.mass, q)
            value += self.dwarf * q**gamma * np.exp(-0.5 * ((x - mu) / sigma)**2) / (np.sqrt(2. * np.pi) * sigma)
        if self.inner:
            value += self.inner * _InnerPairs(_calibrated_mass(self.mass), x).density(q)
        return np.where(valid, value, 0.)


def mass_knots(imf, window, q_range=()):
    """Split at IMF breaks, fit changes and the stellar floor crossing each q cut."""
    yield from imf.breaks
    yield from mass_breaks(window)
    yield 100.
    for q in (0.1, 0.3, 0.95, *q_range):
        if 0. < q < 1.:
            mass = imf.mass_min / q
            yield mass
            # A cut near q=1 can vary rapidly just above the stellar floor.
            gap = mass - imf.mass_min
            while 0. < gap < imf.mass_min:
                gap *= 4.
                yield imf.mass_min + gap


def ratio_grid(law, lo, hi, window, count, rng, *, ratio=None):
    """Draw q conditional on a period cut and the chosen mass-ratio model."""
    def density(log_q):
        q = np.exp(log_q)
        if ratio is None:
            return q * law.q_density(q, window)
        return q**ratio.power * law.period_probability(q, window)

    nodes, weights = draw_cells(density, np.log([lo, hi]), count, np.log([0.3, 0.95]), rng)
    q = np.clip(np.exp(nodes[0]), lo, hi)
    if rng is None and count > 1:
        q[0], q[-1] = lo, hi
    return q, _conditional_weights(weights)[0]


def _conditional_weights(weights):
    totals = weights.sum(axis=1, keepdims=True)
    if np.any(totals <= 0.):
        raise ValueError("No resolvable probability within the popkin2026 grid cell")
    return weights / totals


def period_window(period_range):
    """Convert a physical period interval in days to the joint law's coordinate."""
    if period_range is None:
        return SUPPORT
    a, b = map(float, period_range)
    if not 10.**SUPPORT[0] <= a < b <= 10.**SUPPORT[1]:
        raise ValueError(f"popkin2026 log10_period_range must be within {SUPPORT}")
    return np.log10(a), np.log10(b)


def period_grid(law, q, window, n, rng, *, retain_cut=False):
    """Draw periods at fixed q. Full grids already carry the cut in the primary weight."""
    x, weights = draw_cells(lambda x: law.density(q[:, None], x), window, n,
                            period_breaks(law.mass), rng)
    weights = _conditional_weights(weights)
    if retain_cut and (window[0] > SUPPORT[0] or window[1] < min(SUPPORT[1], inner_limit(law.mass))):
        retained = law.period_probability(q, window)
        weights *= retained[:, None]
    return 10.**x, weights
