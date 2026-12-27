"""Optional low-q population of stellar companions. See docs/low_q.md.

One effective pair per primary. Count systems with a detected high-q
companion first. The empirical extension models the remaining systems
with only lower-q companions. All fractions are per primary unless noted.
"""

import numpy as np
from scipy.special import expit, ndtr

from .popkin2026 import SUPPORT, inner_limit
from .sampling import draw_cells, grid_cells

BOUNDARY = 0.1
CLOSE_MIN = 0.06  # Lower edge of the OGLE sensitivity window.
MASS_KNOTS = (1.25, 1.6, 2.3, 3.5, 5.)
# Working parameters fitted in validation/population/calibrate_low_q.py.
_RATE_A, _RATE_B = .605, 7.24
_WIDE = (3.40, 2.00)
_CLOSE = (.70, .23)
_CLOSE_SHARE = .576


def _ramp(mass, a, b):
    return np.clip(np.log(mass / a) / np.log(b / a), 0., 1.)


def offner_fraction(masses):
    """POPKIN sigmoid through the nine mass bins of Offner et al. (2023), Table 1."""
    low, high = 0.176239015814, 0.972466594821
    slope, log_turnover = 3.228083957147, 0.157290289344
    return low + (high - low) * expit(slope * (np.log10(masses) - log_turnover))


def components(mass, minimum):
    """Return reference fractions of high-q and low-only systems."""
    mass = np.asarray(mass, dtype=float)
    reference = offner_fraction(mass)
    width = np.where(mass > 10. * minimum, BOUNDARY - minimum / mass, 0.)
    rate = _RATE_A + (_RATE_B - _RATE_A) * _ramp(mass, 2.3, 3.5)
    # Width goes to zero where the stellar floor reaches q=0.1.
    extra = (1. - reference) * -np.expm1(-rate * width)
    # FGKM includes low-mass stellar companions. OBA counts q >= 0.1.
    high = reference - (1. - _ramp(mass, 1.25, 1.6)) * extra
    return high, extra


def share(mass, minimum):
    """Conditional fraction among all effective binaries at this M1."""
    high, low = components(mass, minimum)
    return low / (high + low)


def interval(mass, minimum, lower, upper):
    """Probability of the q cut within the flat low branch only."""
    floor = minimum / np.asarray(mass, dtype=float)
    width = BOUNDARY - floor
    selected = np.maximum(0., np.minimum(upper, BOUNDARY) - np.maximum(floor, lower))
    return np.divide(selected, width, out=np.zeros_like(width), where=width > 0.)


def _terms(mass, close_allowed):
    close = _CLOSE_SHARE * _ramp(mass, 2.3, 5.) * close_allowed
    xmax = np.minimum(SUPPORT[1], inner_limit(mass))
    for fraction, (mu, sigma) in ((close, _CLOSE), (1. - close, _WIDE)):
        norm = ndtr((xmax - mu) / sigma) - ndtr((SUPPORT[0] - mu) / sigma)
        yield fraction / norm, mu, sigma, xmax


def period_probability(mass, window, *, close_allowed):
    """Fraction of low-q POPKIN orbits passing a log10(P/day) window."""
    lo, hi = window
    result = 0.
    for scale, mu, sigma, xmax in _terms(mass, close_allowed):
        a = (lo - mu) / sigma
        b = (np.maximum(lo, np.minimum(hi, xmax)) - mu) / sigma
        area = ndtr(-a) - ndtr(-b) if a > 0. else ndtr(b) - ndtr(a)
        result = result + scale * area
    return result


def selected_probability(mass, minimum, lower, upper, window):
    """Average the period selection over the two q intervals exactly."""
    if window == SUPPORT:
        return interval(mass, minimum, lower, upper)
    below = interval(mass, minimum, lower, min(upper, CLOSE_MIN))
    above = interval(mass, minimum, max(lower, CLOSE_MIN), upper)
    return (below * period_probability(mass, window, close_allowed=False)
            + above * period_probability(mass, window, close_allowed=True))


def period_grid(mass, companions, window, count, rng):
    """Conditional periods and weights normalized within the selected window."""
    close_allowed = np.atleast_1d(companions) >= mass * CLOSE_MIN
    terms = tuple(_terms(mass, close_allowed[:, None]))

    def density(x):
        pdf = sum(scale / sigma * np.exp(-.5 * ((x - mu) / sigma)**2)
                  for scale, mu, sigma, _ in terms)
        return pdf

    # Resolve the narrow component even on a single-cell grid.
    x, weights = draw_cells(density, window, count, (.5, .8, 1.1, 1.5, 2., 3., 5.), rng)
    return 10.**x, weights / weights.sum(axis=1, keepdims=True)


def companion_grid(mass, lower, upper, count, rng, window=SUPPORT):
    """Flat in M2 before cuts. Integrate and invert the selected two-piece CDF."""
    end = min(upper, np.nextafter(np.nextafter(BOUNDARY * mass, 0.), 0.))
    if upper == CLOSE_MIN * mass:
        end = np.nextafter(upper, 0.)
    if upper <= lower * (1. + 1.e-14):
        return np.full(count, end), np.full(count, 1. / count)
    nodes, edges = grid_cells(np.log(lower), np.log(upper), count, rng is not None)
    boundaries = np.exp(edges)
    boundaries[0], boundaries[-1] = lower, upper
    cut = np.clip(CLOSE_MIN * mass, lower, upper)
    left = right = 1.
    if window != SUPPORT:
        left = period_probability(mass, window, close_allowed=False)
        right = period_probability(mass, window, close_allowed=True)
    area = (cut - lower) * left
    cumulative = (np.minimum(boundaries, cut) - lower) * left + np.maximum(boundaries - cut, 0.) * right
    if rng is None:
        values = np.exp(nodes)
        if count > 1:
            values[0], values[-1] = lower, upper
    else:
        u = rng.uniform(cumulative[:-1], cumulative[1:])
        values = np.where(u < area, lower + u / left, cut + (u - area) / right)
    return np.clip(values, lower, end), np.diff(cumulative) / cumulative[-1]
