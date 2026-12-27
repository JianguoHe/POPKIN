"""One-dimensional cell geometry, integrated probabilities and stratified sampling."""

import numpy as np
from numpy.polynomial import legendre
from scipy.integrate import quad
from scipy.optimize import brentq


def grid_cells(lower, upper, n, jitter):
    """Return nodes and cell edges in the chosen coordinate, before any random draw."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
        raise ValueError("Grid boundaries must be finite and increasing")
    if jitter or n == 1:
        edges = np.linspace(lower, upper, n + 1)
        return (edges[:-1] + edges[1:]) * 0.5, edges
    points = np.linspace(lower, upper, n)
    edges = np.r_[lower, (points[:-1] + points[1:]) * 0.5, upper]
    return points, edges


def _adaptive_cell(pdf, left, right, breaks, quantile):
    """Integrate in the density's coordinate and optionally invert its conditional CDF."""
    def integral(x):
        if x <= left:
            return 0.
        cuts = [b for b in breaks if left < b < x]
        return quad(pdf, left, x, points=cuts, epsabs=1.e-16, epsrel=1.e-11)[0]

    weight = integral(right)
    if quantile is None or weight == 0.:
        return weight, None
    target = quantile * weight
    point = brentq(lambda x: integral(x) - target, left, right, xtol=1.e-14)
    return weight, point


def sample_1d_distribution(
        pdf, value_range, n, *, sample_space="linear", pdf_space="linear",
        normalization_range=None, seed=None, jitter=False,
):
    """Sample a scalar density in linear, ln or log10 coordinates.

    Both ranges are physical. Cells are spaced in sample_space. Transform
    their boundaries to pdf_space before integrating, so no Jacobian is
    needed. Jitter draws from the density conditional on each cell. Fixed
    nodes include the endpoints for n > 1. With normalization_range the
    weights retain the probability of the selected subrange.
    """
    lower, upper = map(float, value_range)
    support = (lower, upper) if normalization_range is None else tuple(map(float, normalization_range))
    if not np.isfinite(support).all() or not support[0] <= lower < upper <= support[1]:
        raise ValueError("value_range must lie inside a finite normalization_range")
    transforms = {"linear": (np.asarray, np.asarray), "ln": (np.log, np.exp),
                  "log10": (np.log10, lambda x: 10. ** x)}
    if sample_space not in transforms or pdf_space not in transforms:
        raise ValueError("sample_space and pdf_space must be 'linear', 'ln' or 'log10'")
    if support[0] <= 0. and (sample_space != "linear" or pdf_space != "linear"):
        raise ValueError("Logarithmic coordinates require positive physical bounds")

    def density(x):
        value = np.asarray(pdf(x))
        if value.ndim != 0 or not np.isfinite(value) or value < 0.:
            raise ValueError("pdf must return a finite non-negative scalar")
        return float(value)

    transform, physical = transforms[sample_space]
    coordinate, inverse = transforms[pdf_space]
    nodes, edges = grid_cells(*transform([lower, upper]), n, jitter)
    points = physical(nodes)
    boundaries = physical(edges)
    boundaries[0], boundaries[-1] = lower, upper
    edges = coordinate(boundaries)
    weights = np.empty(n)
    rng = np.random.default_rng(seed) if jitter else None
    for i in range(n):
        quantile = rng.random() if jitter else None
        weights[i], draw = _adaptive_cell(density, edges[i], edges[i + 1], (), quantile)
        if draw is not None:
            points[i] = inverse(draw)
    if not jitter and n > 1:
        points[0], points[-1] = lower, upper
    denominator = weights.sum()
    if not np.isfinite(denominator) or denominator <= 0.:
        raise ValueError("The integrated pdf over value_range must be finite and positive")
    if normalization_range is not None:
        denominator = quad(density, *coordinate(support))[0]
        if not np.isfinite(denominator) or denominator <= 0.:
            raise ValueError("The integrated pdf over normalization_range must be finite and positive")
    return np.column_stack((points, weights / denominator))


# Compare two quadrature orders before using the fast vectorized path.
_COARSE = np.polynomial.legendre.leggauss(6)
_FINE = np.polynomial.legendre.leggauss(12)


def _integrate_cells(density, left, right, rule=_FINE):
    nodes, coefficients = rule
    half = 0.5 * (right - left)
    x = left[:, None] + half[:, None] * (1. + nodes)
    values = density(x.ravel()).reshape(x.shape)
    return half * np.sum(values * coefficients, axis=1)


def sample_mass_cells(density, mass_range, n, *, breaks, jitter, rng):
    """Integrate the selected system density per ln(mass) and draw inside its cells."""
    lower, upper = map(float, mass_range)
    points, edges = grid_cells(np.log(lower), np.log(upper), n, jitter)
    left, right = edges[:-1], edges[1:]
    cuts = [np.log(m) for m in breaks if lower < m < upper]
    # A companion cut close to the IMF minimum can change rapidly enough
    # to need adaptive integration even inside a narrow log-mass cell.
    probabilities = _integrate_cells(density, left, right)
    coarse = _integrate_cells(density, left, right, _COARSE)
    smooth = np.isclose(coarse, probabilities, rtol=1.e-11, atol=0.)
    for cut in cuts:
        smooth &= (left >= cut) | (right <= cut)

    draws = rng.random(n) if jitter else None
    if jitter and smooth.any():
        # Invert the local CDF without subtracting two nearly equal global
        # CDF values in the high-mass tail. Bisection scales to large grids.
        start, end = left[smooth], right[smooth]
        lo, hi = start, end
        target = draws[smooth] * probabilities[smooth]
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            above = _integrate_cells(density, start, mid) >= target
            lo, hi = np.where(above, lo, mid), np.where(above, mid, hi)
        points[smooth] = 0.5 * (lo + hi)

    for i in np.flatnonzero(~smooth):
        quantile = draws[i] if jitter else None
        probabilities[i], draw = _adaptive_cell(density, left[i], right[i], cuts, quantile)
        if draw is not None:
            points[i] = draw
    masses = np.clip(np.exp(points), lower, upper)
    if not jitter and n > 1:
        masses[0], masses[-1] = lower, upper
    return masses, probabilities


# Integrate the polynomial through the Gauss nodes once. Each new cell
# needs just its density samples to evaluate the local, normalized CDF.
_U, _W = _FINE
_ORDER = len(_U)
_ANTIDERIVATIVE = legendre.legint(np.linalg.inv(legendre.legvander(_U, _ORDER - 1)), lbnd=-1.)


def _segments(edges, breaks):
    cuts = sorted(set(v for v in breaks if edges[0] < v < edges[-1]))
    split = np.unique(np.r_[edges, cuts])
    half = np.diff(split) / 2.
    x = split[:-1, None] + half[:, None] * (1. + _U)
    return split, half, x


def draw_cells(density, bounds, count, breaks, rng):
    """Integrate per cell, splitting at model knots. Leading dimensions are batches."""
    nodes, edges = grid_cells(*bounds, count, rng is not None)
    split, half, x = _segments(edges, breaks)
    values = density(x.ravel()).reshape(-1, len(half), _ORDER)
    areas = (values @ _W) * half
    starts = np.searchsorted(split, edges)
    weights = np.add.reduceat(areas, starts[:-1], axis=1)
    if np.any(weights < 0.) or not np.isfinite(weights).all():
        raise ValueError("Invalid cell probabilities")
    if rng is None:
        return np.broadcast_to(nodes, weights.shape), weights

    # Locate the segment containing each draw without subtracting global
    # cumulative probabilities in the tails.
    target = weights * rng.random(weights.shape)
    chosen = np.broadcast_to(starts[:-1], weights.shape).copy()
    for col in np.flatnonzero(np.diff(starts) > 1):
        for j in range(starts[col], starts[col + 1] - 1):
            advance = (chosen[:, col] == j) & (target[:, col] >= areas[:, j])
            chosen[advance, col] += 1
            target[advance, col] -= areas[advance, j]

    coefficients = values[np.arange(len(values))[:, None], chosen] @ _ANTIDERIVATIVE.T
    coefficients = np.moveaxis(coefficients, -1, 0)
    target /= half[chosen]
    left, right = -np.ones_like(target), np.ones_like(target)
    for _ in range(43):
        mid = (left + right) / 2.
        below = legendre.legval(mid, coefficients, tensor=False) < target
        left, right = np.where(below, mid, left), np.where(below, right, mid)
    return split[chosen] + half[chosen] * (1. + (left + right) / 2.), weights


def integrate_piecewise(density, bounds, breaks):
    """Integrate a vectorized density over intervals separated by model knots."""
    _, half, x = _segments(bounds, breaks)
    values = density(x.ravel()).reshape(x.shape)
    return float(half @ (values @ _W))
