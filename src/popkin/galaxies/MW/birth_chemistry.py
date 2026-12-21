"""Birth metallicity distributions for the Milky Way model.

The disk MDFs use Imig et al. (2025) fits, with linear density amplitudes
and cylindrical volume weights, normalized independently in each age and
alpha window. The Gaussian-copula correlations use sequence-specific birth
slopes calibrated on orbit replays with Ratcliffe et al. (2025, Fig. 5) as a
prior. The 0–1 Gyr low-alpha window uses a Gaussian at fixed birth radius,
and the central tracer inherits abundances from the oldest high-alpha
parent. See tests/test_galaxies/Disk_Imig_Chemical_Calibration.py.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property, lru_cache
from numbers import Real

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri, roots_legendre

from popkin.config import controls_default

SOLAR_Z = 0.0142
_YOUNG_SCATTER = 0.05  # dex, adopted in the POPKIN model


def _normal_interval(lower, upper):
    """Use the nearer tail to avoid subtracting CDF values that round to one."""
    reflect = lower > 0.
    lo = np.where(reflect, -upper, lower)
    hi = np.where(reflect, -lower, upper)
    start = ndtr(lo)
    return start, ndtr(hi) - start


def _sample_truncated_normal(lower, upper, rng):
    start, probability = _normal_interval(lower, upper)
    q = start + probability * rng.random(probability.shape)
    score = ndtri(np.clip(q, np.nextafter(0., 1.), np.nextafter(1., 0.)))
    return np.clip(np.where(lower > 0., -score, score), lower, upper)


class YoungDiskMetallicity:
    """Joint radius and [M/H] distribution for the 0–1 Gyr low-alpha disk.

    At fixed R, m has mean gradient * (R/kpc - 8) and a 0.05 dex scatter.
    The input radial CDF is linear within each histogram bin.
    """

    def __init__(self, edges, probabilities, gradient=None):
        if gradient is None:
            gradient = controls_default.milky_way_birth_metallicity_gradients["low_alpha_disk"][0., 1.]
        self.gradient = gradient
        keep = probabilities > 0.
        self._lower = edges[:-1][keep]
        self._width = np.diff(edges)[keep]
        self._mass = probabilities[keep] / probabilities[keep].sum()
        self._mean_lower = self._mean(self._lower)
        self._mean_upper = self._mean(self._lower + self._width)
        # Three Gauss–Legendre nodes per radius bin integrate the metallicity
        # selection, including when the interval is wholly in a normal tail.
        nodes, weights = np.polynomial.legendre.leggauss(3)
        radii = self._lower[:, None] + self._width[:, None] * (nodes + 1.) / 2.
        self._mean_nodes = self._mean(radii).ravel()
        self._node_mass = (self._mass[:, None] * weights / 2.).ravel()

    def _mean(self, radius):
        return self.gradient * (radius - 8.)

    def probability_between(self, lower, upper):
        """Integrate the probability in an [M/H] interval over birth radius."""
        lo, hi = np.broadcast_arrays(lower, upper)
        result = np.empty(lo.size)
        lo_flat, hi_flat = lo.ravel(), hi.ravel()
        for start in range(0, lo.size, 128):
            rows = slice(start, start + 128)
            a = (lo_flat[rows, None] - self._mean_nodes) / _YOUNG_SCATTER
            b = (hi_flat[rows, None] - self._mean_nodes) / _YOUNG_SCATTER
            _, mass = _normal_interval(a, b)
            result[rows] = np.maximum(mass, 0.) @ self._node_mass
        return result.reshape(lo.shape)

    def _radius_bin_density(self, mh):
        # Integrating the Gaussian likelihood over a uniform radial bin
        # gives a difference of normal CDFs, with scale sigma_m / |gradient|.
        a = (mh[:, None] - self._mean_lower) / _YOUNG_SCATTER
        b = (mh[:, None] - self._mean_upper) / _YOUNG_SCATTER
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        _, likelihood = _normal_interval(lo, hi)
        return a, lo, hi, likelihood * (self._mass / self._width / abs(self.gradient))

    def metallicity_pdf(self, Z):
        """Marginal probability density per unit Z."""
        Z = np.asarray(Z)
        mh = np.log10(Z.ravel() / SOLAR_Z)
        if self.gradient == 0.:
            return np.exp(-0.5 * (mh / _YOUNG_SCATTER)**2).reshape(Z.shape) / (
                np.sqrt(2. * np.pi) * _YOUNG_SCATTER * np.log(10.) * Z
            )
        density = np.empty(mh.size)
        for start in range(0, mh.size, 128):
            rows = slice(start, start + 128)
            _, _, _, bins = self._radius_bin_density(mh[rows])
            density[rows] = bins.sum(axis=1)
        return density.reshape(Z.shape) / (np.log(10.) * Z)

    def sample_radius(self, Z, rng):
        """Draw R conditional on a supplied birth metallicity for each system."""
        if self.gradient == 0.:
            index = rng.choice(len(self._mass), size=len(Z), p=self._mass)
            return self._lower[index] + self._width[index] * rng.random(len(Z))
        mh = np.log10(Z / SOLAR_Z)
        radius = np.empty_like(mh)
        for start in range(0, len(mh), 128):
            rows = slice(start, start + 128)
            a, lo, hi, bins = self._radius_bin_density(mh[rows])
            cumulative = np.cumsum(bins, axis=1)
            total = cumulative[:, -1]
            q = np.minimum(rng.random(len(total)) * total, np.nextafter(total, 0.))
            index = (q[:, None] >= cumulative).sum(axis=1)
            take = np.arange(len(index)), index
            score = _sample_truncated_normal(lo[take], hi[take], rng)
            radius[rows] = self._lower[index] - (_YOUNG_SCATTER / self.gradient) * (score - a[take])
        return radius

    def sample_births(self, size, rng, lower_Z, upper_Z):
        """Draw (Z, R) conditioned on the configured metallicity interval."""
        lo, hi = np.log10(np.asarray([lower_Z, upper_Z]) / SOLAR_Z)
        # The interval probability is largest when the Gaussian mean is at
        # the interval midpoint. Bound it separately within each radial bin
        # so even a rare metallicity cut can be sampled efficiently.
        best_mean = np.clip((lo + hi) / 2., np.minimum(self._mean_lower, self._mean_upper),
                            np.maximum(self._mean_lower, self._mean_upper))
        _, ceiling = _normal_interval((lo - best_mean) / _YOUNG_SCATTER,
                                      (hi - best_mean) / _YOUNG_SCATTER)
        proposal = self._mass * ceiling
        if proposal.sum() <= 0.:
            raise ValueError("No metallicity probability inside the configured Milky Way range")
        proposal /= proposal.sum()
        radius = np.empty(size)
        filled = 0
        while filled < size:
            index = rng.choice(len(proposal), size=size - filled, p=proposal)
            candidate = self._lower[index] + self._width[index] * rng.random(len(index))
            mean = self._mean(candidate)
            _, mass = _normal_interval((lo - mean) / _YOUNG_SCATTER, (hi - mean) / _YOUNG_SCATTER)
            accepted = candidate[rng.random(len(index)) * ceiling[index] < mass]
            radius[filled:filled + len(accepted)] = accepted
            filled += len(accepted)
        mean = self._mean(radius)
        mh = mean + _YOUNG_SCATTER * _sample_truncated_normal(
            (lo - mean) / _YOUNG_SCATTER, (hi - mean) / _YOUNG_SCATTER, rng,
        )
        return np.clip(SOLAR_Z * 10.**mh, lower_Z, upper_Z), radius

# Each entry stores only ([M/H]_lo, [M/H]_hi, probability mass).
_MDF_TABLE = {
    ('high_alpha_disk', 3.0, 5.0): (
        (-0.7, -0.6, 0.1064883789),
        (-0.6, -0.5, 0.1239586592),
        (-0.5, -0.4, 0.1639760072),
        (-0.4, -0.3, 0.1581728146),
        (-0.3, -0.2, 0.2059092019),
        (-0.2, -0.1, 0.1236380629),
        (-0.1, -0.0, 0.1178568753),
    ),
    ('high_alpha_disk', 5.0, 7.0): (
        (-0.9, -0.8, 0.005685853086),
        (-0.8, -0.7, 0.02961665929),
        (-0.7, -0.6, 0.05402049741),
        (-0.6, -0.5, 0.06108956021),
        (-0.5, -0.4, 0.0667133391),
        (-0.4, -0.3, 0.07177354303),
        (-0.3, -0.2, 0.1001625975),
        (-0.2, -0.1, 0.1464601888),
        (-0.1, -0.0, 0.2123286181),
        (-0.0, 0.1, 0.1629242477),
        (0.1, 0.2, 0.07728166678),
        (0.2, 0.3, 0.01194322911),
    ),
    ('high_alpha_disk', 7.0, 9.0): (
        (-1.0, -0.9, 0.006433713475),
        (-0.9, -0.8, 0.01825234981),
        (-0.8, -0.7, 0.0372437663),
        (-0.7, -0.6, 0.07127674637),
        (-0.6, -0.5, 0.08342741462),
        (-0.5, -0.4, 0.1021044813),
        (-0.4, -0.3, 0.1258575824),
        (-0.3, -0.2, 0.1514665069),
        (-0.2, -0.1, 0.1456391503),
        (-0.1, -0.0, 0.1278942589),
        (-0.0, 0.1, 0.08194440937),
        (0.1, 0.2, 0.03806468987),
        (0.2, 0.3, 0.01039493033),
    ),
    ('high_alpha_disk', 9.0, 11.0): (
        (-1.0, -0.9, 0.007014712371),
        (-0.9, -0.8, 0.01678369768),
        (-0.8, -0.7, 0.04131491058),
        (-0.7, -0.6, 0.08844367652),
        (-0.6, -0.5, 0.1102816307),
        (-0.5, -0.4, 0.1408431498),
        (-0.4, -0.3, 0.1693772417),
        (-0.3, -0.2, 0.173707564),
        (-0.2, -0.1, 0.1221483837),
        (-0.1, -0.0, 0.07257525545),
        (-0.0, 0.1, 0.03944034205),
        (0.1, 0.2, 0.01479212099),
        (0.2, 0.3, 0.003277314366),
    ),
    ('high_alpha_disk', 11.0, 13.0): (
        (-1.0, -0.9, 0.00637931828),
        (-0.9, -0.8, 0.01503137921),
        (-0.8, -0.7, 0.05359975161),
        (-0.7, -0.6, 0.1018024193),
        (-0.6, -0.5, 0.143056441),
        (-0.5, -0.4, 0.1719104539),
        (-0.4, -0.3, 0.1853270231),
        (-0.3, -0.2, 0.1679702131),
        (-0.2, -0.1, 0.0935040541),
        (-0.1, -0.0, 0.03587624348),
        (-0.0, 0.1, 0.01927247733),
        (0.1, 0.2, 0.006270225459),
    ),
    ('low_alpha_disk', 1.0, 3.0): (
        (-0.7, -0.6, 0.005425482199),
        (-0.6, -0.5, 0.01685102104),
        (-0.5, -0.4, 0.03558476727),
        (-0.4, -0.3, 0.05902824357),
        (-0.3, -0.2, 0.08181711139),
        (-0.2, -0.1, 0.1060272075),
        (-0.1, -0.0, 0.1106835737),
        (-0.0, 0.1, 0.1296661002),
        (0.1, 0.2, 0.1668403297),
        (0.2, 0.3, 0.1555595543),
        (0.3, 0.4, 0.1192018391),
        (0.4, 0.5, 0.01331477002),
    ),
    ('low_alpha_disk', 3.0, 5.0): (
        (-0.7, -0.6, 0.004674103234),
        (-0.6, -0.5, 0.01599439887),
        (-0.5, -0.4, 0.03306249049),
        (-0.4, -0.3, 0.04479025132),
        (-0.3, -0.2, 0.05193727967),
        (-0.2, -0.1, 0.05523948547),
        (-0.1, -0.0, 0.05842667866),
        (-0.0, 0.1, 0.09213323939),
        (0.1, 0.2, 0.1520718907),
        (0.2, 0.3, 0.2375619955),
        (0.3, 0.4, 0.2095883452),
        (0.4, 0.5, 0.0445198415),
    ),
    ('low_alpha_disk', 5.0, 7.0): (
        (-0.7, -0.6, 0.001504139252),
        (-0.6, -0.5, 0.00896433611),
        (-0.5, -0.4, 0.02257419006),
        (-0.4, -0.3, 0.02889285895),
        (-0.3, -0.2, 0.03824720287),
        (-0.2, -0.1, 0.05258916622),
        (-0.1, -0.0, 0.07214411149),
        (-0.0, 0.1, 0.1278637383),
        (0.1, 0.2, 0.1987775502),
        (0.2, 0.3, 0.2129616836),
        (0.3, 0.4, 0.1778114635),
        (0.4, 0.5, 0.05766955942),
    ),
    ('low_alpha_disk', 7.0, 9.0): (
        (-0.7, -0.6, 0.0007701482246),
        (-0.6, -0.5, 0.006417702397),
        (-0.5, -0.4, 0.01518106747),
        (-0.4, -0.3, 0.02028622477),
        (-0.3, -0.2, 0.03431979424),
        (-0.2, -0.1, 0.05614052239),
        (-0.1, -0.0, 0.09758135058),
        (-0.0, 0.1, 0.1471935443),
        (0.1, 0.2, 0.2138455282),
        (0.2, 0.3, 0.2306783808),
        (0.3, 0.4, 0.153610352),
        (0.4, 0.5, 0.02397538469),
    ),
    ('low_alpha_disk', 9.0, 11.0): (
        (-0.6, -0.5, 0.009227197214),
        (-0.5, -0.4, 0.01880560488),
        (-0.4, -0.3, 0.02360165008),
        (-0.3, -0.2, 0.03843835787),
        (-0.2, -0.1, 0.07067518783),
        (-0.1, -0.0, 0.1347340055),
        (-0.0, 0.1, 0.1678300074),
        (0.1, 0.2, 0.2157185131),
        (0.2, 0.3, 0.2069460319),
        (0.3, 0.4, 0.1140234442),
    ),
    ('low_alpha_disk', 11.0, 13.0): (
        (-0.6, -0.5, 0.009452025473),
        (-0.5, -0.4, 0.01707638182),
        (-0.4, -0.3, 0.0194487382),
        (-0.3, -0.2, 0.03175835842),
        (-0.2, -0.1, 0.06721290871),
        (-0.1, -0.0, 0.1439322326),
        (-0.0, 0.1, 0.236342138),
        (0.1, 0.2, 0.2095133336),
        (0.2, 0.3, 0.1635823042),
        (0.3, 0.4, 0.1016815791),
    ),
}


@dataclass(frozen=True)
class MetallicityMarginal:
    """Piecewise-uniform probability density in [M/H], plus copula rho."""

    bins: np.ndarray
    probabilities: np.ndarray
    rho: float

    def __post_init__(self):
        bins = np.asarray(self.bins, dtype=float)
        probabilities = np.asarray(self.probabilities, dtype=float)
        if (bins.ndim != 2 or bins.shape[1] != 2 or probabilities.shape != (len(bins),)
                or len(bins) == 0 or np.any(~np.isfinite(bins))
                or np.any(~np.isfinite(probabilities)) or np.any(probabilities < 0)
                or np.any(bins[:, 1] <= bins[:, 0])
                or np.any(bins[1:, 0] < bins[:-1, 1])
                or not np.isfinite(self.rho) or abs(self.rho) >= 1):
            raise ValueError("Invalid metallicity marginal or Gaussian-copula correlation")
        total = probabilities.sum()
        if total <= 0:
            raise ValueError("Metallicity probabilities must have positive sum")
        object.__setattr__(self, "bins", bins.copy())
        object.__setattr__(self, "probabilities", probabilities / total)
        object.__setattr__(self, "rho", float(self.rho))

    @property
    def cumulative(self):
        return np.r_[0.0, np.cumsum(self.probabilities)]

    @property
    def support(self):
        return float(self.bins[0, 0]), float(self.bins[-1, 1])

    def cdf(self, mh):
        values = np.asarray(mh, dtype=float)
        flat = values.reshape(-1)
        cumulative = self.cumulative
        index = np.searchsorted(self.bins[:, 1], flat, side="right")
        result = np.zeros_like(flat)
        inside = index < len(self.bins)
        rows = index[inside]
        x = flat[inside]
        width = self.bins[rows, 1] - self.bins[rows, 0]
        fraction = np.clip((x - self.bins[rows, 0]) / width, 0.0, 1.0)
        result[inside] = cumulative[rows] + self.probabilities[rows] * fraction
        result[flat >= self.bins[-1, 1]] = 1.0
        return result.reshape(values.shape)

    def pdf(self, mh):
        values = np.asarray(mh, dtype=float)
        flat = values.reshape(-1)
        index = np.searchsorted(self.bins[:, 1], flat, side="right")
        result = np.zeros_like(flat)
        inside = index < len(self.bins)
        rows = index[inside]
        x = flat[inside]
        contained = x >= self.bins[rows, 0]
        rows = rows[contained]
        result_indices = np.flatnonzero(inside)[contained]
        result[result_indices] = self.probabilities[rows] / (self.bins[rows, 1] - self.bins[rows, 0])
        return result.reshape(values.shape)

    def ppf(self, probability):
        q = np.asarray(probability, dtype=float)
        if np.any(~np.isfinite(q)) or np.any((q < 0.0) | (q > 1.0)):
            raise ValueError("probability must lie in [0, 1]")
        cumulative = self.cumulative
        index = np.searchsorted(cumulative[1:], q, side="right")
        index = np.clip(index, 0, len(self.bins) - 1)
        fraction = np.divide(q - cumulative[index], self.probabilities[index],
                             out=np.zeros_like(q), where=self.probabilities[index] > 0)
        result = self.bins[index, 0] + np.clip(fraction, 0.0, 1.0) * (self.bins[index, 1] - self.bins[index, 0])
        return np.where(q >= 1.0, self.bins[-1, 1], result)

    def probability_between(self, lower, upper):
        return np.maximum(0.0, self.cdf(upper) - self.cdf(lower))

    def metallicity_pdf(self, Z):
        Z = np.asarray(Z, dtype=float)
        mh = np.log10(Z / SOLAR_Z)
        return self.pdf(mh) / (np.log(10.0) * Z)

    def metallicity_cdf(self, Z):
        Z = np.asarray(Z, dtype=float)
        return self.cdf(np.log10(Z / SOLAR_Z))

    def sample_metallicity(self, size, rng, lower_Z, upper_Z):
        low_mh, high_mh = np.log10(np.asarray([lower_Z, upper_Z]) / SOLAR_Z)
        low_cdf, high_cdf = self.cdf(low_mh), self.cdf(high_mh)
        if high_cdf <= low_cdf:
            raise ValueError("No metallicity probability inside the configured Milky Way range")
        mh = self.ppf(low_cdf + (high_cdf - low_cdf) * rng.random(size))
        return SOLAR_Z * 10.0**mh

    def sample_conditional_quantile(self, mh, rng, size):
        """Draw F_R(R) conditioned on [M/H] under the Gaussian copula."""
        v = np.clip(self.cdf(mh), np.finfo(float).eps, 1.0 - np.finfo(float).eps)
        y = ndtri(v)
        x = self.rho * y + np.sqrt(1.0 - self.rho**2) * rng.standard_normal(size)
        return np.clip(ndtr(x), np.finfo(float).eps, 1.0 - np.finfo(float).eps)


def _tabulated_mdf(rows, rho):
    bins = np.asarray([(a, b) for a, b, _ in rows], dtype=float)
    probabilities = np.asarray([p for _, _, p in rows], dtype=float)
    return MetallicityMarginal(bins, probabilities, rho)


def metallicity_marginal(sequence, tau):
    """Return the tabulated Imig MDF without a radius dependence."""
    tau = float(tau)
    epochs = sorted((lo, hi) for seq, lo, hi in _MDF_TABLE if seq == sequence)
    if not epochs:
        raise ValueError(f"No metallicity model for {sequence}")
    lo, hi = next(((lo, hi) for lo, hi in epochs if lo <= tau < hi),
                  epochs[-1] if np.isclose(tau, epochs[-1][1]) else (None, None))
    if lo is None:
        raise ValueError(f"No metallicity model for {sequence} at tau={tau:g} Gyr")
    return _tabulated_mdf(_MDF_TABLE[(sequence, lo, hi)], rho=0.)


@lru_cache(maxsize=1)
def _copula_quadrature():
    nodes, weights = roots_legendre(200)
    quantile = (1. + nodes) / 2.
    return quantile, ndtri(quantile), weights / 2.


def _metallicity_gradients(overrides):
    """Merge and validate optional overrides for individual age windows."""
    defaults = controls_default.milky_way_birth_metallicity_gradients
    overrides = {} if overrides is None else overrides
    if not isinstance(overrides, Mapping) or set(overrides) - set(defaults):
        raise ValueError("metallicity_gradients keys must be low_alpha_disk or high_alpha_disk")
    merged = {}
    for sequence, slopes in defaults.items():
        patch = overrides.get(sequence, {})
        if not isinstance(patch, Mapping) or set(patch) - set(slopes):
            raise ValueError(f"{sequence} metallicity_gradients must use configured age-window keys")
        merged[sequence] = {**slopes, **patch}
        for epoch, value in merged[sequence].items():
            if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
                    or not np.isfinite(value)):
                raise ValueError(f"{sequence} metallicity gradient in {epoch} must be finite (dex/kpc)")
    return merged


def _copula_for_radial_cdf(sequence, epoch, radial, target=None):
    """Fit rho to the target regression slope of [M/H] on physical birth radius."""
    if target is None:
        target = controls_default.milky_way_birth_metallicity_gradients[sequence][epoch]
    marginal = _tabulated_mdf(_MDF_TABLE[(sequence, *epoch)], rho=0.)
    if target == 0.:
        return marginal, target, 0.
    q, rank, weights = _copula_quadrature()
    radius = radial.ppf(q)
    dr = radius - weights @ radius
    regression_weights = (weights * dr) / (weights @ dr**2)

    def slope(rho):
        u = ndtr(rho * rank[:, None] + np.sqrt(1. - rho**2) * rank[None, :])
        return float(regression_weights @ (marginal.ppf(u) @ weights))

    cap = np.copysign(.995, target)
    rho = cap if abs(slope(cap)) <= abs(target) else brentq(
        lambda r: slope(r) - target, min(0., cap), max(0., cap),
    )
    return MetallicityMarginal(marginal.bins, marginal.probabilities, rho), target, slope(rho)
