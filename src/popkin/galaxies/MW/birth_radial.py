"""Radial birth distributions reconstructed from age-dependent disk ring masses."""

import numpy as np
from scipy.special import gammainc, gammaincinv


class DiskBirthRadialProfile:
    """Continuous radial profile matching empirical probability per birth ring.

    Each input ring keeps its prescribed integrated probability. Within a ring,
    the shape is a truncated Gamma distribution with shape 2 and scale ``hr``.
    ``hr`` is the corresponding age-dependent qDF radial scale parameter.
    """

    def __init__(self, ring_edges_kpc, ring_fractions, hr, r_max=25.0, r_min=0.001):
        edges = np.asarray(ring_edges_kpc, dtype=float)
        fractions = np.asarray(ring_fractions, dtype=float)
        if (edges.ndim != 1 or len(edges) < 2 or fractions.shape != (len(edges) - 1,)
                or np.any(~np.isfinite(edges)) or np.any(np.diff(edges) <= 0)
                or np.any(~np.isfinite(fractions)) or np.any(fractions < 0)
                or fractions.sum() <= 0 or not np.isfinite(hr) or hr <= 0
                or not np.isfinite(r_min) or not np.isfinite(r_max)
                or r_min < 0 or r_max <= r_min or r_max > edges[-1]):
            raise ValueError("Invalid ring edges, fractions, qDF hr, or radial limits")

        self.hr = float(hr)
        self.r_min = float(r_min)
        self.r_max = float(r_max)
        self.edges = edges
        self.lower = np.maximum(edges[:-1], self.r_min)
        self.upper = np.minimum(edges[1:], self.r_max)
        widths = np.maximum(0.0, self.upper - self.lower)

        original_area = self._gamma_cdf(edges[1:]) - self._gamma_cdf(edges[:-1])
        clipped_area = self._gamma_cdf(self.upper) - self._gamma_cdf(self.lower)
        retained = np.divide(clipped_area, original_area, out=np.zeros_like(clipped_area),
                             where=original_area > 0)
        weights = fractions * retained
        weights[widths <= 0] = 0.0
        if weights.sum() <= 0:
            raise ValueError("No birth-radius probability lies inside the requested radius range")
        self.weights = weights / weights.sum()
        self.cumulative = np.r_[0.0, np.cumsum(self.weights)]
        self.cumulative[-1] = 1.0
        self._ring_mass = clipped_area
        self.support = (float(self.lower[np.flatnonzero(self.weights > 0)[0]]),
                        float(self.upper[np.flatnonzero(self.weights > 0)[-1]]))

    def _gamma_cdf(self, radius):
        radius = np.asarray(radius, dtype=float)
        return gammainc(2.0, np.maximum(radius, 0.0) / self.hr)

    def cdf(self, radius):
        values = np.asarray(radius, dtype=float)
        flat = values.reshape(-1)
        result = np.zeros_like(flat)
        inside = (flat > self.support[0]) & (flat < self.support[1])
        if np.any(inside):
            x = flat[inside]
            index = np.searchsorted(self.upper, x, side="right")
            index = np.clip(index, 0, len(self.weights) - 1)
            ring_area = self._ring_mass[index]
            portion = np.divide(self._gamma_cdf(x) - self._gamma_cdf(self.lower[index]), ring_area,
                                out=np.zeros_like(x), where=ring_area > 0)
            result[inside] = self.cumulative[index] + self.weights[index] * portion
        result[flat >= self.support[1]] = 1.0
        return result.reshape(values.shape)

    def pdf(self, radius):
        values = np.asarray(radius, dtype=float)
        flat = values.reshape(-1)
        result = np.zeros_like(flat)
        valid = (flat >= self.support[0]) & (flat <= self.support[1])
        if np.any(valid):
            x = flat[valid]
            index = np.searchsorted(self.upper, x, side="right")
            index = np.clip(index, 0, len(self.weights) - 1)
            inside_ring = (x >= self.lower[index]) & (x <= self.upper[index])
            ring_density = x * np.exp(-x / self.hr) / self.hr**2
            result[valid] = np.where(
                inside_ring & (self._ring_mass[index] > 0),
                self.weights[index] * ring_density / np.maximum(self._ring_mass[index], np.finfo(float).tiny),
                0.0,
            )
        return result.reshape(values.shape)

    def ppf(self, probability):
        q = np.asarray(probability, dtype=float)
        if np.any(~np.isfinite(q)) or np.any((q < 0.0) | (q > 1.0)):
            raise ValueError("probability must lie in [0, 1]")
        index = np.searchsorted(self.cumulative[1:], q, side="right")
        index = np.clip(index, 0, len(self.weights) - 1)
        local = np.divide(q - self.cumulative[index], self.weights[index],
                          out=np.zeros_like(q), where=self.weights[index] > 0)
        gamma_target = self._gamma_cdf(self.lower[index]) + np.clip(local, 0.0, 1.0) * self._ring_mass[index]
        return self.hr * gammaincinv(2.0, np.clip(gamma_target, 0.0, 1.0))

    def sample(self, size, rng):
        return self.ppf(rng.random(size))


class WeightedBirthRadialCDF:
    """Continuous radial CDF estimated from weighted qDF phase-space draws.

    The histogram bins are only a compact numerical representation of the
    calibrated qDF's *physical-radius marginal*. They are distinct from the
    empirical annuli used to fit the guiding-radius weights.
    """

    def __init__(self, radius_kpc, sample_weights, support, bins=2048):
        radius = np.asarray(radius_kpc, dtype=float)
        weights = np.asarray(sample_weights, dtype=float)
        if (radius.ndim != 1 or weights.shape != radius.shape or radius.size == 0
                or np.any(~np.isfinite(radius)) or np.any(~np.isfinite(weights))
                or np.any(weights < 0.0) or weights.sum() <= 0.0):
            raise ValueError("radius_kpc and sample_weights must be finite 1D samples with positive total weight")
        lower, upper = map(float, support)
        if not np.isfinite(lower) or not np.isfinite(upper) or lower < 0.0 or upper <= lower:
            raise ValueError("support must be a finite increasing radial interval")
        if not isinstance(bins, (int, np.integer)) or isinstance(bins, bool) or bins < 2:
            raise ValueError("bins must be an integer >= 2")

        keep = ((radius >= lower) & (radius <= upper) & (weights > 0.0))
        if not np.any(keep):
            raise ValueError("No positive-weight qDF samples lie inside radial support")
        self.support = (lower, upper)
        self.edges = np.linspace(lower, upper, int(bins) + 1)
        histogram, _ = np.histogram(radius[keep], bins=self.edges, weights=weights[keep])
        if histogram.sum() <= 0.0:
            raise ValueError("The calibrated radial histogram has zero weight")
        self.probabilities = histogram / histogram.sum()
        self.cumulative = np.r_[0.0, np.cumsum(self.probabilities)]
        self.cumulative[-1] = 1.0

    def cdf(self, radius_kpc):
        values = np.asarray(radius_kpc, dtype=float)
        flat = values.reshape(-1)
        lower, upper = self.support
        clipped = np.clip(flat, lower, upper)
        index = np.searchsorted(self.edges, clipped, side="right") - 1
        index = np.clip(index, 0, len(self.probabilities) - 1)
        fraction = ((clipped - self.edges[index]) /
                    (self.edges[index + 1] - self.edges[index]))
        result = self.cumulative[index] + self.probabilities[index] * fraction
        result[flat <= lower] = 0.0
        result[flat >= upper] = 1.0
        return result.reshape(values.shape)

    def ppf(self, probability):
        values = np.asarray(probability, dtype=float)
        if (np.any(~np.isfinite(values)) or np.any((values < 0.0) | (values > 1.0))):
            raise ValueError("probability must lie in [0, 1]")
        flat = values.reshape(-1)
        index = np.searchsorted(self.cumulative[1:], flat, side="right")
        index = np.clip(index, 0, len(self.probabilities) - 1)
        local = np.divide(
            flat - self.cumulative[index], self.probabilities[index],
            out=np.zeros_like(flat), where=self.probabilities[index] > 0.0,
        )
        result = self.edges[index] + np.clip(local, 0.0, 1.0) * (
            self.edges[index + 1] - self.edges[index]
        )
        result[flat >= 1.0] = self.support[1]
        return result.reshape(values.shape)

    def sample(self, size, rng):
        return self.ppf(rng.random(size))
