"""Continuous, number-normalized piecewise power laws for system primaries."""

import numpy as np

from ..config import PopulationConfig


# Mass edges in M_sun and the positive exponents of dN/dM proportional to M**(-alpha).
_MODELS = {
    "kroupa2001": ((0.08, 0.5, 150.), (1.3, 2.3)),
    "kroupa1993": ((0.1, 0.5, 1., 100.), (1.3, 2.2, 2.7)),
    "weisz2015": ((0.08, 0.5, 1., 100.), (1.3, 2.3, 2.45)),
}


class InitialMassFunction:
    """Number density per solar mass on the selected primary-mass support.

    Optional mass limits truncate the parent model and renormalize it over
    the new support. Use the grid mass ranges to select only part of an IMF.
    """

    def __init__(self, scheme=PopulationConfig.imf_scheme, mass_min=None, mass_max=None):
        if scheme not in _MODELS:
            raise ValueError(f"Unsupported IMF model: {scheme!r}. Choose one of {sorted(_MODELS)}.")
        edges, slopes = _MODELS[scheme]
        low, high = edges[0], edges[-1]
        self.scheme = scheme
        self.mass_min = low if mass_min is None else float(mass_min)
        self.mass_max = high if mass_max is None else float(mass_max)
        if not low <= self.mass_min < self.mass_max <= high:
            raise ValueError(f"IMF mass limits must be increasing within [{low}, {high}]")
        # Match the density on both sides of every actual break.
        self.breaks = tuple(m for m in edges[1:-1] if self.mass_min < m < self.mass_max)
        self._segments = []
        amplitude = 1.
        for i, slope in enumerate(slopes):
            if i:
                amplitude *= edges[i]**(slope - slopes[i - 1])
            self._segments.append((edges[i], edges[i + 1], amplitude, slope))
        self._normalization = self._integral(self.mass_min, self.mass_max)

    def _integral(self, lower, upper):
        total = 0.
        for lo, hi, amplitude, slope in self._segments:
            a, b = max(lower, lo), min(upper, hi)
            if a < b:
                power = 1. - slope
                total += amplitude * a**power * np.expm1(power * np.log(b / a)) / power
        return float(total)

    def integral(self, lower=None, upper=None):
        """Probability of the mass interval, clipped to the configured support."""
        left = self.mass_min if lower is None else max(self.mass_min, lower)
        right = self.mass_max if upper is None else min(self.mass_max, upper)
        return self._integral(left, right) / self._normalization

    def __call__(self, mass):
        """Evaluate the density on scalar or array inputs, returning zero outside the support."""
        values = np.asarray(mass, dtype=float)
        if values.ndim == 0:
            m = float(values)
            if not self.mass_min <= m <= self.mass_max:
                return 0.
            for _, hi, amplitude, slope in self._segments:
                if m <= hi:
                    return amplitude * m**(-slope) / self._normalization

        density = np.zeros_like(values)
        active = (self.mass_min <= values) & (values <= self.mass_max)
        for lo, hi, amplitude, slope in self._segments:
            mask = active & (values >= lo) & (values <= hi)
            density[mask] = amplitude * values[mask]**(-slope)
        return density / self._normalization

    @property
    def pdf(self):
        return self.__call__

    def __repr__(self):
        return f"InitialMassFunction({self.scheme!r}, mass_min={self.mass_min}, mass_max={self.mass_max})"


_KROUPA_2001 = InitialMassFunction("kroupa2001")
_KROUPA_1993 = InitialMassFunction("kroupa1993")
_WEISZ_2015 = InitialMassFunction("weisz2015")


def imf_kroupa2001(mass):
    """Kroupa (2001), eq. 2, stellar part on POPKIN's 0.08–150 M_sun interval."""
    return _KROUPA_2001(mass)


def imf_kroupa1993(mass):
    """Return the Kroupa et al. (1993) IMF density per unit mass."""
    return _KROUPA_1993(mass)


def imf_weisz2015(mass):
    """Return the POPKIN Weisz et al. (2015) IMF density per unit mass."""
    return _WEISZ_2015(mass)


__all__ = ["InitialMassFunction", "imf_kroupa2001", "imf_kroupa1993", "imf_weisz2015"]
