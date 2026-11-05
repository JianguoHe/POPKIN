"""Initial mass function models."""

import numpy as np


def imf_kroupa2002(mass):
    """Return the Kroupa (2002) IMF density per unit mass."""
    mass_array = np.asarray(mass)
    result = np.zeros_like(mass_array, dtype=float)

    a = 0.25009247
    b = a * 0.5 ** 0.9

    mask1 = (mass_array >= 0.08) & (mass_array <= 0.5)
    mask2 = (mass_array > 0.5) & (mass_array <= 1.0)
    mask3 = (mass_array > 1.0) & (mass_array <= 150.0)

    result[mask1] = a * mass_array[mask1] ** -1.3
    result[mask2] = b * mass_array[mask2] ** -2.2
    result[mask3] = b * mass_array[mask3] ** -2.3

    return result if isinstance(mass, np.ndarray) else result.item()


def imf_kroupa1993(mass):
    """Return the Kroupa et al. (1993) IMF density per unit mass."""
    mass_array = np.asarray(mass)
    result = np.zeros_like(mass_array, dtype=float)

    a = 0.29056733567
    b = a * 0.5 ** 0.9

    mask1 = (mass_array >= 0.1) & (mass_array <= 0.5)
    mask2 = (mass_array > 0.5) & (mass_array <= 1.0)
    mask3 = (mass_array > 1.0) & (mass_array <= 100.0)

    result[mask1] = a * mass_array[mask1] ** -1.3
    result[mask2] = b * mass_array[mask2] ** -2.2
    result[mask3] = b * mass_array[mask3] ** -2.7

    return result if isinstance(mass, np.ndarray) else result.item()


def imf_weisz2015(mass):
    """Return the Weisz et al. (2015) IMF density per unit mass."""
    mass_array = np.asarray(mass)
    result = np.zeros_like(mass_array, dtype=float)

    a = 0.255470743
    b = a * 0.5

    mask1 = (mass_array >= 0.08) & (mass_array <= 0.5)
    mask2 = (mass_array > 0.5) & (mass_array <= 1.0)
    mask3 = (mass_array > 1.0) & (mass_array <= 100.0)

    result[mask1] = a * mass_array[mask1] ** -1.3
    result[mask2] = b * mass_array[mask2] ** -2.3
    result[mask3] = b * mass_array[mask3] ** -2.45

    return result if isinstance(mass, np.ndarray) else result.item()


class InitialMassFunction:
    """Callable initial mass function with an explicit mass support range.

    Parameters
    ----------
    scheme : str
        Supported model name: ``"kroupa2002"``, ``"kroupa1993"``, or
        ``"weisz2015"``.
    mass_min, mass_max : float or None
        Optional computational support limits. If omitted, the standard limits
        for the selected model are used.
    """

    _models = {
        "kroupa2002": (imf_kroupa2002, 0.08, 150.0),
        "kroupa1993": (imf_kroupa1993, 0.1, 100.0),
        "weisz2015": (imf_weisz2015, 0.08, 100.0),
    }

    def __init__(self, scheme="kroupa2002", mass_min=None, mass_max=None):
        if scheme not in self._models:
            raise ValueError(
                f"Unsupported IMF model: {scheme!r}. "
                f"Choose one of {sorted(self._models)}."
            )

        distribution, default_min, default_max = self._models[scheme]
        self.scheme = scheme
        self.distribution = distribution
        self.mass_min = default_min if mass_min is None else float(mass_min)
        self.mass_max = default_max if mass_max is None else float(mass_max)

        if (not np.isfinite(self.mass_min)
                or not np.isfinite(self.mass_max)
                or self.mass_min >= self.mass_max
                or self.mass_min <= 0):
            raise ValueError(
                "IMF mass limits must be finite, positive, and increasing"
            )

    def __call__(self, mass):
        """Evaluate the IMF density per unit mass."""
        return self.distribution(mass)

    @property
    def pdf(self):
        """Return the callable IMF density per unit mass."""
        return self.distribution

    def __repr__(self):
        return (
            f"InitialMassFunction({self.scheme!r}, "
            f"mass_min={self.mass_min}, mass_max={self.mass_max})"
        )


__all__ = [
    "InitialMassFunction",
    "imf_kroupa2002",
    "imf_kroupa1993",
    "imf_weisz2015",
]
