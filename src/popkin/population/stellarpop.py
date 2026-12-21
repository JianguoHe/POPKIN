"""Models describing the initial properties of a stellar population."""

from numbers import Real
from collections.abc import Callable

import numpy as np
from scipy.integrate import quad
from scipy.special import expit

from ..config.controls_default import (
    imf_scheme as DEFAULT_IMF_SCHEME,
    binary_fraction as DEFAULT_BINARY_FRACTION,
    m_range,
    m1_range,
    m2_range,
    n_grid_popsin,
    n_grid_popbin,
    parameter_space_sampling_method as DEFAULT_SAMPLING_METHOD,
    parameter_space_random_seed as DEFAULT_RANDOM_SEED,
)
from .binary import BinaryInitialConditions
from .imf import InitialMassFunction
from .triple import TripleInitialConditions


def _offner2023_fraction(masses):
    """Evaluate the POPKIN fit to the Offner et al. (2023) multiplicity data."""
    # Weighted fit to nine non-overlapping mass bins (0.075–50 solar masses)
    # from Table 1, using their geometric centers. Outside that range the
    # sigmoid extrapolates smoothly toward its fitted asymptotes.
    low, high = 0.176239015814, 0.972466594821
    slope, log_turnover = 3.228083957147, 0.157290289344
    return low + (high - low) * expit(slope * (np.log10(masses) - log_turnover))


def _haaften2013_fraction(masses):
    """Evaluate the van Haaften et al. (2013) mass-dependent prescription."""
    return np.clip(0.5 + 0.25 * np.log10(masses), 0.0, 1.0)


_BINARY_FRACTION_MODELS = {
    "offner2023": _offner2023_fraction,
    "haaften2013": _haaften2013_fraction,
}


class StellarPopulationModel:
    """Initial stellar population assumptions used by parameter-space builders.

    Parameters
    ----------
    imf : str or InitialMassFunction
        Name of the IMF model or an already configured IMF object.
    binary_fraction : float, str, or callable
        A constant fraction, "offner2023", "haaften2013", or a function of
        primary mass in solar masses.
    triple_fraction : float or callable
        A constant fraction or a function of primary mass. Defaults to zero.
    binary_config : BinaryInitialConditions or None
        Binary distribution settings. None selects the existing defaults.
    triple_config : TripleInitialConditions or None
        Reserved triple settings. None creates an unconfigured settings object.

    Notes
    -----
    Fractions describe mutually exclusive single, binary, and triple systems
    at a given primary mass, rather than fractions of individual stars. Their
    sum is one. Fraction functions accept a scalar or an array and must return
    a scalar or an array with a compatible shape.

    "offner2023" uses POPKIN's fit to the total multiplicity fraction as an
    effective binary fraction. "haaften2013" is clipped to [0, 1], reaching
    unity at 100 solar masses. Neither model splits off a triple fraction.
    """

    def __init__(
            self,
            imf: str | InitialMassFunction = DEFAULT_IMF_SCHEME,
            binary_fraction: float | str | Callable = DEFAULT_BINARY_FRACTION,
            *,
            triple_fraction: float | Callable = 0.0,
            binary_config: BinaryInitialConditions | None = None,
            triple_config: TripleInitialConditions | None = None,
    ):
        if isinstance(imf, str):
            imf = InitialMassFunction(imf)
        elif not isinstance(imf, InitialMassFunction):
            raise TypeError(
                "imf must be an IMF model name or an InitialMassFunction"
            )

        if binary_config is None:
            binary_config = BinaryInitialConditions()
        elif not isinstance(binary_config, BinaryInitialConditions):
            raise TypeError("binary_config must be a BinaryInitialConditions object")

        if triple_config is None:
            triple_config = TripleInitialConditions()
        elif not isinstance(triple_config, TripleInitialConditions):
            raise TypeError("triple_config must be a TripleInitialConditions object")

        for name, fraction in (
                ("binary_fraction", binary_fraction),
                ("triple_fraction", triple_fraction)):
            if isinstance(fraction, str):
                if (name != "binary_fraction"
                        or fraction not in _BINARY_FRACTION_MODELS):
                    raise ValueError(f"Unsupported {name} model: {fraction!r}")
            elif isinstance(fraction, Real) and not isinstance(fraction, bool):
                fraction = float(fraction)
                if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
                    raise ValueError(f"{name} must be finite and in [0, 1]")
            elif not callable(fraction):
                raise TypeError(f"{name} must be a fraction or a supported model")
            setattr(self, name, fraction)

        if (isinstance(self.binary_fraction, Real)
                and isinstance(self.triple_fraction, Real)
                and self.binary_fraction + self.triple_fraction > 1.0):
            raise ValueError("binary_fraction + triple_fraction must not exceed 1")

        self.imf = imf
        self.binary_config = binary_config
        self.triple_config = triple_config

    def _system_fractions(self, mass):
        """Evaluate and validate all system fractions at the primary mass."""
        masses = np.asarray(mass, dtype=float)
        if np.any(~np.isfinite(masses)) or np.any(masses <= 0.0):
            raise ValueError("mass must contain finite positive values")

        fractions = []
        for name in ("binary_fraction", "triple_fraction"):
            model = getattr(self, name)
            if callable(model):
                values = model(float(masses) if masses.ndim == 0 else masses)
            elif isinstance(model, str):
                evaluator = (
                    _BINARY_FRACTION_MODELS.get(model)
                    if name == "binary_fraction" else None
                )
                if evaluator is None:
                    raise ValueError(f"Unsupported {name} model: {model!r}")
                values = evaluator(masses)
            else:
                values = model

            values = np.asarray(values, dtype=float)
            try:
                values = np.broadcast_to(values, masses.shape)
            except ValueError as exc:
                raise ValueError(
                    f"{name} must return a scalar or an array matching mass"
                ) from exc
            if np.any(~np.isfinite(values)) or np.any(
                    (values < 0.0) | (values > 1.0)):
                raise ValueError(f"{name} must return finite values in [0, 1]")
            fractions.append(values)

        binary_fractions, triple_fractions = fractions
        multiple_fractions = binary_fractions + triple_fractions
        if np.any(multiple_fractions > 1.0):
            raise ValueError("binary_fraction + triple_fraction must not exceed 1")
        single_fractions = 1.0 - multiple_fractions

        if masses.ndim == 0:
            return (
                float(single_fractions),
                float(binary_fractions),
                float(triple_fractions),
            )
        return single_fractions, binary_fractions, triple_fractions

    def frac_single(self, mass):
        """Return the single-system fraction at the given primary mass."""
        return self._system_fractions(mass)[0]

    def frac_binary(self, mass):
        """Return the binary-system fraction at the given primary mass."""
        return self._system_fractions(mass)[1]

    def frac_triple(self, mass):
        """Return the triple-system fraction at the given primary mass."""
        return self._system_fractions(mass)[2]

    def average_system_mass(self):
        """Return the mean birth mass per system in solar masses.

        Integrate over the full IMF normalization range. 
        For the uniform companion distribution on [mass_min, m1], 
        the mean companion mass is (m1 + mass_min) / 2. 
        The mean mass at each primary mass is therefore
        m1 + frac_binary(m1) * (m1 + mass_min) / 2.

        Triple contributions require a companion distribution and are not
        implemented yet.
        """
        mass_min = self.imf.mass_min
        mass_max = self.imf.mass_max
        # Split at IMF breaks and the Haaften fraction's saturation point.
        points = [m for m in (0.5, 1.0, 100.0) if mass_min < m < mass_max]

        def system_mass_density(mass):
            _, binary_fraction, triple_fraction = self._system_fractions(mass)
            if triple_fraction > 0.0:
                raise NotImplementedError(
                    "Average system mass with a nonzero triple fraction "
                    "requires a triple companion distribution"
                )
            companion_mean = 0.5 * (mass + mass_min)
            system_mean = mass + binary_fraction * companion_mean
            return self.imf(mass) * system_mean

        denominator = quad(
            self.imf, mass_min, mass_max, points=points,
            epsabs=1e-10, epsrel=1e-10,
        )[0]
        if not np.isfinite(denominator) or denominator <= 0.0:
            raise ValueError("The integrated IMF is zero or invalid over its range")
        numerator = quad(
            system_mass_density, mass_min, mass_max, points=points,
            epsabs=1e-10, epsrel=1e-10,
        )[0]
        return numerator / denominator

    def create_single_star_parameter_space(
            self,
            mass_range: tuple[float, float] = m_range,
            n_grid: int = n_grid_popsin,
            *,
            sampling_method: str = DEFAULT_SAMPLING_METHOD,
            random_seed: int | None = DEFAULT_RANDOM_SEED,
    ):
        """Generate a single-star grid with fixed or jittered sampling points."""
        from .parameter_space import create_single_star_parameter_space

        return create_single_star_parameter_space(
            population=self,
            mass_range=mass_range,
            n_grid=n_grid,
            sampling_method=sampling_method,
            random_seed=random_seed,
        )

    def create_binary_star_parameter_space(
            self,
            m1_range: tuple[float, float] = m1_range,
            m2_range: tuple[float, float] = m2_range,
            orbit_param_range: tuple[float, float] | None = None,
            n_grid: int = n_grid_popbin,
            random_seed: int | None = DEFAULT_RANDOM_SEED,
            *,
            sampling_method: str = DEFAULT_SAMPLING_METHOD,
    ):
        """Generate a binary grid with fixed or jittered sampling points."""
        from .parameter_space import create_binary_star_parameter_space

        return create_binary_star_parameter_space(
            population=self,
            m1_range=m1_range,
            m2_range=m2_range,
            orbit_param_range=orbit_param_range,
            n_grid=n_grid,
            random_seed=random_seed,
            sampling_method=sampling_method,
        )

    def create_triple_star_parameter_space(
            self,
            m1_range: tuple[float, float] = m1_range,
            m2_range: tuple[float, float] = m2_range,
            m3_range: tuple[float, float] | None = None,
            *,
            inner_orbit_param_range: tuple[float, float] | None = None,
            outer_orbit_param_range: tuple[float, float] | None = None,
            n_grid: int = n_grid_popbin,
            random_seed: int | None = DEFAULT_RANDOM_SEED,
            sampling_method: str = DEFAULT_SAMPLING_METHOD,
    ):
        """Call the reserved triple builder, which raises NotImplementedError."""
        from .parameter_space import create_triple_star_parameter_space

        return create_triple_star_parameter_space(
            population=self,
            m1_range=m1_range,
            m2_range=m2_range,
            m3_range=m3_range,
            inner_orbit_param_range=inner_orbit_param_range,
            outer_orbit_param_range=outer_orbit_param_range,
            n_grid=n_grid,
            random_seed=random_seed,
            sampling_method=sampling_method,
        )
