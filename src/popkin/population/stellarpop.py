"""Models describing the initial properties of a stellar population."""

from collections.abc import Callable
from dataclasses import MISSING, dataclass
from numbers import Real

import numpy as np
from scipy.integrate import quad

from ..config import POPBINConfig, POPSINConfig, PopulationConfig
from . import low_q, popkin2026
from .binary import BinarySampler
from .imf import InitialMassFunction
from .parameter_space import binary_grid, orbit_bounds, single_grid
from .sampling import integrate_piecewise


@dataclass(kw_only=True)
class TripleInitialConditions:
    """Reserved hierarchical triple settings. Triple sampling is not implemented."""

    inner_mass_ratio_scheme: str | None = None
    outer_mass_ratio_scheme: str | None = None
    inner_orbit_scheme: str | None = None
    outer_orbit_scheme: str | None = None
    inner_ecc_scheme: str | None = None
    outer_ecc_scheme: str | None = None
    inclination_scheme: str | None = None


def _haaften2013_fraction(masses):
    """Evaluate the van Haaften et al. (2013) mass-dependent prescription."""
    return np.clip(0.5 + 0.25 * np.log10(masses), 0.0, 1.0)


_BINARY_FRACTION_MODELS = {
    "offner2023": low_q.offner_fraction,
    "haaften2013": _haaften2013_fraction,
}


class StellarPopulationModel:
    """Build the population physics once from shared population controls.

    The model owns the IMF, system fractions and mass budget. Its binary
    sampler uses the same controls and IMF limits. Catalogue cuts enter
    only when building a grid or calling a sampler with explicit ranges.
    """

    def __init__(
            self,
            config: PopulationConfig | None = None,
            *,
            imf: InitialMassFunction | None = None,
            triple_fraction: float | Callable = 0.0,
            triple_config: TripleInitialConditions | None = None,
    ):
        if imf is not None and not isinstance(imf, InitialMassFunction):
            raise TypeError("imf must be an InitialMassFunction")
        if config is None:
            config = PopulationConfig() if imf is None else PopulationConfig(imf_scheme=imf.scheme)
        if not isinstance(config, PopulationConfig):
            raise TypeError("config must be a PopulationConfig, POPSINConfig or POPBINConfig")
        if imf is None:
            imf = InitialMassFunction(config.imf_scheme)
        elif imf.scheme != config.imf_scheme:
            raise ValueError("imf must be an InitialMassFunction matching config.imf_scheme")
        self.config = config
        self.imf = imf
        self.binary = BinarySampler(config, imf)

        if triple_config is None:
            triple_config = TripleInitialConditions()
        elif not isinstance(triple_config, TripleInitialConditions):
            raise TypeError("triple_config must be a TripleInitialConditions object")

        self.triple_config = triple_config
        if isinstance(triple_fraction, Real) and not isinstance(triple_fraction, bool):
            triple_fraction = float(triple_fraction)
            if not 0. <= triple_fraction <= 1.:
                raise ValueError("triple_fraction must be finite and in [0, 1]")
            if isinstance(self.binary_fraction, Real) and self.binary_fraction + triple_fraction > 1.:
                raise ValueError("binary_fraction + triple_fraction must not exceed 1")
        elif not callable(triple_fraction):
            raise TypeError("triple_fraction must be a fraction or a function of mass")
        self.triple_fraction = triple_fraction

    @property
    def binary_fraction(self):
        return self.config.binary_fraction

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
        if self.binary.extend_ratio and self.binary_fraction == "offner2023":
            high, low = low_q.components(masses, self.imf.mass_min)
            binary_fractions = high + low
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
        Each primary contributes its mass plus the probability of being a
        binary times the conditional mean mass of its companion.

        Triple contributions require a companion distribution and are not
        implemented yet.
        """
        mass_min = self.imf.mass_min
        mass_max = self.imf.mass_max

        def system_mass_density(mass):
            _, binary_fraction, triple_fraction = self._system_fractions(mass)
            if np.any(triple_fraction > 0.):
                raise NotImplementedError("Average mass requires a triple companion distribution")
            companion = self.binary.mean_companion_mass(mass)
            return self.imf(mass) * (mass + binary_fraction * companion)

        if self.binary.popkin_ratio or self.binary.extend_ratio:
            def density(log_mass):
                mass = np.exp(log_mass)
                return system_mass_density(mass) * mass

            bounds = np.log([mass_min, mass_max])
            knots = list(popkin2026.mass_knots(self.imf, popkin2026.SUPPORT))
            if self.binary.extend_ratio:
                knots.extend(low_q.MASS_KNOTS)
            knots = np.log(knots)
            return integrate_piecewise(density, bounds, knots)

        # Split at IMF breaks and the Haaften fraction's saturation point.
        breaks = list(self.imf.breaks)
        if self.binary_fraction == "haaften2013":
            breaks.append(100.)
        if self.binary.q_min > 0.:
            breaks.append(mass_min / self.binary.q_min)
        points = sorted({m for m in breaks if mass_min < m < mass_max})

        # InitialMassFunction is normalized by number over its support.
        return quad(system_mass_density, mass_min, mass_max, points=points,
                    epsabs=1.e-10, epsrel=1.e-10)[0]

    def _grid_options(self, name, bounds, n_grid, method, seed, defaults):
        low, high = bounds
        if low < self.imf.mass_min or high > self.imf.mass_max:
            raise ValueError(f"{name} must be within [{self.imf.mass_min}, {self.imf.mass_max}] "
                             f"for {self.imf.scheme}")
        method = self.config.sampling_method if method is None else method
        if method not in ("grid", "jitter"):
            raise ValueError("sampling_method must be 'grid' or 'jitter'")
        seed = self.config.sampling_seed if seed is MISSING else seed
        return defaults.n_grid if n_grid is None else n_grid, method == "jitter", np.random.default_rng(seed)

    def create_single_star_parameter_space(
            self, mass_range=None, n_grid=None, *, sampling_method=None, random_seed=MISSING,
    ):
        """Return [mass, weight] rows using POPSIN settings unless overridden."""
        defaults = self.config if isinstance(self.config, POPSINConfig) else POPSINConfig
        bounds = defaults.m_range if mass_range is None else mass_range
        options = self._grid_options("m_range", bounds, n_grid, sampling_method, random_seed, defaults)
        return single_grid(self, bounds, *options)

    def create_binary_star_parameter_space(
            self, m1_range=None, q_range=None, orbit_param_range=MISSING,
            n_grid=None, random_seed=MISSING, *, sampling_method=None,
    ):
        """Return [m1, m2, orbit, e, weight] rows with both cuts counted once.

        A POPBINConfig supplies the grid defaults including its orbit window.
        Explicit orbit_param_range uses days or, for Hurley, solar radii.
        Passing None selects the underlying law's standard sampling interval.
        With a shared PopulationConfig it is also the default.
        """
        configured = isinstance(self.config, POPBINConfig)
        defaults = self.config if configured else POPBINConfig
        primary = defaults.m1_range if m1_range is None else m1_range
        ratios = defaults.q_range if q_range is None else q_range
        if orbit_param_range is MISSING:
            orbit_param_range = orbit_bounds(self.config) if configured else None
        options = self._grid_options("m1_range", primary, n_grid, sampling_method, random_seed, defaults)
        return binary_grid(self, primary, ratios, orbit_param_range, *options)

    def create_triple_star_parameter_space(self, *args, **kwargs):
        """Reserve the triple builder until its physical model is implemented."""
        raise NotImplementedError("Triple-star parameter-space generation is not implemented yet.")
