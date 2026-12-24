import json
from collections.abc import Sequence
from functools import cached_property
from numbers import Real
from typing import Any

import numpy as np

from popkin.config import MilkyWayConfig, model_defaults
from popkin.galaxies.MW.ISM import MolecularClouds, ColdHI, WarmHI, WarmHII, HotHII
from popkin.galaxies.MW.component import DiskPopulation
from popkin.population import StellarPopulationModel


def _with_rate(samples: np.ndarray, rate: np.ndarray) -> np.ndarray:
    dtype = samples.dtype.descr + [("rate", "f8")]
    result = np.empty(samples.shape, dtype=dtype)
    for name in samples.dtype.names:
        result[name] = samples[name]
    result["rate"] = rate
    return result


def _metallicity_value(value) -> float:
    if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
            or not 0 < value < 1):
        raise ValueError("Milky Way Z must be an increasing (Z_min, Z_max) tuple in (0, 1)")
    return float(value)


class MilkyWay:
    """Milky Way birth model with overlapping alpha-sequence histories.

    ``low_alpha_disk`` and ``high_alpha_disk`` are the chemical populations
    often called the thin and thick disks. These names do not assert that the
    populations are separated by a single geometric density law. Their star
    formation histories, birth-radius distributions, chemical distributions,
    and qDF parameters are represented independently.
    """

    def __init__(self, Z: tuple[float, float] | None = None, *,
                 population: StellarPopulationModel | None = None,
                 milky_way_config: MilkyWayConfig | None = None,
                 bulge_transfer_fraction: float | None = None,
                 metallicity_gradients: dict | None = None):
        """Create the Milky Way model.

        Args:
            Z: Continuous allowed birth-metallicity interval. If omitted,
                use the configured Milky Way range.
            population: Population model used to convert formed mass rates into
                system formation rates.
            bulge_transfer_fraction: Fraction of all high-alpha mass formed
                at 12–13 Gyr assigned to the old central tracer (0 disables it).
                The requested fraction must fit the donor mass in each annulus.
            metallicity_gradients: Optional birth [M/H] slopes in dex/kpc by
                sequence and qDF age window. Omitted windows use the defaults.
        """
        if Z is None:
            Z = model_defaults.metallicity_range_for_pop["milky_way"]
        if not isinstance(Z, tuple) or len(Z) != 2:
            raise ValueError("Milky Way Z must be a two-element (Z_min, Z_max) tuple")
        lo, hi = map(_metallicity_value, Z)
        if lo >= hi:
            raise ValueError("Milky Way Z must be an increasing (Z_min, Z_max) tuple")
        self._Z = (lo, hi)
        if milky_way_config is None:
            milky_way_config = MilkyWayConfig()
        if not isinstance(milky_way_config, MilkyWayConfig):
            raise TypeError("milky_way_config must be a MilkyWayConfig")
        self.config = milky_way_config
        self._birth_sampler = None
        from .birth_chemistry import _metallicity_gradients

        gradients = (milky_way_config.birth_metallicity_gradients
                     if metallicity_gradients is None else metallicity_gradients)
        self._birth_metallicity_gradients = _metallicity_gradients(gradients)

        if population is None:
            population = StellarPopulationModel()
        elif not isinstance(population, StellarPopulationModel):
            raise TypeError("population must be a StellarPopulationModel object")
        self.population = population
        self.average_system_mass = self.population.average_system_mass()

        self.low_alpha_disk = DiskPopulation(
            "low_alpha_disk", milky_way_config.disk_star_formation_rate["low_alpha_disk"])
        self.high_alpha_disk = DiskPopulation(
            "high_alpha_disk", milky_way_config.disk_star_formation_rate["high_alpha_disk"])
        if bulge_transfer_fraction is None:
            bulge_transfer_fraction = milky_way_config.bulge_transfer_fraction
        if (not isinstance(bulge_transfer_fraction, Real)
                or isinstance(bulge_transfer_fraction, (bool, np.bool_))
                or not 0 <= bulge_transfer_fraction <= 1):
            raise ValueError("bulge_transfer_fraction must lie in [0, 1]")
        self._bulge_transfer_fraction = float(bulge_transfer_fraction)
        self.bulge = self.high_alpha_disk._transfer_to_bulge(self._bulge_transfer_fraction)
        self.components = [self.low_alpha_disk, self.high_alpha_disk, self.bulge]

        self.molecular_clouds = MolecularClouds()
        self.cold_hi = ColdHI()
        self.warm_hi = WarmHI()
        self.warm_hii = WarmHII()
        self.hot_hii = HotHII()
        self.ism_phases = [self.molecular_clouds, self.cold_hi, self.warm_hi,
                           self.warm_hii, self.hot_hii]

    @property
    def bulge_transfer_fraction(self) -> float:
        return self._bulge_transfer_fraction

    @cached_property
    def _birth_cohorts(self):
        from .birth_sampling import _population_birth_cohorts

        return tuple(_population_birth_cohorts(self))

    @property
    def Z(self) -> tuple[float, float]:
        """Permitted continuous birth-metallicity interval."""
        return self._Z

    def generate_star(self, tau: float | Sequence[float] | np.ndarray,
                      Z: float | Sequence[float] | np.ndarray | None = None,
                      weight: float | None = None, *, rng=None,
                      metallicity_sampling_pdf: float | Sequence[float] | np.ndarray | None = None) -> np.ndarray:
        """Sample Galactic birth component and initial phase space.

        ``tau`` and ``Z`` accept scalars or 1D sequences/arrays. A scalar is
        broadcast across the other input; two arrays must have the same length.
        Lookback time ``tau`` is in Gyr. The youngest low-alpha window uses a
        Gaussian metallicity distribution at fixed radius. Older disk windows
        link their MDF to radius through a Gaussian copula.
        Supplying ``Z`` samples the conditional radius and
        component at that metallicity; omitting it draws a birth from the
        configured metallicity interval. A metallicity with no probability in
        the age-dependent MDF returns ``valid=False``.

        When ``weight`` is used with an enrichment track, supply the proposal
        density ``metallicity_sampling_pdf`` returned by
        :meth:`sample_track_metallicities`; then ``rate`` is the represented
        system formation rate per proposal draw.

        ``ini_x``, ``ini_y``, ``ini_z`` use galpy's Galactocentric frame. The
        Sun is at ``(ro, 0, 0.0208)`` kpc and ``ini_dist`` is heliocentric.
        """
        from .birth_sampling import _sample_births

        proposal = None if metallicity_sampling_pdf is None else np.asarray(metallicity_sampling_pdf, dtype=float)
        if proposal is not None and (
                Z is None or weight is None
                or np.any(~np.isfinite(proposal)) or np.any(proposal <= 0.)):
            raise ValueError("metallicity_sampling_pdf requires explicit Z and weight, and must be finite and positive")
        if weight is not None and proposal is None:
            raise ValueError("Weighted enrichment draws require the Z proposal density")

        samples = _sample_births(self, tau, Z, rng=rng)
        if proposal is not None:
            samples = _with_rate(samples, weight * samples["birth_rate_density"] / proposal)
        return samples

    def sample_track_metallicities(self, size: int, *, rng=None) -> tuple[np.ndarray, np.ndarray]:
        """Draw track metallicities from the integrated Galactic MDF.

        Returns ``(Z, q_Z)`` where ``q_Z`` is the proposal density per unit Z.
        For age-conditioned track reuse, pass ``q_Z`` to
        ``generate_star(..., weight=..., metallicity_sampling_pdf=q_Z)`` to
        recover the formation-rate weight. The population drivers instead
        draw one joint birth record per system using ``sample_population_births``.
        """
        from .birth_sampling import _sample_track_metallicities

        return _sample_track_metallicities(self, size, rng)

    def population_birth_windows(self):
        """Return the component/age windows and their formed masses within ``Z``.

        The youngest window uses the target annuli before sampler preparation
        and the calibrated radial distribution once the sampler is prepared.
        The bulge split similarly uses the target donor profile and default
        bulge geometry before preparation.
        """
        return tuple(window for cohort in self._birth_cohorts for window in cohort.output_windows
                     if window.formed_mass > 0.)

    def sample_population_births(self, size: int, *, rng=None):
        """Return one birth record per system and their shared window metadata.

        Records contain a window index, birth Z, and initial phase space.
        Windows are assigned in proportion to their formed mass in ``self.Z``.
        Call :meth:`prepare_birth_sampler` first.
        """
        from .birth_sampling import _sample_population_births

        if not isinstance(size, (int, np.integer)) or isinstance(size, bool) or size < 1:
            raise ValueError("size must be a positive integer")
        if self._birth_sampler is None:
            raise ValueError("Call prepare_birth_sampler() before sampling")
        return _sample_population_births(self, size, rng)

    def prepare_birth_sampler(self, *, R_max: float = 25.0, z_max: float = 10.0,
                              ro: float = 8.0, vo: float = 220.0,
                              qdf_parameters: dict | None = None,
                              bulge_parameters: dict | None = None,
                              bulge_spatial_grid: tuple[int, int] = (48, 48),
                              enable_evolving_background: bool = False,
                              evolving_background_parameters: dict | None = None,
                              seed: int = 1) -> None:
        """Prepare the Agama disk samplers and the bulge spatial table.

        Call once in the parent process before multiprocessing starts. For
        each disk sequence and age window, the qDF is reweighted by a fitted
        function of guiding radius so that its physical-radius annular
        fractions match the adopted birth profile. The resulting radial CDF and
        the phase-space sampler at each actual birth radius use the same
        reweighted DF. For windows with a tabulated MDF, its Gaussian copula
        is fitted here using that radial CDF and the full MDF (before the Z cut).

        Args:
            R_max: Maximum birth radius in kpc (at most 25 kpc). With the
                bulge transfer enabled, this must cover the donor disk profile.
            z_max: Numerical height bound in kpc for the conditional qDF sampler.
            ro: Galpy reference radius in kpc; also the qDF dispersion reference.
            vo: Galpy reference speed in km/s.
            qdf_parameters: Optional per-sequence/per-age overrides for
                ``hr``, ``sr``, ``sz``, ``hsr``, and ``hsz``.
            bulge_parameters: Optional lowered-isothermal ``sigma`` and
                ``cutoff_radius`` values.
            bulge_spatial_grid: Base (radius, height) node counts for the
                bulge density table.
            enable_evolving_background: Freeze the smooth axisymmetric
                background at the midpoint of each disk qDF age window.
                The central tracer still uses its present-day reference.
            evolving_background_parameters: Same growth settings as the
                orbit integrator. Ignored with a static birth background.
            seed: Seed for calibrating the qDF and preparing its sampling proposal.

        Each distinct low-alpha qDF starts with 50,000 global samples and
        each high-alpha qDF starts with 100,000. An inadequate draw is retried
        at twice the size, up to 400,000. One accepted draw is used both to fit
        the guiding-radius weights and, after weighting, to build the radial CDF.

        The fitted action weights and radial CDF depend on the potential,
        qDF parameters, and empirical radial targets, but not on ``self.Z``.
        A full metallicity range and a user-selected subrange therefore share
        the same calibrated phase-space model; the range only conditions the
        subsequent metallicity/radius draws.
        """
        from .birth_sampling import _prepare_birth_sampler

        if qdf_parameters is None:
            qdf_parameters = {}
        if bulge_parameters is None:
            bulge_parameters = self.config.bulge_parameters
        enable_evolving_background = enable_evolving_background or self.config.enable_evolving_background
        if evolving_background_parameters is None:
            evolving_background_parameters = self.config.evolving_background_parameters
        _prepare_birth_sampler(
            self, R_max=R_max, z_max=z_max, ro=ro, vo=vo,
            qdf_parameters=qdf_parameters, bulge_parameters=bulge_parameters,
            bulge_spatial_grid=bulge_spatial_grid, seed=seed,
            enable_evolving_background=enable_evolving_background,
            evolving_background_parameters=evolving_background_parameters,
        )

    def sfr(self, tau: float | np.ndarray) -> float | np.ndarray:
        """Return the total Milky Way formed stellar mass rate [Msun/yr]."""
        return sum(component.sfr(tau) for component in self.components)

    @property
    def formed_mass(self) -> float:
        """Total integrated initial stellar mass formed by this model [Msun]."""
        return sum(component.formed_mass for component in self.components)

    def info(self, pretty_print: bool = True) -> dict[str, Any]:
        info_dict = {
            "formed_stellar_mass": f"{self.formed_mass:.3e} Msun",
            "average_system_mass_at_birth": f"{self.average_system_mass:.3e} Msun",
            "components": [component.info for component in self.components],
            "ism_phases": [phase.info for phase in self.ism_phases],
            "model": "MilkyWay overlapping-alpha birth model",
        }
        if pretty_print:
            print(json.dumps(info_dict, indent=4, ensure_ascii=False))
        return info_dict
