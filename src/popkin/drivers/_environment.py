"""Prepare one set of environment draws, then resolve each track by grid index."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from popkin.config import PopulationConfig
from popkin.io.records import merge_structured_data
from popkin.population.metallicity import population_track_metallicities
from popkin.runtime.logger import get_logger

if TYPE_CHECKING:
    from popkin.galaxies.MW.birth_sampling import PopulationBirthWindow
    from ._galactic_births import GalacticBirths

logger = get_logger(__name__)


class OrbitIntegrationError(RuntimeError):
    """A matched track could not be integrated in the Galactic potential."""


def forward_steps(times):
    """Equal times can record instantaneous events. A backward step corrupts counts."""
    if not len(times):
        raise ValueError("Empty population track")
    dt = np.diff(times, append=times[-1])
    if not np.isfinite(dt).all() or np.any(dt < 0.):
        raise ValueError("Population track times must be finite and nondecreasing")
    return dt


@dataclass(frozen=True)
class TrackBirth:
    """Initial conditions for one system, including the actual stellar fit Z."""

    Z_birth: float
    Z: float
    metallicity_pdf: float | None
    end_time_myr: float
    record: np.void | None = None
    window: PopulationBirthWindow | None = None
    system_count: float | None = None

    def step_counts(self, times, weight):
        if self.window is None:
            return forward_steps(times), None, None
        from ._galactic_births import galactic_step_counts

        return galactic_step_counts(times, self.window, weight, self.system_count)

    def metadata(self, columns, index, weight, dt):
        """Build the common track fields and include continuous-Z diagnostics."""
        fields = [("index", "i8"), ("Z", "f8"), ("weight", "f8"), ("dt", "f8")]
        continuous = self.window is not None or self.metallicity_pdf is not None
        if continuous:
            fields.append(("Z_birth", "f8"))
            columns.extend(col for col in ("Z_birth", "Z") if col not in columns)
        if self.metallicity_pdf is not None:
            fields.append(("metallicity_pdf", "f8"))
            if "metallicity_pdf" not in columns:
                columns.append("metallicity_pdf")
        extra = np.empty(len(dt), dtype=fields)
        extra["index"], extra["Z"], extra["weight"], extra["dt"] = index, self.Z, weight, dt
        if continuous:
            extra["Z_birth"] = self.Z_birth
        if self.metallicity_pdf is not None:
            extra["metallicity_pdf"] = self.metallicity_pdf
        return extra

    def assemble(self, config, parts, columns, rate, num, index, obj_type, outcome):
        """Join the requested fields and integrate only tracks that matched a target."""
        if self.window is None:
            return merge_structured_data(parts)
        from ._galactic_births import add_galactic_output_columns, galactic_birth_columns

        parts.append(galactic_birth_columns(self.record, self.window, rate, num))
        add_galactic_output_columns(columns, config.milky_way.galactic_columns)
        data = merge_structured_data(parts)
        if not config.milky_way.enable_orbital_integration:
            return data

        from popkin.kinematics import OrbitIntegrator

        start = perf_counter()
        try:
            orbit = OrbitIntegrator(
                data=data, obj_type=obj_type, info_orbit=config.milky_way.orbit_columns, base_seed=index,
                birth_lookback_gyr=self.window.tau_max, **_orbit_options(config),
            )
            orbit.integrate(single_birth=True)
        except Exception as exc:
            raise OrbitIntegrationError(f"{type(exc).__name__}: {exc}") from exc
        finally:
            outcome.orbit_seconds = perf_counter() - start
        columns.extend(orbit.cols_orbit)
        return merge_structured_data([orbit.data, orbit.orbit_data])


@dataclass(frozen=True)
class BirthSamples:
    """Environment arrays shared read-only across batches and forked workers."""

    galactic: GalacticBirths | None = None
    cosmic: tuple[np.ndarray, np.ndarray] | None = None

    def track(self, index, fixed_Z, end_time_myr):
        if self.galactic is None:
            return TrackBirth(*population_track_metallicities(index, fixed_Z, self.cosmic), end_time_myr)
        record = self.galactic.records[index]
        window = self.galactic.windows[record["window"]]
        values = population_track_metallicities(index, float(record["Z"]), None)
        return TrackBirth(*values, window.tau_max * 1e3, record, window, self.galactic.system_count)


def _orbit_options(config):
    return dict(
        enable_smbh=config.milky_way.enable_smbh,
        enable_bar=config.milky_way.enable_bar, enable_spiral=config.milky_way.enable_spiral,
        enable_evolving_background=config.milky_way.enable_evolving_background,
        bar_parameters=config.milky_way.bar_parameters, spiral_parameters=config.milky_way.spiral_parameters,
        evolving_background_parameters=config.milky_way.evolving_background_parameters,
    )


def prepare_environment(config: PopulationConfig, population, bounds, size) -> BirthSamples:
    """Keep environment draws independent of the intrinsic grid's random stream."""
    environment = config.environment
    logger.info("Population environment: %s", environment, extra={"console": True})
    if environment is None:
        return BirthSamples()
    seed = np.random.SeedSequence(config.sampling_seed, spawn_key=(1,))
    if environment == "cosmos":
        from popkin.cosmos import Cosmos

        samples = Cosmos().sample_metallicities(size, bounds, rng=seed)
        for values in samples:
            values.setflags(write=False)
        return BirthSamples(cosmic=samples)

    if environment != "milky_way":
        raise ValueError(f"Unsupported population environment: {environment!r}")

    from ._galactic_births import prepare_galactic_births

    logger.info("Galactic birth sampling enabled. Orbit integration: %s. GW SNR: %s.",
                config.milky_way.enable_orbital_integration, getattr(config, "enable_gw_snr", False),
                extra={"console": True})
    if config.milky_way.enable_orbital_integration:
        from popkin.galaxies.MW.potential import galactic_orbit_potentials

        galactic_orbit_potentials(**_orbit_options(config))
        logger.info("Orbit potential options: evolving background=%s; SMBH=%s; bar=%s; spiral arms=%s.",
                    config.milky_way.enable_evolving_background, config.milky_way.enable_smbh,
                    config.milky_way.enable_bar, config.milky_way.enable_spiral, extra={"console": True})

    return BirthSamples(galactic=prepare_galactic_births(
        population, bounds, size, seed, max_evolution_time=config.max_evolution_time,
        milky_way_config=config.milky_way, logger=logger,
    ))
