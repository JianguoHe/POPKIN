"""Shared Milky Way birth sampling and present-day counts for population drivers."""

from dataclasses import dataclass

import numpy as np

from popkin.galaxies import MilkyWay
from popkin.galaxies.MW.birth_sampling import BIRTH_COORDINATE_COLUMNS, PopulationBirthWindow


@dataclass(frozen=True)
class GalacticBirths:
    records: np.ndarray
    windows: tuple[PopulationBirthWindow, ...]
    system_count: float


def prepare_galactic_births(
        population, bounds, n_systems, seed, *, max_evolution_time_myr,
        qdf_parameters, bulge_parameters, bulge_transfer_fraction, logger,
        enable_evolving_background=False, evolving_background_parameters=None,
        metallicity_gradients=None,
):
    """Prepare the Galactic model and draw births in the parent process."""
    galaxy = MilkyWay(Z=bounds, population=population,
                      bulge_transfer_fraction=bulge_transfer_fraction,
                      metallicity_gradients=metallicity_gradients)
    galaxy.prepare_birth_sampler(
        qdf_parameters=qdf_parameters,
        bulge_parameters=bulge_parameters,
        enable_evolving_background=enable_evolving_background,
        evolving_background_parameters=evolving_background_parameters,
    )
    windows = galaxy.population_birth_windows()
    if not windows:
        raise ValueError("No Milky Way formation mass in the configured Z interval")
    required_end_myr = max(window.tau_max for window in windows) * 1e3
    if max_evolution_time_myr < required_end_myr:
        raise ValueError(
            f"This Milky Way metallicity interval requires max_evolution_time_myr >= {required_end_myr:g} Myr"
        )
    births, birth_windows = galaxy.sample_population_births(n_systems, rng=seed)
    total_formed_mass = sum(window.formed_mass for window in birth_windows)
    logger.info(
        f"Prepared {n_systems:,} Galactic births in {len(birth_windows)} windows; "
        f"formed mass in the selected Z interval = {total_formed_mass:.4g} Msun",
        extra={"console": True},
    )
    window_counts = np.bincount(births["window"], minlength=len(birth_windows))
    for window, count in zip(birth_windows, window_counts, strict=True):
        logger.info(
            f"{window.origin}, {window.tau_min:g}-{window.tau_max:g} Gyr: "
            f"Z fraction={window.metallicity_fraction:.4g}, formed mass={window.formed_mass:.4g} Msun, "
            f"assigned systems={count:,}"
        )
    return GalacticBirths(births, birth_windows, total_formed_mass / galaxy.average_system_mass)


def galactic_step_counts(time_myr, window, weight, galactic_system_count):
    """Count forward steps in a 1 Gyr window with constant formation rate."""
    lower, upper = window.tau_min * 1e3, window.tau_max * 1e3
    if upper - lower != 1000. or lower % 1000. != 0.:
        raise ValueError("Galactic counts require a 1 Gyr window on integer ages")
    start, stop = np.searchsorted(time_myr, (lower, upper))
    if stop == len(time_myr) or time_myr[start] != lower or time_myr[stop] != upper:
        raise ValueError(f"Evolution track is missing a birth-window boundary at {lower:g} or {upper:g} Myr")

    dt = np.diff(time_myr, append=time_myr[-1])
    rate = np.zeros(len(time_myr))
    # The mass of the window is already in its sampling probability. Within
    # the window, a constant SFR assigns each row its fraction of the duration.
    rate[start:stop] = np.where(dt[start:stop] > 0., weight * galactic_system_count / 1e9, 0.)
    return dt, rate, rate * (dt * 1e6)


def galactic_birth_columns(birth, window, rate, num):
    """Attach the same birth metadata to each row of one evolution track."""
    data = np.empty(len(rate), dtype=[
        ("origin", "U20"), ("tau_min", "f8"), ("tau_max", "f8"), ("rate", "f8"), ("num", "f8"),
    ] + [(name, "f8") for name in BIRTH_COORDINATE_COLUMNS])
    data["origin"] = window.origin
    data["tau_min"] = window.tau_min
    data["tau_max"] = window.tau_max
    data["rate"] = rate
    data["num"] = num
    for name in BIRTH_COORDINATE_COLUMNS:
        data[name] = birth[name]
    return data


def add_galactic_output_columns(columns, environment_columns):
    selected = environment_columns.get("milky_way", [])
    columns.extend(name for name in selected if name not in columns)
    if "origin" in selected:
        columns.extend(name for name in ("tau_min", "tau_max") if name not in columns)
