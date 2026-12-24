"""Binary-star population synthesis driver."""

from functools import partial

import numpy as np

from popkin.config import POPBINConfig
from popkin.drivers._population import PopulationBatch, run_population
from popkin.io.records import merge_structured_data
from popkin.population import BinaryInitialConditions, StellarPopulationModel
from popkin.population.selection import search_popbin_source
from popkin.runtime.logger import get_logger, timer
from popkin.stars import BinaryStar, SingleStar
from popkin.tracks import evolution_reached_endpoint, process_binary_star_data, process_single_star_data

logger = get_logger(__name__)


def create_binary(star1, star2, orbit_param, ecc, index, *, orbit_scheme,
                  end_time_myr, max_steps):
    if orbit_scheme == "sana2012":
        return BinaryStar(star1=star1, star2=star2, period=orbit_param, ecc=ecc, index=index,
                          max_evolution_time_myr=end_time_myr, max_evolution_steps=max_steps)

    if orbit_scheme == "hurley2002":
        return BinaryStar(star1=star1, star2=star2, sep=orbit_param, ecc=ecc, index=index,
                          max_evolution_time_myr=end_time_myr, max_evolution_steps=max_steps)

    raise ValueError(f"Unsupported orbit model: {orbit_scheme}")


def create_prefixed_star_data(star_name, star_data, cols_star):
    dtype = [(f"{star_name}_{col}", star_data.dtype[col]) for col in cols_star]
    out = np.empty(star_data.shape, dtype=dtype)

    for col, (new_name, _) in zip(cols_star, dtype):
        out[new_name] = star_data[col]

    return out


def popbin_main(batch: PopulationBatch, index: int) -> None:
    """Evolve and select one binary, including both component tracks."""
    config = batch.config
    m1, m2, orbit_param, ecc, weight = batch.parameters[index]
    birth = batch.birth(index)
    star1 = SingleStar(type=1, mass=m1, Z=birth.Z, index=index, max_evolution_steps=config.max_evolution_steps)
    star2 = SingleStar(type=1, mass=m2, Z=birth.Z, index=index, max_evolution_steps=config.max_evolution_steps)
    binary = create_binary(
        star1, star2, orbit_param, ecc, index,
        orbit_scheme=config.binary_orbit_scheme, end_time_myr=birth.end_time_myr,
        max_steps=config.max_evolution_steps,
    )
    try:
        binary.evolve()
    except Exception:
        logger.exception("Evolution failed for binary %s, m1=%.2f, m2=%.2f, orbit=%.2f, ecc=%.3f",
                         index, m1, m2, orbit_param, ecc, extra={"console": True})
        return
    if not evolution_reached_endpoint(binary):
        return

    star1_data = process_single_star_data(star1)
    star2_data = process_single_star_data(star2)
    data = process_binary_star_data(binary, star1, star2)
    try:
        dt, rate, num = birth.step_counts(data["time"], weight)
    except ValueError as exc:
        logger.error("Cannot count Galactic births for binary %s: %s", index, exc)
        return

    matches = []
    for filename, target in batch.targets:
        condition = search_popbin_source(star1_data, star2_data, data, target)
        if num is not None:
            condition &= num > 0
        if np.any(condition):
            matches.append((filename, condition))
    if not matches:
        return

    columns = list(config.output_columns["binary"])
    parts = [data, birth.metadata(columns, index, weight, dt)]
    for name, star_data in (("star1", star1_data), ("star2", star2_data)):
        if selected := config.output_columns.get(name):
            parts.append(create_prefixed_star_data(name, star_data, selected))
            columns.extend(f"{name}_{col}" for col in selected)

    result = birth.assemble(config, parts, columns, rate, num, index, "binary")
    if result is None:
        return
    if birth.window is not None and config.enable_gw_snr:
        from popkin.observables import calc_gw_snr

        snr = calc_gw_snr(data=result, orbit_integration=config.milky_way.enable_orbital_integration,
                          parameters=config.gw_snr_parameters)
        result = merge_structured_data([result, snr])
        columns.extend(snr.dtype.names)
    batch.publish(result, columns, matches, ("type1", "type2"))


def _warm_up(orbit_scheme):
    star = SingleStar(type=1, mass=2.0, Z=0.02, index=1)
    create_binary(star, star, 1000.0, 0.0, 1, orbit_scheme=orbit_scheme,
                  end_time_myr=star.max_evolution_time_myr, max_steps=star.max_evolution_steps).evolve()


@timer("Binary Population Synthesis")
def popbin(config: POPBINConfig) -> None:
    """Run binary population synthesis in the configured environment."""
    binary_config = BinaryInitialConditions(
        mass_ratio_scheme=config.binary_mass_ratio_scheme,
        orbit_scheme=config.binary_orbit_scheme,
        ecc_scheme=config.binary_ecc_scheme,
    )
    population = StellarPopulationModel(
        imf=config.imf_scheme, binary_fraction=config.binary_fraction, binary_config=binary_config,
    )
    if binary_config.orbit_scheme == "sana2012":
        orbit_range = tuple(10 ** value for value in config.log10_period_range)
    else:
        orbit_range = config.sep_range
    parameters = population.create_binary_star_parameter_space(
        m1_range=config.m1_range, m2_range=config.m2_range,
        orbit_param_range=orbit_range, n_grid=config.n_grid,
        sampling_method=config.sampling_method,
        random_seed=config.sampling_seed,
    )
    run_population(
        config, population, parameters, config.targets, popbin_main,
        partial(_warm_up, binary_config.orbit_scheme), chunksize=50,
    )
