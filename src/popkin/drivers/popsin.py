"""Single-star population synthesis driver."""

import numpy as np

from popkin.config import POPSINConfig
from popkin.drivers._population import PopulationBatch, run_population
from popkin.population import StellarPopulationModel
from popkin.population.selection import search_popsin_source
from popkin.runtime.logger import get_logger, timer
from popkin.stars import SingleStar
from popkin.tracks import evolution_reached_endpoint, process_single_star_data

logger = get_logger(__name__)


def popsin_main(batch: PopulationBatch, index: int) -> None:
    """Evolve and select one single star."""
    config = batch.config
    mass, weight = batch.parameters[index]
    birth = batch.birth(index)
    star = SingleStar(type=1, mass=mass, Z=birth.Z, index=index,
                      max_evolution_time_myr=birth.end_time_myr, max_evolution_steps=config.max_evolution_steps)
    try:
        star.evolve()
    except Exception:
        logger.exception("Evolution failed for star %s, mass=%.2f", index, mass, extra={"console": True})
        return
    if not evolution_reached_endpoint(star):
        return

    data = process_single_star_data(star)
    try:
        dt, rate, num = birth.step_counts(data["time"], weight)
    except ValueError as exc:
        logger.error("Cannot count Galactic births for star %s: %s", index, exc)
        return
    if num is not None:
        destroyed = data["type"] == "massless"
        rate[destroyed] = num[destroyed] = 0.

    matches = []
    for filename, target in batch.targets:
        condition = search_popsin_source(data, target)
        if num is not None:
            eligible = num > 0
            # An explicitly requested transient keeps its original timestamp
            # even if the row carries no present-day count.
            if events := target.get("events"):
                eligible |= np.isin(data["event"], events)
            condition &= eligible
        if np.any(condition):
            matches.append((filename, condition))
    if not matches:
        return

    columns = list(config.output_columns)
    parts = [data, birth.metadata(columns, index, weight, dt)]
    result = birth.assemble(config, parts, columns, rate, num, index, "single")
    if result is not None:
        batch.publish(result, columns, matches, ("type",))


def _warm_up():
    SingleStar(type=1, mass=2.0, Z=0.02, index=1).evolve()


@timer("Single Population Synthesis")
def popsin(config: POPSINConfig) -> None:
    """Run single-star population synthesis in the configured environment."""
    population = StellarPopulationModel(imf=config.imf_scheme, binary_fraction=config.binary_fraction)
    parameters = population.create_single_star_parameter_space(
        mass_range=config.m_range, n_grid=config.n_grid,
        sampling_method=config.sampling_method,
        random_seed=config.sampling_seed,
    )
    run_population(
        config, population, parameters, config.targets, popsin_main, _warm_up,
        chunksize=10, writer_options=dict(writer_count=1, queue_maxsize=4,
                                         batch_max_bytes=16 * 1024 ** 2, merge_workers=1),
    )
