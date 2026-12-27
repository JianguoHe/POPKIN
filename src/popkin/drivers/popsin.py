"""Single-star population synthesis driver."""

import numpy as np

from popkin.config import POPSINConfig
from popkin.drivers._population import PopulationBatch, run_population
from popkin.population.selection import search_popsin_source
from popkin.stars import SingleStar
from popkin.tracks import process_single_star_data

from ._environment import OrbitIntegrationError
from ._track import TrackResult


def popsin_main(batch: PopulationBatch, index: int) -> TrackResult:
    """Evolve and select one single star."""
    config = batch.config
    mass, weight = batch.parameters[index]
    birth = batch.birth(index)
    outcome = TrackResult(index)
    try:
        star = SingleStar(type=1, mass=mass, Z=birth.Z, index=index,
                          max_evolution_time_myr=birth.end_time_myr, max_evolution_steps=config.max_evolution_steps)
    except (ValueError, ArithmeticError) as exc:
        return outcome.fail_initialization(birth.end_time_myr, exc)
    outcome.evolve(star)
    if outcome.failure:
        return outcome

    data = process_single_star_data(star)
    try:
        dt, rate, num = birth.step_counts(data["time"], weight)
    except ValueError as exc:
        return outcome.fail(star, "birth_counts", exc)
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
        return outcome
    outcome.matches = tuple(name for name, _ in matches)

    columns = list(config.output_columns)
    parts = [data, birth.metadata(columns, index, weight, dt)]
    try:
        result = birth.assemble(config, parts, columns, rate, num, index, "single", outcome)
    except OrbitIntegrationError as exc:
        return outcome.fail(star, "orbit", exc)
    batch.publish(result, columns, matches, ("type",))
    return outcome


def _warm_up():
    SingleStar(type=1, mass=2.0, Z=0.02, index=1).evolve()


def popsin(config: POPSINConfig, report, plan) -> None:
    """Run single-star population synthesis in the configured environment."""
    run_population(
        config, report, plan, popsin_main, _warm_up,
        chunksize=10, writer_options=dict(writer_count=1, queue_maxsize=4,
                                         batch_max_bytes=16 * 1024 ** 2, merge_workers=1),
    )
