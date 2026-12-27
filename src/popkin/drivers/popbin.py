"""Binary-star population synthesis driver."""

from functools import partial

import numpy as np

from popkin.config import POPBINConfig
from popkin.drivers._population import PopulationBatch, run_population
from popkin.io.records import merge_structured_data
from popkin.population.selection import search_popbin_source
from popkin.runtime.jit import conditional_njit
from popkin.stars import BinaryStar, SingleStar
from popkin.tracks import process_binary_star_data, process_single_star_data

from ._environment import OrbitIntegrationError
from ._track import TrackResult


def create_binary(star1, star2, orbit_param, ecc, index, *, uses_separation,
                  end_time_myr, max_steps):
    """Pass the native grid coordinate to evolution, independent of the birth law."""
    sep, period = (orbit_param, 0.) if uses_separation else (0., orbit_param)
    return BinaryStar(star1=star1, star2=star2, sep=sep, period=period, ecc=ecc, index=index,
                      max_evolution_time_myr=end_time_myr, max_evolution_steps=max_steps)


def create_prefixed_star_data(star_name, star_data, cols_star):
    dtype = [(f"{star_name}_{col}", star_data.dtype[col]) for col in cols_star]
    out = np.empty(star_data.shape, dtype=dtype)

    for col, (new_name, _) in zip(cols_star, dtype):
        out[new_name] = star_data[col]

    return out


def popbin_main(batch: PopulationBatch, index: int) -> TrackResult:
    """Evolve and select one binary, including both component tracks."""
    config = batch.config
    m1, m2, orbit_param, ecc, weight = batch.parameters[index]
    birth = batch.birth(index)
    outcome = TrackResult(index)
    try:
        star1 = SingleStar(type=1, mass=m1, Z=birth.Z, index=index, max_evolution_steps=config.max_evolution_steps)
        star2 = SingleStar(type=1, mass=m2, Z=birth.Z, index=index, max_evolution_steps=config.max_evolution_steps)
        binary = create_binary(
            star1, star2, orbit_param, ecc, index,
            uses_separation=config.uses_separation, end_time_myr=birth.end_time_myr,
            max_steps=config.max_evolution_steps,
        )
    except (ValueError, ArithmeticError) as exc:
        return outcome.fail_initialization(birth.end_time_myr, exc)
    outcome.evolve(binary)
    if outcome.failure:
        return outcome

    star1_data = process_single_star_data(star1)
    star2_data = process_single_star_data(star2)
    data = process_binary_star_data(binary, star1, star2)
    try:
        dt, rate, num = birth.step_counts(data["time"], weight)
    except ValueError as exc:
        return outcome.fail(binary, "birth_counts", exc)

    present = None
    if num is not None:
        # A merger or disruption can leave one survivor. Only a track with
        # neither component left has no present-day system to count.
        destroyed = (data["type1"] == "massless") & (data["type2"] == "massless")
        rate[destroyed] = num[destroyed] = 0.
        present = num > 0.

    matches = []
    for filename, target in batch.targets:
        condition = search_popbin_source(star1_data, star2_data, data, target, present=present)
        if condition.any():
            matches.append((filename, condition))
    if not matches:
        return outcome
    outcome.matches = tuple(name for name, _ in matches)

    columns = list(config.output_columns["binary"])
    parts = [data, birth.metadata(columns, index, weight, dt)]
    for name, star_data in (("star1", star1_data), ("star2", star2_data)):
        if selected := config.output_columns.get(name):
            parts.append(create_prefixed_star_data(name, star_data, selected))
            columns.extend(f"{name}_{col}" for col in selected)

    try:
        result = birth.assemble(config, parts, columns, rate, num, index, "binary", outcome)
    except OrbitIntegrationError as exc:
        return outcome.fail(binary, "orbit", exc)
    if birth.window is not None and config.enable_gw_snr:
        from popkin.observables import calc_gw_snr

        snr = calc_gw_snr(data=result, orbit_integration=config.milky_way.enable_orbital_integration,
                          parameters=config.gw_snr_parameters)
        result = merge_structured_data([result, snr])
        columns.extend(snr.dtype.names)
    outcome.output_rows = batch.publish(
        result, columns, matches, ("type1", "type2"),
        component_events=(star1_data["event"], star2_data["event"]),
    )
    return outcome


@conditional_njit
def _compile_binary_kernels(binary):
    """Group frequent calls for compilation only, without advancing a track."""
    binary.save()
    binary.stellar_wind()
    binary.update()
    binary.star1.update()


def _warm_up(uses_separation):
    # Compiling these methods before either constructor improved throughput on
    # Apple Silicon. Use compile() so the calls above never run on a real binary.
    _compile_binary_kernels.compile((BinaryStar.class_type.instance_type,))
    star = SingleStar(type=1, mass=2.0, Z=0.02, index=1)
    companion = SingleStar(type=1, mass=1.0, Z=0.02, index=1)
    create_binary(star, companion, 1000.0, 0.0, 1, uses_separation=uses_separation,
                  end_time_myr=star.max_evolution_time_myr, max_steps=star.max_evolution_steps).evolve()


def popbin(config: POPBINConfig, report, plan) -> None:
    """Run binary population synthesis in the configured environment."""
    run_population(
        config, report, plan, popbin_main,
        partial(_warm_up, config.uses_separation), chunksize=50,
    )
