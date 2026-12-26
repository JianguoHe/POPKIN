"""Check a run and prepare its actual draws before importing stellar kernels."""

from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

from popkin.config import BSEConfig, POPBINConfig, POPSINConfig, PopulationConfig
from popkin.config import model_defaults as model, output_defaults as output
from popkin.runtime.logger import get_logger
from popkin.tracks import (
    process_binary_star_data, process_single_star_data, struct_dtype_binary, struct_dtype_single,
)

if TYPE_CHECKING:
    from ._environment import BirthSamples
    from popkin.population.metallicity import PopulationMetallicityBatch

logger = get_logger(__name__)
_STAR_EVENTS = {"AIC", "ECSN", "CCSN", "PPISN", "PISN", "Ia"}
_BINARY_EVENTS = {"CE", "RLOF begin", "RLOF end", "merge", "disrupt"}


def _check_columns(name, selected, available, *, optional=False):
    if not isinstance(selected, list) or not all(isinstance(key, str) for key in selected):
        raise ValueError(f"{name} must be a list of column names")
    if not selected and not optional:
        raise ValueError(f"{name} cannot be empty")
    if len(set(selected)) != len(selected):
        raise ValueError(f"{name} contains duplicate columns")
    if invalid := set(selected).difference(available):
        raise ValueError(f"{name} has unavailable columns {sorted(invalid)}. Available: {sorted(available)}")


def _check_targets(config, samples, plan):
    from popkin.population.metallicity import population_output_name
    from popkin.population.selection import check_condition

    if not config.targets:
        raise ValueError("targets requires at least one target")
    seen = set()
    batches = [[] for _ in plan.batches]
    for i, target in enumerate(config.targets):
        label = f"targets[{i}]"
        if unknown := target.keys() - {"filename", "events", *samples}:
            raise ValueError(f"{label} has unknown fields {unknown}")
        name = target.get("filename")
        if (not isinstance(name, str) or not name.strip() or name in (".", "..")
                or Path(name).name != name or "\0" in name or "\\" in name):
            raise ValueError(f"{label}.filename must be a base filename, got {name!r}")
        for batch, names in zip(plan.batches, batches):
            filename = population_output_name(name, config.environment, batch.value)
            if filename.casefold() in seen:
                raise ValueError(f"{label}.filename must be unique, duplicate {filename!r}")
            seen.add(filename.casefold())
            names.append((filename, target))
        for field, sample in samples.items():
            check_condition(f"{label}.{field}", target.get(field), sample)
        events = target.get("events")
        if events is None:
            continue
        if "star" in samples:
            events = {"star": events}
        if not isinstance(events, dict) or events.keys() - samples.keys():
            raise ValueError(f"{label}.events must map {list(samples)} to event lists")
        for key, values in events.items():
            allowed = _BINARY_EVENTS if key == "binary" else _STAR_EVENTS
            if not isinstance(values, list) or any(not isinstance(v, str) or v not in allowed for v in values):
                raise ValueError(f"{label}.events for {key} must be a list from {sorted(allowed)}")
    return tuple(tuple(names) for names in batches)


def _check_galaxy(config):
    mw = config.milky_way
    _check_columns("milky_way.galactic_columns", mw.galactic_columns, output.galactic_columns, optional=True)
    if mw.enable_orbital_integration:
        for group, columns in mw.orbit_columns.items():
            if group not in output.info_orbit:
                raise ValueError(f"Unknown milky_way.orbit_columns group {group!r}")
            _check_columns(f"milky_way.orbit_columns[{group!r}]", columns, output.info_orbit[group], optional=True)
        if getattr(config, "enable_gw_snr", False) and "dist" not in mw.orbit_columns.get("Galactic", []):
            raise ValueError("GW SNR with orbit integration requires 'dist' in milky_way.orbit_columns['Galactic']")
    if getattr(config, "enable_gw_snr", False):
        from popkin.observables.gravitational_waves import detector_quantity

        for key in ("t_obs_yr", "arm_length_m"):
            detector_quantity(config.gw_snr_parameters[key])


def _check_dependencies(config):
    required = ["numba", "pandas"]
    if isinstance(config, PopulationConfig):
        required.extend(["scipy", "tqdm"])
        if config.output_format in ("parquet", "hdf5"):
            required.append("pyarrow" if config.output_format == "parquet" else "tables")
        if config.environment == "milky_way":
            required.extend(["galpy", "agama"])
        if config.environment in ("milky_way", "cosmos"):
            required.append("astropy")
        if getattr(config, "enable_gw_snr", False):
            required.append("legwork")
    if missing := [name for name in required if find_spec(name) is None]:
        raise ImportError(f"{config.program} requires {', '.join(missing)} for these settings. See README.md.")


def _grid(config):
    from popkin.population import BinaryInitialConditions, StellarPopulationModel

    binary = isinstance(config, POPBINConfig)
    binary_config = BinaryInitialConditions(
        mass_ratio_scheme=config.binary_mass_ratio_scheme,
        orbit_scheme=config.binary_orbit_scheme, ecc_scheme=config.binary_ecc_scheme,
    ) if binary else None
    population = StellarPopulationModel(
        imf=config.imf_scheme, binary_fraction=config.binary_fraction, binary_config=binary_config,
    )
    name = "m1_range" if binary else "m_range"
    low, high = getattr(config, name)
    imf = population.imf
    if low < imf.mass_min or high > imf.mass_max:
        raise ValueError(f"{name} must be within [{imf.mass_min}, {imf.mass_max}] for {imf.scheme}")
    common = dict(n_grid=config.n_grid, sampling_method=config.sampling_method, random_seed=config.sampling_seed)
    if not binary:
        parameters = population.create_single_star_parameter_space(mass_range=config.m_range, **common)
    else:
        if binary_config.orbit_scheme == "sana2012":
            low, high = config.log10_period_range
            if low < model.log10_P_min or high > model.log10_P_max:
                raise ValueError(f"log10_period_range must be within [{model.log10_P_min}, {model.log10_P_max}]")
            orbit_range = (10. ** low, 10. ** high)
        else:
            orbit_range = config.sep_range
            if orbit_range[0] < model.sep_min or orbit_range[1] > model.sep_max:
                raise ValueError(f"sep_range must be within [{model.sep_min}, {model.sep_max}]")
        parameters = population.create_binary_star_parameter_space(
            m1_range=config.m1_range, m2_range=config.m2_range, orbit_param_range=orbit_range, **common,
        )
    parameters.setflags(write=False)
    return population, parameters


@dataclass(frozen=True)
class PopulationPlan:
    parameters: np.ndarray
    births: BirthSamples
    batches: tuple[tuple[PopulationMetallicityBatch, tuple[tuple[str, dict], ...]], ...]


def preflight(config, report):
    """Validate against the same labelled arrays that will be filtered and saved."""
    star = SimpleNamespace(data=np.zeros(2, dtype=struct_dtype_single))
    single = process_single_star_data(star)
    binary = process_binary_star_data(SimpleNamespace(data=np.zeros(2, dtype=struct_dtype_binary)), star, star)
    if not isinstance(config, PopulationConfig):
        if config.index >= 2**32:
            raise ValueError("index must be a random seed in [0, 2**32)")
        fields = single.dtype.names
        if isinstance(config, BSEConfig):
            fields = binary.dtype.names
            _check_columns("star_output_columns", config.star_output_columns, single.dtype.names)
        _check_columns("output_columns", config.output_columns, fields)
        _check_dependencies(config)
        report.total_systems = 1
        report.start_batch(f"Z={config.metallicity}", 1)
        return None

    from popkin.population.metallicity import population_metallicity_setup
    from ._environment import prepare_environment

    plan = population_metallicity_setup(config.environment, config.metallicity)
    extra = {"index", "weight", "dt", "Z"}
    if config.environment:
        extra.add("Z_birth")
    if config.environment == "cosmos":
        extra.add("metallicity_pdf")
    if config.environment == "milky_way":
        extra.update(output.galactic_columns)
        _check_galaxy(config)
    if isinstance(config, POPSINConfig):
        samples = {"star": single}
        _check_columns("output_columns", config.output_columns, extra.union(single.dtype.names))
    else:
        samples = {"binary": binary, "star1": single, "star2": single}
        columns = config.output_columns
        if "binary" not in columns or columns.keys() - samples.keys():
            raise ValueError("output_columns requires 'binary' and optionally 'star1' and 'star2'")
        _check_columns("output_columns['binary']", columns["binary"], extra.union(binary.dtype.names))
        for key in ("star1", "star2"):
            _check_columns(f"output_columns[{key!r}]", columns.get(key, []), single.dtype.names, optional=True)
    targets = _check_targets(config, samples, plan)
    _check_dependencies(config)
    with report.measure("sampling"):
        population, parameters = _grid(config)
        size = len(parameters)
        report.total_systems = size * len(plan.batches)
        report.workers = min(config.parallel, size)
        logger.info("Grid: %d systems x %d batches = %d tracks, %s, IMF=%s, binary_fraction=%r, "
                    "sampling=%s, seed=%s, weight/batch=%.10g", size, len(plan.batches), report.total_systems,
                    plan.description, population.imf.scheme, population.binary_fraction, config.sampling_method,
                    config.sampling_seed, parameters[:, -1].sum(), extra={"console": True})
        births = prepare_environment(config, population, plan.bounds, size)
    return PopulationPlan(parameters, births, tuple(zip(plan.batches, targets)))
