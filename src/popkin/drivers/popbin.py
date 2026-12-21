"""Binary star population synthesis driver."""

from dataclasses import dataclass
import multiprocessing as mp
import os
import queue
import shutil
import time

import numpy as np
import tqdm

from popkin.config.controls_default import (
    parallel, metallicity_range_for_pop, max_evolution_time_myr,
    milky_way_disk_qdf_parameters, milky_way_birth_metallicity_gradients,
    milky_way_bulge_parameters, milky_way_bulge_transfer_fraction,
    enable_galactic_bar, enable_galactic_spiral, milky_way_bar_parameters, milky_way_spiral_parameters,
    enable_evolving_background, milky_way_evolving_background_parameters,
    imf_scheme, binary_fraction,
    target_popbin, popbin_output_columns, simplify_output, output_format, output_precision,
    enable_orbital_integration, enable_smbh, info_orbit, enable_gw_snr, gw_snr_parameters, jit_enabled,
    binary_mass_ratio_scheme, binary_orbit_scheme, binary_ecc_scheme,
    n_grid_popbin, m1_range, m2_range, log10_P_range, sep_range,
    parameter_space_sampling_method, parameter_space_random_seed,
    population_environment, population_environment_columns,
)
from popkin.config.logger import get_logger, timer
from popkin.config.output_manager import OutputManager
from popkin.config.paths import paths
from popkin.config.user_config import apply_user_config, log_loaded_configs
from popkin.cosmos import Cosmos
from popkin.drivers._galactic_births import (
    GalacticBirths, add_galactic_output_columns, galactic_birth_columns,
    galactic_step_counts, prepare_galactic_births,
)
from popkin.galaxies.MW.potential import galactic_orbit_potentials
from popkin.kinematics.orbit import OrbitIntegrator
from popkin.observables.gravitational_waves import calc_gw_snr
from popkin.population import BinaryInitialConditions, StellarPopulationModel
from popkin.stars.binary_star import BinaryStar
from popkin.stars.single_star import SingleStar
from popkin.utils import (
    evolution_reached_endpoint,
    process_single_star_data, process_binary_star_data,
    merge_structured_data, select_structured_data,
    search_popbin_source, population_metallicity_setup, population_output_name,
    population_track_metallicities,
)

logger = get_logger(__name__)

POPBIN_PROGRESS_LOG_STEP = 0.05

loaded_configs = apply_user_config(globals(), "inlist", "inlist_popbin")
log_loaded_configs(logger, loaded_configs)


@dataclass(frozen=True)
class _WorkerBatch:
    parameter_space: np.ndarray
    orbit_scheme: str
    targets: tuple  # (output filename, target filter) pairs
    output_queues: dict
    fixed_Z: float | None
    cosmic_metallicities: tuple[np.ndarray, np.ndarray] | None
    galactic_births: GalacticBirths | None


_WORKER_BATCH: _WorkerBatch | None = None
_WORKER_QUEUE_CURSOR = 0


def init_popbin_worker(batch):
    """Share batch data under fork; each task receives only its row index."""
    global _WORKER_BATCH, _WORKER_QUEUE_CURSOR
    _WORKER_BATCH = batch
    _WORKER_QUEUE_CURSOR = os.getpid()


def put_output_data(filename, data):
    """Put data into any available output queue; poll with wait when all queues are full."""
    global _WORKER_QUEUE_CURSOR

    queues = _WORKER_BATCH.output_queues[filename]
    n_queues = len(queues)

    start = _WORKER_QUEUE_CURSOR % n_queues
    _WORKER_QUEUE_CURSOR += 1

    for offset in range(n_queues):
        try:
            queues[(start + offset) % n_queues].put_nowait(data)
            return
        except queue.Full:
            pass

    while True:
        for offset in range(n_queues):
            try:
                queues[(start + offset) % n_queues].put(data, block=True, timeout=0.05)
                return
            except queue.Full:
                continue


def create_binary(star1, star2, orbit_param, ecc, index, *, orbit_scheme,
                  end_time_myr=max_evolution_time_myr):
    if orbit_scheme == "sana2012":
        return BinaryStar(star1=star1, star2=star2, period=orbit_param, ecc=ecc, index=index,
                          max_evolution_time_myr=end_time_myr)

    if orbit_scheme == "hurley2002":
        return BinaryStar(star1=star1, star2=star2, sep=orbit_param, ecc=ecc, index=index,
                          max_evolution_time_myr=end_time_myr)

    raise ValueError(f"Unsupported orbit model: {orbit_scheme}")


def create_prefixed_star_data(star_name, star_data, cols_star):
    dtype = [(f"{star_name}_{col}", star_data.dtype[col]) for col in cols_star]
    out = np.empty(star_data.shape, dtype=dtype)

    for col, (new_name, _) in zip(cols_star, dtype):
        out[new_name] = star_data[col]

    return out


def create_simplify_mask(binary_data):
    mask = np.zeros(len(binary_data), dtype=bool)
    if len(binary_data) == 0:
        return mask

    mask[0] = True
    mask[1:] = (
        (binary_data["type1"][1:] != binary_data["type1"][:-1]) |
        (binary_data["type2"][1:] != binary_data["type2"][:-1])
    )
    mask |= binary_data["event"] != ""
    return mask


def clean_old_outputs(filenames):
    removed = 0

    for filename in filenames:
        for path in paths.data.glob(f"{filename}.*"):
            if path.is_file():
                path.unlink()
                removed += 1
            elif path.is_dir():
                shutil.rmtree(path)
                removed += 1

    if removed:
        logger.info(f"[Cleanup] Deleted old outputs: {removed}", extra={"console": True})


def log_population_progress(done, total, start_time, batch, next_fraction):
    """Log coarse-grained population-synthesis progress for batch/server runs."""
    if total <= 0:
        return next_fraction

    fraction = done / total
    if done < total and fraction < next_fraction:
        return next_fraction

    elapsed = time.time() - start_time
    rate = done / elapsed if elapsed > 0 else 0.0
    remaining = (total - done) / rate if rate > 0 else float("nan")

    logger.info(
        f"Population progress ({batch}): {done}/{total} "
        f"({fraction:.1%}), rate={rate:.1f} sys/s, "
        f"elapsed={elapsed:.0f}s, eta={remaining:.0f}s",
        extra={"console": False},
    )

    while next_fraction <= fraction:
        next_fraction += POPBIN_PROGRESS_LOG_STEP
    return next_fraction


def popbin_main(index: int) -> None:
    batch = _WORKER_BATCH
    if batch is None:
        raise RuntimeError("popbin worker has not been initialized")

    m1, m2, orbit_param, ecc, weight = batch.parameter_space[index]
    galactic = batch.galactic_births
    if galactic is not None:
        birth = galactic.records[index]
        window = galactic.windows[birth["window"]]
        Z_birth, evolution_Z, _ = population_track_metallicities(index, float(birth["Z"]), None)
        end_time_myr = window.tau_max * 1e3
    else:
        Z_birth, evolution_Z, proposal_pdf = population_track_metallicities(
            index, batch.fixed_Z, batch.cosmic_metallicities,
        )
        end_time_myr = max_evolution_time_myr

    star1 = SingleStar(type=1, mass=m1, Z=evolution_Z, index=index)
    star2 = SingleStar(type=1, mass=m2, Z=evolution_Z, index=index)
    binary = create_binary(
        star1, star2, orbit_param, ecc, index,
        orbit_scheme=batch.orbit_scheme, end_time_myr=end_time_myr,
    )

    try:
        binary.evolve()
    except Exception as e:
        logger.error(
            f"Evolution failed: {type(e).__name__}: {e} | "
            f"Initial params: index={index}, m1={m1:.2f}, m2={m2:.2f}, orbit={orbit_param:.2f}, ecc={ecc:.3f}",
            extra={"console": True},
        )
        return

    if not evolution_reached_endpoint(binary):
        return

    star1_data = process_single_star_data(star1)
    star2_data = process_single_star_data(star2)
    binary_data = process_binary_star_data(binary, star1, star2)

    if galactic is not None:
        try:
            dt, rate, num = galactic_step_counts(binary_data["time"], window, weight, galactic.system_count)
        except ValueError as e:
            logger.error("Cannot count Galactic births for system %s: %s", index, e)
            return
    else:
        dt = np.diff(binary_data["time"], append=binary_data["time"][-1])

    matches = []

    for filename, target in batch.targets:
        condition = search_popbin_source(star1_data, star2_data, binary_data, target)
        if galactic is not None:
            condition &= num > 0
        if np.any(condition):
            matches.append((filename, condition))

    if not matches:
        return

    extra_dtype = [
        ("index", "i8"),
        ("Z", "f8"),
        ("weight", "f8"),
        ("dt", "f8"),
    ]
    is_cosmic = batch.cosmic_metallicities is not None
    if galactic is not None or is_cosmic:
        extra_dtype.append(("Z_birth", "f8"))
    if is_cosmic:
        extra_dtype.append(("metallicity_pdf", "f8"))
    binary_extra = np.empty(len(binary_data), dtype=extra_dtype)
    binary_extra["index"] = index
    binary_extra["Z"] = evolution_Z
    binary_extra["weight"] = weight
    binary_extra["dt"] = dt
    if galactic is not None or is_cosmic:
        binary_extra["Z_birth"] = Z_birth
    if is_cosmic:
        binary_extra["metallicity_pdf"] = proposal_pdf

    data_parts = [binary_data, binary_extra]
    cols_output = list(popbin_output_columns["binary"])
    if galactic is not None or is_cosmic:
        cols_output.extend(col for col in ("Z_birth", "Z") if col not in cols_output)
    if is_cosmic and "metallicity_pdf" not in cols_output:
        cols_output.append("metallicity_pdf")

    for star_name, star_data in [("star1", star1_data), ("star2", star2_data)]:
        cols_star = popbin_output_columns.get(star_name)
        if not cols_star:
            continue

        data_parts.append(create_prefixed_star_data(star_name, star_data, cols_star))
        cols_output += [f"{star_name}_{col}" for col in cols_star]

    if galactic is not None:
        data_parts.append(galactic_birth_columns(birth, window, rate, num))
        add_galactic_output_columns(cols_output, population_environment_columns)

    binary_data = merge_structured_data(data_parts)

    if galactic is not None:
        if enable_orbital_integration:
            orbit = OrbitIntegrator(
                data=binary_data,
                obj_type="binary",
                info_orbit=info_orbit,
                base_seed=index,
                enable_smbh=enable_smbh,
                enable_bar=enable_galactic_bar, enable_spiral=enable_galactic_spiral,
                enable_evolving_background=enable_evolving_background,
                bar_parameters=milky_way_bar_parameters, spiral_parameters=milky_way_spiral_parameters,
                evolving_background_parameters=milky_way_evolving_background_parameters,
                birth_lookback_gyr=window.tau_max,
            )

            try:
                orbit.integrate(single_birth=True)
            except Exception as e:
                logger.error(
                    f"Orbit integration failed: {type(e).__name__}: {e} | "
                    f"Initial params: index={index}, m1={m1:.2f}, m2={m2:.2f}, orbit={orbit_param:.2f}, ecc={ecc:.3f}",
                    extra={"console": True},
                )
                return

            binary_data = merge_structured_data([orbit.data, orbit.orbit_data])
            cols_output += orbit.cols_orbit

        if enable_gw_snr:
            gw_snr_data = calc_gw_snr(
                data=binary_data, orbit_integration=enable_orbital_integration,
                parameters=gw_snr_parameters,
            )
            binary_data = merge_structured_data([binary_data, gw_snr_data])
            cols_output += list(gw_snr_data.dtype.names)

    if simplify_output:
        mask = create_simplify_mask(binary_data)

        for filename, condition in matches:
            put_output_data(
                filename,
                select_structured_data(binary_data, cols_output, mask | condition),
            )
    else:
        data_out = select_structured_data(binary_data, cols_output)
        for filename, _ in matches:
            put_output_data(filename, data_out)


@timer("Binary Population Synthesis")
def popbin() -> None:
    # Check that target sources are configured.
    if not target_popbin:
        raise ValueError(
            "Empty target list. Please provide at least one target source.\n"
            "Documentation reference: /src/popkin/config/controls_default.py"
        )

    # Validate and log the population environment.
    if population_environment == "milky_way":
        if enable_orbital_integration:
            galactic_orbit_potentials(
                enable_smbh=enable_smbh, enable_bar=enable_galactic_bar,
                enable_spiral=enable_galactic_spiral, enable_evolving_background=enable_evolving_background,
                bar_parameters=milky_way_bar_parameters, spiral_parameters=milky_way_spiral_parameters,
                evolving_background_parameters=milky_way_evolving_background_parameters,
            )
            logger.info("Orbit potential options: evolving background=%s; SMBH=%s; bar=%s; spiral arms=%s.",
                        enable_evolving_background, enable_smbh, enable_galactic_bar, enable_galactic_spiral,
                        extra={"console": True})
        logger.info(
            "Population environment: Milky Way. Galactic birth sampling is enabled; "
            f"orbit integration is {'enabled' if enable_orbital_integration else 'disabled'}; "
            f"GW SNR calculation is {'enabled' if enable_gw_snr else 'disabled'}.",
            extra={"console": True},
        )
    elif population_environment == "cosmos":
        logger.info(
            "Population environment: cosmos.",
            extra={"console": True},
        )
    elif population_environment is None:
        logger.info(
            "Population environment: none.",
            extra={"console": True},
        )
    elif population_environment in ("m31", "star_cluster"):
        raise NotImplementedError(
            f"Population environment {population_environment!r} is not implemented. "
            "Currently supported: 'milky_way', 'cosmos', or None."
        )
    else:
        raise ValueError("population_environment must be 'milky_way', 'cosmos', or None")

    metallicity_plan = population_metallicity_setup(
        population_environment, metallicity_range_for_pop,
    )

    logger.info(
        f"Population synthesis metallicity setup: {metallicity_plan.description}",
        extra={"console": True},
    )

    binary_config = BinaryInitialConditions(
        mass_ratio_scheme=binary_mass_ratio_scheme,
        orbit_scheme=binary_orbit_scheme,
        ecc_scheme=binary_ecc_scheme,
    )
    population = StellarPopulationModel(
        imf=imf_scheme,
        binary_fraction=binary_fraction,
        binary_config=binary_config,
    )
    logger.info(
        f"Initial population: IMF={population.imf.scheme}, "
        f"binary_fraction={population.binary_fraction!r}",
        extra={"console": True},
    )

    if binary_config.orbit_scheme == "sana2012":
        orbit_param_range = (10 ** log10_P_range[0], 10 ** log10_P_range[1])
    elif binary_config.orbit_scheme == "hurley2002":
        orbit_param_range = sep_range
    else:
        raise ValueError(f"Unsupported orbit model: {binary_config.orbit_scheme}")

    ini_parameter_space = population.create_binary_star_parameter_space(
        m1_range=m1_range,
        m2_range=m2_range,
        orbit_param_range=orbit_param_range,
        n_grid=n_grid_popbin,
        sampling_method=parameter_space_sampling_method,
        random_seed=parameter_space_random_seed,
    )

    ini_parameter_space.setflags(write=False)
    n_systems = len(ini_parameter_space)

    logger.info(
        f"Parameter space generated: systems={n_systems}, "
        f"sampling_method={parameter_space_sampling_method}, "
        f"random_seed={parameter_space_random_seed}, "
        f"total_weight={ini_parameter_space[:, 4].sum():.10g}",
        extra={"console": True},
    )

    mp.set_start_method("fork", force=True)

    if jit_enabled:
        logger.info("Warming up JIT compilation ...", extra={"console": True})
        star = SingleStar(type=1, mass=2.0, Z=0.02, index=1)
        create_binary(
            star, star, 1000.0, 0.0, 1,
            orbit_scheme=binary_config.orbit_scheme,
        ).evolve()

    worker_parallel = max(1, int(parallel))

    galactic_births = cosmic_metallicities = None
    # Keep environmental draws independent of the initial mass and orbit grid.
    seed = np.random.SeedSequence(parameter_space_random_seed, spawn_key=(1,))
    if population_environment == "milky_way":
        galactic_births = prepare_galactic_births(
            population, metallicity_plan.bounds, n_systems, seed,
            max_evolution_time_myr=max_evolution_time_myr,
            qdf_parameters=milky_way_disk_qdf_parameters,
            metallicity_gradients=milky_way_birth_metallicity_gradients,
            enable_evolving_background=enable_evolving_background,
            evolving_background_parameters=milky_way_evolving_background_parameters,
            bulge_parameters=milky_way_bulge_parameters,
            bulge_transfer_fraction=milky_way_bulge_transfer_fraction, logger=logger,
        )
    elif population_environment == "cosmos":
        cosmic_metallicities = Cosmos().sample_metallicities(n_systems, metallicity_plan.bounds, rng=seed)
        for values in cosmic_metallicities:
            values.setflags(write=False)

    for batch in metallicity_plan.batches:
        logger.info(f"Starting evolution for {batch.label}", extra={"console": True})

        targets = tuple(
            (population_output_name(target["filename"], population_environment, batch.value), target)
            for target in target_popbin
        )
        filenames = [filename for filename, _ in targets]
        clean_old_outputs(filenames)

        manager = OutputManager(
            parallel=worker_parallel,
            data_dir=paths.data,
            output_format=output_format,
            output_precision=output_precision,
        )
        queues = manager.start(filenames)

        logger.info(f"Parallel configuration: workers={worker_parallel}, chunksize=50", extra={"console": True})

        progress_start = time.time()
        next_progress_fraction = POPBIN_PROGRESS_LOG_STEP
        completed_tasks = 0

        worker_batch = _WorkerBatch(
            ini_parameter_space, binary_config.orbit_scheme, targets, queues,
            batch.value, cosmic_metallicities, galactic_births,
        )
        pool = mp.Pool(processes=worker_parallel, initializer=init_popbin_worker, initargs=(worker_batch,))
        try:
            for _ in tqdm.tqdm(
                pool.imap_unordered(popbin_main, range(n_systems), chunksize=50),
                total=n_systems,
                desc=f"Population synthesis progress ({batch.label})",
                unit="sys",
            ):
                completed_tasks += 1
                next_progress_fraction = log_population_progress(
                    completed_tasks,
                    n_systems,
                    progress_start,
                    batch,
                    next_progress_fraction,
                )
            pool.close()
            logger.info("Waiting for worker pool to finish flushing outputs...", extra={"console": True})
            pool.join()
        except Exception:
            pool.terminate()
            pool.join()
            raise

        logger.info("Stopping OutputManager...", extra={"console": True})
        manager.stop()

        logger.info("Merging final files...", extra={"console": True})
        manager.merge_all(keep_batches=False)


if __name__ == "__main__":
    popbin()
