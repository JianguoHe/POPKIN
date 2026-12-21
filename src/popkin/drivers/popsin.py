"""Single-star population synthesis driver."""

import multiprocessing as mp
import shutil

import numpy as np
import tqdm

from popkin.config.controls_default import (
    metallicity_range_for_pop, parallel, max_evolution_time_myr,
    milky_way_disk_qdf_parameters, milky_way_birth_metallicity_gradients,
    milky_way_bulge_parameters, milky_way_bulge_transfer_fraction,
    enable_galactic_bar, enable_galactic_spiral, milky_way_bar_parameters, milky_way_spiral_parameters,
    enable_evolving_background, milky_way_evolving_background_parameters,
    target_popsin, popsin_output_columns, simplify_output,
    output_format, output_precision,
    enable_orbital_integration, enable_smbh, info_orbit,
    jit_enabled, m_range, n_grid_popsin, imf_scheme, binary_fraction,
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
from popkin.population import StellarPopulationModel
from popkin.stars.single_star import SingleStar
from popkin.utils import (
    evolution_reached_endpoint,
    process_single_star_data,
    merge_structured_data, select_structured_data,
    search_popsin_source, population_metallicity_setup, population_output_name,
    population_track_metallicities,
)

logger = get_logger(__name__)

loaded_configs = apply_user_config(globals(), "inlist", "inlist_popsin")
log_loaded_configs(logger, loaded_configs)


_WORKER_GALACTIC_BIRTHS: GalacticBirths | None = None
_WORKER_FIXED_Z: float | None = None
_WORKER_ENRICHMENT_SAMPLES: tuple[np.ndarray, np.ndarray] | None = None
_WORKER_OUTPUT_QUEUES: dict[str, list] | None = None


def init_popsin_worker(galactic_births, fixed_Z, output_queues, enrichment_samples=None):
    """Share the parent process's birth records or cosmic metallicity draws."""
    global _WORKER_GALACTIC_BIRTHS, _WORKER_FIXED_Z
    global _WORKER_OUTPUT_QUEUES, _WORKER_ENRICHMENT_SAMPLES
    _WORKER_GALACTIC_BIRTHS = galactic_births
    _WORKER_FIXED_Z = fixed_Z
    _WORKER_ENRICHMENT_SAMPLES = enrichment_samples
    _WORKER_OUTPUT_QUEUES = output_queues


def put_output_data(filename, data):
    if _WORKER_OUTPUT_QUEUES is None:
        raise RuntimeError("popsin worker output queues have not been initialized")

    _WORKER_OUTPUT_QUEUES[filename][0].put(data)


def create_simplify_mask(star_data):
    mask = np.zeros(len(star_data), dtype=bool)

    if len(star_data) == 0:
        return mask

    mask[0] = True
    mask[1:] = star_data["type"][1:] != star_data["type"][:-1]
    mask |= star_data["event"] != ""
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


def popsin_main(args) -> None:
    galactic = _WORKER_GALACTIC_BIRTHS
    if (_WORKER_OUTPUT_QUEUES is None
            or (galactic is None and _WORKER_FIXED_Z is None and _WORKER_ENRICHMENT_SAMPLES is None)):
        raise RuntimeError("popsin worker has not been initialized")

    index, (mass, weight) = args
    is_milky_way = galactic is not None
    if is_milky_way:
        birth = galactic.records[index]
        window = galactic.windows[birth["window"]]
        Z_birth, evolution_Z, _ = population_track_metallicities(index, float(birth["Z"]), None)
        proposal_pdf = None
        end_time_myr = window.tau_max * 1e3
    else:
        Z_birth, evolution_Z, proposal_pdf = population_track_metallicities(
            index, _WORKER_FIXED_Z, _WORKER_ENRICHMENT_SAMPLES,
        )
        end_time_myr = max_evolution_time_myr

    star = SingleStar(type=1, mass=mass, Z=evolution_Z, index=index,
                      max_evolution_time_myr=end_time_myr)

    try:
        star.evolve()
    except Exception as e:
        logger.error(
            f"Evolution failed: {type(e).__name__}: {e} | "
            f"Initial params: index={index}, mass={mass:.2f}",
            extra={"console": True},
        )
        return

    if not evolution_reached_endpoint(star):
        return

    star_data = process_single_star_data(star)

    if is_milky_way:
        try:
            dt, rate, num = galactic_step_counts(star_data["time"], window, weight, galactic.system_count)
        except ValueError as e:
            logger.error("Cannot count Galactic births for star %s: %s", index, e)
            return
        # Complete disruption leaves no object in the present-day catalogue.
        destroyed = star_data["type"] == "massless"
        rate[destroyed] = num[destroyed] = 0.
    else:
        dt = np.diff(star_data["time"], append=star_data["time"][-1])

    files = []
    conditions = []
    for target in target_popsin:
        condition = search_popsin_source(star_data, target)
        if is_milky_way:
            eligible = num > 0
            # A requested transient is a track event, even if its row carries
            # no present-day count. Keep it with the track's original timestamp.
            if events := target.get("events"):
                eligible |= np.isin(star_data["event"], events)
            condition &= eligible
        if np.any(condition):
            files.append(population_output_name(target["filename"], population_environment, _WORKER_FIXED_Z))
            conditions.append(condition)

    if not files:
        return

    extra_dtype = [
        ("index", "i8"),
        ("Z", "f8"),
        ("weight", "f8"),
        ("dt", "f8"),
    ]
    is_cosmic = population_environment == "cosmos" and _WORKER_ENRICHMENT_SAMPLES is not None
    if is_milky_way or is_cosmic:
        extra_dtype.append(("Z_birth", "f8"))
    if is_cosmic:
        extra_dtype.append(("metallicity_pdf", "f8"))
    star_extra = np.zeros(len(star_data), dtype=extra_dtype)
    star_extra["index"] = index
    star_extra["Z"] = evolution_Z
    star_extra["weight"] = weight
    star_extra["dt"] = dt
    if is_milky_way or is_cosmic:
        star_extra["Z_birth"] = Z_birth
    if is_cosmic:
        star_extra["metallicity_pdf"] = proposal_pdf

    data_parts = [star_data, star_extra]
    cols_output = list(popsin_output_columns)
    if is_milky_way or is_cosmic:
        cols_output.extend(col for col in ("Z_birth", "Z") if col not in cols_output)
    if is_cosmic and "metallicity_pdf" not in cols_output:
        cols_output.append("metallicity_pdf")

    if is_milky_way:
        data_parts.append(galactic_birth_columns(birth, window, rate, num))
        add_galactic_output_columns(cols_output, population_environment_columns)

    star_data = merge_structured_data(data_parts)

    if is_milky_way and enable_orbital_integration:
        orbit = OrbitIntegrator(
            data=star_data,
            obj_type="single",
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
                f"Initial params: index={index}, mass={mass:.2f}",
                extra={"console": True},
            )
            return

        star_data = merge_structured_data([orbit.data, orbit.orbit_data])
        cols_output += orbit.cols_orbit

    if simplify_output:
        mask = create_simplify_mask(star_data)

        for filename, condition in zip(files, conditions):
            put_output_data(
                filename,
                select_structured_data(star_data, cols_output, mask | condition),
            )
    else:
        data_out = select_structured_data(star_data, cols_output)
        for filename in files:
            put_output_data(filename, data_out)


@timer("Single Population Synthesis")
def popsin() -> None:
    if population_environment in ("m31", "star_cluster"):
        raise NotImplementedError(
            f"Population environment {population_environment!r} is not implemented. "
            "Currently supported: 'milky_way', 'cosmos', or None."
        )
    if population_environment not in ("milky_way", "cosmos", None):
        raise ValueError("population_environment must be 'milky_way', 'cosmos', or None")

    if not target_popsin:
        raise ValueError(
            "Empty target list. Please provide at least one target source.\n"
            "Documentation reference: /src/popkin/config/controls_default.py"
        )

    metallicity_plan = population_metallicity_setup(
        population_environment, metallicity_range_for_pop,
    )
    if population_environment is None:
        logger.info(
            "Population environment: none. Birth rates, Galactic positions, "
            "and orbit integration are skipped.",
            extra={"console": True},
        )
    elif population_environment == "cosmos":
        logger.info(
            "Population environment: cosmos. Evolution tracks are saved for rate post-processing; "
            "Galactic birth sampling and orbit integration are skipped.",
            extra={"console": True},
        )
    else:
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
            "Population environment: Milky Way. Galactic birth sampling is enabled.",
            extra={"console": True},
        )
    logger.info(
        f"Population synthesis metallicity setup: {metallicity_plan.description}",
        extra={"console": True},
    )

    population = StellarPopulationModel(
        imf=imf_scheme,
        binary_fraction=binary_fraction,
    )
    logger.info(
        f"Initial population: IMF={population.imf.scheme}, "
        f"binary_fraction={population.binary_fraction!r}",
        extra={"console": True},
    )

    ini_parameter_space = population.create_single_star_parameter_space(
        mass_range=m_range,
        n_grid=n_grid_popsin,
        sampling_method=parameter_space_sampling_method,
        random_seed=parameter_space_random_seed,
    )

    tasks = list(enumerate(ini_parameter_space))
    worker_parallel = min(max(1, int(parallel)), len(tasks))

    mp.set_start_method("fork", force=True)

    if jit_enabled:
        logger.info("Warming up JIT compilation ...", extra={"console": True})
        SingleStar(type=1, mass=2.0, Z=0.02, index=1).evolve()

    galactic_births = enrichment_samples = None
    # Keep environmental draws independent of the initial mass grid.
    seed = np.random.SeedSequence(parameter_space_random_seed, spawn_key=(1,))
    if population_environment == "milky_way":
        galactic_births = prepare_galactic_births(
            population, metallicity_plan.bounds, len(tasks), seed,
            max_evolution_time_myr=max_evolution_time_myr,
            qdf_parameters=milky_way_disk_qdf_parameters,
            metallicity_gradients=milky_way_birth_metallicity_gradients,
            enable_evolving_background=enable_evolving_background,
            evolving_background_parameters=milky_way_evolving_background_parameters,
            bulge_parameters=milky_way_bulge_parameters,
            bulge_transfer_fraction=milky_way_bulge_transfer_fraction, logger=logger,
        )
    elif population_environment == "cosmos":
        enrichment_samples = Cosmos().sample_metallicities(len(tasks), metallicity_plan.bounds, rng=seed)
        for values in enrichment_samples:
            values.setflags(write=False)

    for batch in metallicity_plan.batches:
        logger.info(f"Starting evolution for {batch.label}", extra={"console": True})

        filenames = [
            population_output_name(target['filename'], population_environment, batch.value)
            for target in target_popsin
        ]
        clean_old_outputs(filenames)

        manager = OutputManager(
            parallel=worker_parallel,
            data_dir=paths.data,
            output_format=output_format,
            output_precision=output_precision,
            writer_count=1,
            queue_maxsize=4,
            batch_max_bytes=16 * 1024 ** 2,
            merge_workers=1,
        )
        queues = manager.start(filenames)

        logger.info(f"Parallel configuration: workers={worker_parallel}, chunksize=10", extra={"console": True})

        with mp.Pool(
            processes=worker_parallel,
            initializer=init_popsin_worker,
            initargs=(galactic_births, batch.value, queues, enrichment_samples),
        ) as pool:
            for _ in tqdm.tqdm(
                pool.imap_unordered(popsin_main, tasks, chunksize=10),
                total=len(tasks),
                desc=f"Population synthesis progress ({batch.label})",
                unit="sys",
            ):
                pass

        logger.info("Stopping OutputManager...", extra={"console": True})
        manager.stop()

        logger.info("Merging final files...", extra={"console": True})
        manager.merge_all(keep_batches=False)


if __name__ == "__main__":
    popsin()
