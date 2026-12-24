"""Shared POPSIN and POPBIN batch execution and catalogue output."""

from dataclasses import dataclass, field
from functools import partial
import multiprocessing as mp
import os
import queue

import numpy as np

from popkin.config import PopulationConfig
from popkin.io.output_manager import OutputManager
from popkin.io.records import select_structured_data
from popkin.population.metallicity import population_metallicity_setup, population_output_name
from popkin.runtime.jit import jit_enabled
from popkin.runtime.logger import get_logger
from popkin.runtime.parallel import run_indexed

from ._environment import BirthSamples, prepare_environment

logger = get_logger(__name__)


@dataclass
class PopulationBatch:
    """A grid shared by forked workers. Each task receives only a row index."""

    config: PopulationConfig
    parameters: np.ndarray
    births: BirthSamples
    fixed_Z: float | None
    targets: tuple[tuple[str, dict], ...]
    output_queues: dict
    _cursor: int = field(default=0, init=False)

    def birth(self, index):
        return self.births.track(index, self.fixed_Z, self.config.max_evolution_time)

    def publish(self, data, columns, matches, type_fields):
        """Preserve the first row, transitions, events and each target's matched rows."""
        if not self.config.simplify_output:
            result = select_structured_data(data, columns)
            for name, _ in matches:
                self._put(name, result)
            return

        keep = data["event"] != ""
        keep[0] = True
        for key in type_fields:
            keep[1:] |= data[key][1:] != data[key][:-1]
        for name, condition in matches:
            self._put(name, select_structured_data(data, columns, keep | condition))

    def _put(self, name, data):
        queues = self.output_queues[name]
        if len(queues) == 1:
            queues[0].put(data)
            return
        start = (os.getpid() + self._cursor) % len(queues)
        self._cursor += 1
        ordered = queues[start:] + queues[:start]
        timeout = 0.
        while True:
            for out in ordered:
                try:
                    out.put(data, timeout=timeout)
                    return
                except queue.Full:
                    continue
            timeout = .05


def run_population(config, population, parameters, targets, evolve, warm_up, *, chunksize, writer_options=None):
    """Prepare the environment once and reuse the same grid for each metallicity."""
    if not targets:
        raise ValueError("Empty target list. Please provide at least one target source.")
    environment = config.environment
    plan = population_metallicity_setup(environment, config.metallicity)
    logger.info("Population synthesis metallicity setup: %s", plan.description, extra={"console": True})
    logger.info("Initial population: IMF=%s, binary_fraction=%r", population.imf.scheme,
                population.binary_fraction, extra={"console": True})
    parameters.setflags(write=False)
    size = len(parameters)
    logger.info("Parameter space generated: systems=%d, sampling_method=%s, random_seed=%s, total_weight=%.10g",
                size, config.sampling_method, config.sampling_seed,
                parameters[:, -1].sum(), extra={"console": True})
    context = mp.get_context("fork")
    parallel = min(max(1, int(config.parallel)), size)
    if jit_enabled:
        logger.info("Warming up JIT compilation ...", extra={"console": True})
        warm_up()

    births = prepare_environment(config, population, plan.bounds, size)
    for metallicity in plan.batches:
        logger.info("Starting evolution for %s", metallicity.label, extra={"console": True})
        named_targets = tuple(
            (population_output_name(target["filename"], environment, metallicity.value), target)
            for target in targets
        )
        filenames = [name for name, _ in named_targets]
        manager = OutputManager(
            parallel=parallel, data_dir=config.data_dir, output_format=config.output_format,
            output_precision=config.output_precision, context=context, **(writer_options or {}),
        )
        manager.clean_old_outputs(filenames)
        logger.info("Parallel configuration: workers=%d, chunksize=%d", parallel, chunksize,
                    extra={"console": True})
        try:
            queues = manager.start(filenames)
            batch = PopulationBatch(config, parameters, births, metallicity.value, named_targets, queues)
            run_indexed(context, parallel, partial(evolve, batch), size,
                        label=metallicity.label, chunksize=chunksize)
            manager.stop()
        except BaseException:
            manager.abort()
            raise
        manager.merge_all(keep_batches=False)
