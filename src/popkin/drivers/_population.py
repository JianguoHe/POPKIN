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
from popkin.runtime.logger import get_logger
from popkin.runtime.parallel import run_indexed

from ._environment import BirthSamples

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

    def failure_inputs(self, index):
        birth = self.birth(index)
        row = self.parameters[index]
        values = dict(Z_birth=birth.Z_birth, Z=birth.Z, weight=row[-1])
        if self.config.program == "popsin":
            return dict(**values, mass=row[0])
        orbit = "sep_rsun" if self.config.uses_separation else "period_days"
        return dict(**values, m1=row[0], m2=row[1], ecc=row[3], **{orbit: row[2]})

    def publish(self, data, columns, matches, type_fields, *, component_events=()):
        """Preserve the first row, transitions, events and each target's matched rows."""
        if not self.config.simplify_output:
            result = select_structured_data(data, columns)
            for name, _ in matches:
                self._put(name, result)
            return (len(result),) * len(matches)

        keep = data["event"] != ""
        keep[0] = True
        for events in component_events:
            keep |= events != ""
        for key in type_fields:
            keep[1:] |= data[key][1:] != data[key][:-1]
        lengths = []
        for name, condition in matches:
            result = select_structured_data(data, columns, keep | condition)
            self._put(name, result)
            lengths.append(len(result))
        return tuple(lengths)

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


def run_population(config, report, plan, evolve, warm_up, *, chunksize, writer_options=None):
    """Reuse the validated grid and birth draws for each metallicity."""
    context = mp.get_context("fork")
    if config.jit_enabled:
        logger.info("Warming up JIT compilation ...", extra={"console": True})
        with report.measure("jit_warmup"):
            warm_up()

    size = len(plan.parameters)
    # Keep large runs batched, but give small grids enough work for each worker.
    chunksize = min(chunksize, max(1, size // (4 * report.workers)))
    initial_weight = plan.parameters[:, -1].sum()
    for metallicity, named_targets in plan.batches:
        logger.info("Starting evolution for %s", metallicity.label, extra={"console": True})
        filenames = [name for name, _ in named_targets]
        report.start_batch(metallicity.label, size, filenames, initial_weight)
        manager = OutputManager(
            parallel=report.workers, data_dir=config.data_dir, output_format=config.output_format,
            output_precision=config.output_precision, context=context, **(writer_options or {}),
        )
        logger.info("Parallel configuration: workers=%d, chunksize=%d", report.workers, chunksize,
                    extra={"console": True})
        try:
            with report.measure("output"):
                queues = manager.start(filenames)
            batch = PopulationBatch(config, plan.parameters, plan.births, metallicity.value, named_targets, queues)
            with report.measure("processing"):
                run_indexed(context, report.workers, partial(evolve, batch), size,
                            label=metallicity.label, chunksize=chunksize,
                            record=partial(report.record, inputs=batch.failure_inputs),
                            check_writers=manager.check_writer_failures)
            with report.measure("output"):
                manager.stop()
            if report.counts.failed_systems == size:
                # No valid track reached the output stage. This is not a
                # successful empty selection and must not erase a prior run.
                manager.abort()
                logger.warning("All tracks failed for %s. Previous catalogues retained.", metallicity.label)
                continue
            with report.measure("merge"):
                manager.merge_all(expected_rows=report.expected_rows, on_output=report.output)
        except BaseException:
            manager.abort()
            raise
