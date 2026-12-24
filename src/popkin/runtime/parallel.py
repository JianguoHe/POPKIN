"""Indexed multiprocessing with console and file progress reporting."""

import time

import tqdm

from .logger import get_logger

logger = get_logger(__name__)

# Pass the callable and its input arrays once, keeping individual tasks small.
_worker = None


def _init_worker(task):
    global _worker
    _worker = task


def _run_index(index):
    return _worker(index)


def run_indexed(context, parallel, task, total, *, label, chunksize):
    """Run a fork-inherited callable once per index and flush worker queues."""
    start = time.monotonic()
    next_fraction = .05
    pool = context.Pool(processes=parallel, initializer=_init_worker, initargs=(task,))
    try:
        completed = pool.imap_unordered(_run_index, range(total), chunksize=chunksize)
        for done, _ in enumerate(tqdm.tqdm(
            completed, total=total, desc=f"Population synthesis progress ({label})", unit="sys",
        ), 1):
            fraction = done / total
            if done == total or fraction >= next_fraction:
                elapsed = time.monotonic() - start
                rate = done / elapsed if elapsed else 0.
                eta = (total - done) / rate if rate else float("nan")
                logger.info("Population progress (%s): %d/%d (%.1f%%), rate=%.1f sys/s, elapsed=%.0fs, eta=%.0fs",
                            label, done, total, fraction * 100, rate, elapsed, eta)
                while next_fraction <= fraction:
                    next_fraction += .05
        # Let queue feeder threads flush before signalling the writers.
        pool.close()
        pool.join()
    except BaseException:
        pool.terminate()
        pool.join()
        raise
