"""Indexed multiprocessing with console and file progress reporting."""

from multiprocessing import TimeoutError
import time

import tqdm

from .logger import get_logger

logger = get_logger(__name__)

# Pass the callable and its input arrays once, keeping individual tasks small.
_worker = None


class _Progress(tqdm.tqdm):
    # Avoid leaving a monitor thread alive when the next batch forks.
    monitor_interval = 0


def _init_worker(task):
    global _worker
    _worker = task


def _run_chunk(indices):
    return [_worker(index) for index in indices]


def _results(pool, total, chunksize, check_writers):
    # Poll between chunks even if all workers are blocked by a full output queue.
    chunks = (range(i, min(i + chunksize, total)) for i in range(0, total, chunksize))
    pending = pool.imap_unordered(_run_chunk, chunks)
    while True:
        try:
            results = pending.next(timeout=1.)
        except TimeoutError:
            check_writers()
            continue
        except StopIteration:
            return
        check_writers()
        yield from results


def run_indexed(context, parallel, task, total, *, label, chunksize, record, check_writers):
    """Run a fork-inherited callable once per index and flush worker queues."""
    start = time.monotonic()
    next_fraction = .05
    pool = context.Pool(processes=parallel, initializer=_init_worker, initargs=(task,))
    try:
        completed = _results(pool, total, chunksize, check_writers)
        for done, result in enumerate(_Progress(
            completed, total=total, desc=f"Population synthesis progress ({label})", unit="sys",
        ), 1):
            record(result)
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
