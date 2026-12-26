"""Run-scoped logging for POPKIN without changing the host application's handlers."""

from contextlib import contextmanager
from functools import wraps
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
import time
from typing import Callable


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


class _RunFileHandler(RotatingFileHandler):
    """Keep each divider with the opening record, including during log rotation."""

    def format(self, record):
        line = super().format(record)
        if getattr(record, "run_start", False) and self.stream.tell():
            rule = "=" * 100
            return f"{rule}\n\n\n{rule}\n{line}"
        return line


@contextmanager
def run_logging(logs_dir: Path):
    """Attach and close only this run's handlers, including on failure."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("popkin")
    old_level, old_propagate = logger.level, logger.propagate
    formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                                  datefmt="%Y-%m-%d %H:%M:%S")
    file = _RunFileHandler(logs_dir / "popkin.log", maxBytes=20 * 1024**2,
                           backupCount=5, encoding="utf-8")
    console = logging.StreamHandler(sys.stdout)
    console.addFilter(lambda record: bool(getattr(record, "console", False)))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        for handler in (file, console):
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        yield
    finally:
        for handler in (file, console):
            logger.removeHandler(handler)
            handler.close()
        logger.setLevel(old_level)
        logger.propagate = old_propagate


def timer(name: str | None = None, console: bool = False) -> Callable:
    """Timing decorator.

    Args:
        name: Timer name. Defaults to the wrapped function name.
        console: Whether to show timer logs in the console.

    Returns:
        Decorator function.

    Example:
            >>> @timer("Evolution")
        ... def evolve():
        ...     pass

        >>> @timer(console=True)
        ... def quick_calc():
        ...     pass
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            timer_name = name or func.__name__
            logger = get_logger(func.__module__)
            extra = {"console": console}

            start = time.time()
            logger.info("Started: %s", timer_name, extra=extra)

            try:
                result = func(*args, **kwargs)
                elapsed = time.time() - start
                logger.info(
                    "Completed: %s | elapsed=%.3fs",
                    timer_name, elapsed, extra=extra
                )
                return result
            except Exception as e:
                elapsed = time.time() - start
                logger.error(
                    "Failed: %s | elapsed=%.3fs | error=%s",
                    timer_name, elapsed, e, extra=extra
                )
                raise

        return wrapper

    return decorator
