"""Resolve a calculation's paths and load just the requested driver."""

from dataclasses import replace
from pathlib import Path

from popkin.config import BSEConfig, POPBINConfig, POPSINConfig, SSEConfig, RunConfig
from popkin.config.stellar import StellarSettings, bind_stellar
from popkin.runtime.logger import get_logger, run_logging

logger = get_logger(__name__)


def _driver(config):
    if isinstance(config, SSEConfig):
        from .sse import sse
        return sse
    if isinstance(config, BSEConfig):
        from .bse import bse
        return bse
    if isinstance(config, POPSINConfig):
        from .popsin import popsin
        return popsin
    if isinstance(config, POPBINConfig):
        from .popbin import popbin
        return popbin
    raise TypeError("Expected an SSEConfig, BSEConfig, POPSINConfig or POPBINConfig")


def run(config: RunConfig, *, workspace: str | Path = ".") -> Path:
    """Run one calculation and return its output directory.

    By default the workspace is the current directory. Relative data_dir
    values are resolved inside it. Stellar physics and JIT choices must
    agree across calls within one interpreter.
    """
    if not isinstance(config, (SSEConfig, BSEConfig, POPSINConfig, POPBINConfig)):
        raise TypeError("Expected an SSEConfig, BSEConfig, POPSINConfig or POPBINConfig")
    root = Path(workspace).expanduser().resolve()
    directory = Path(config.data_dir).expanduser() if config.data_dir is not None else Path("data") / config.program
    resolved = replace(config, data_dir=(root / directory).resolve())
    bind_stellar(StellarSettings(resolved.evolution, jit_enabled=resolved.jit_enabled))
    with run_logging(root / "logs"):
        logger.info("Starting %s in %s (jit_enabled=%s)", resolved.program, resolved.data_dir,
                    resolved.jit_enabled, extra={"console": True})
        driver = _driver(resolved)
        resolved.data_dir.mkdir(parents=True, exist_ok=True)
        driver(resolved)
        logger.info("Completed %s", resolved.program, extra={"console": True})
    return resolved.data_dir
