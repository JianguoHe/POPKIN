"""Resolve a calculation's paths and load just the requested driver."""

from dataclasses import replace
from pathlib import Path
from secrets import randbits

from popkin.config import BSEConfig, POPBINConfig, POPSINConfig, SSEConfig, PopulationConfig, RunConfig
from popkin.config import model_defaults as model
from popkin.config.stellar import StellarSettings, bind_stellar, check_stellar
from popkin.runtime.logger import get_logger, run_logging
from popkin.runtime.report import run_report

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
    overrides = {"data_dir": (root / directory).resolve()}
    if isinstance(config, PopulationConfig):
        if config.sampling_seed is None:
            overrides["sampling_seed"] = randbits(128)
        if config.metallicity is None:
            overrides["metallicity"] = model.metallicity_range_for_pop[config.environment]
        if isinstance(config, POPBINConfig):
            overrides["gw_snr_parameters"] = {**model.gw_snr_parameters, **config.gw_snr_parameters}
    resolved = replace(config, **overrides)
    settings = StellarSettings(resolved.evolution, jit_enabled=resolved.jit_enabled)
    check_stellar(settings)

    from ._preflight import preflight

    logs = root / "logs"
    with run_logging(logs), run_report(logs, resolved) as report:
        logger.info("Starting %s in %s (jit_enabled=%s) run_id=%s", resolved.program, resolved.data_dir,
                    resolved.jit_enabled, report.run_id, extra={"console": True, "run_start": True})
        plan = preflight(resolved, report)
        resolved.data_dir.mkdir(parents=True, exist_ok=True)
        bind_stellar(settings)
        driver = _driver(resolved)
        if plan is None:
            driver(resolved, report)
        else:
            driver(resolved, report, plan)
    return resolved.data_dir
