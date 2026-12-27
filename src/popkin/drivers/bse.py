"""Binary-star evolution driver."""

import pandas as pd

from popkin.config import BSEConfig
from popkin.runtime.logger import get_logger
from popkin.stars.single_star import SingleStar
from popkin.stars.binary_star import BinaryStar
from popkin.tracks import process_single_star_data, process_binary_star_data

from ._track import evolve_one

logger = get_logger(__name__)


def bse(config: BSEConfig, report) -> None:
    """Run binary-star evolution and save results to CSV."""
    limits = dict(max_evolution_time_myr=config.max_evolution_time,
                  max_evolution_steps=config.max_evolution_steps)

    logger.info(
        f"Initializing binary: m1={config.m1:.2f} M_sun, m2={config.m2:.2f} M_sun, "
        f"Z={config.metallicity:.4f}, ecc={config.ecc:.3f}",
        extra={"console": True},
    )

    def create_track():
        first = SingleStar(config.type1, config.metallicity, config.m1, config.index, **limits)
        second = SingleStar(config.type2, config.metallicity, config.m2, config.index, **limits)
        orbit = dict(period=config.period) if config.period is not None else dict(sep=config.sep)
        return BinaryStar(first, second, ecc=config.ecc, index=config.index, **orbit, **limits)

    with report.measure("processing"):
        binary = evolve_one(create_track, config, report)
        star1, star2 = binary.star1, binary.star2

    with report.measure("output"):
        star1_data = process_single_star_data(star1)
        star2_data = process_single_star_data(star2)
        binary_data = process_binary_star_data(binary, star1, star2)

        df_star1 = pd.DataFrame(star1_data)
        df_star2 = pd.DataFrame(star2_data)
        df_binary = pd.DataFrame(binary_data)

        for name, frame, columns in (
            ("binary.csv", df_binary, config.output_columns),
            ("star1.csv", df_star1, config.star_output_columns),
            ("star2.csv", df_star2, config.star_output_columns),
        ):
            frame[columns].to_csv(config.data_dir / name, index=False, float_format=f"%.{config.output_precision}g")
            report.output(name, len(frame))

    _log_evolution_summary(df_binary, config)


def _log_evolution_summary(data: pd.DataFrame, config: BSEConfig) -> None:
    """Log a compact evolution summary.

    Args:
        data: Binary evolution data.
    """
    df = data[
        (data["type1"] != data["type1"].shift()) |
        (data["type2"] != data["type2"].shift()) |
        (data["event"] != "")
    ]

    columns_show = [
        "time", "ecc", "period", "sep", "type1", "type2",
        "m1", "m2", "mc1", "mc2", "R1_div_RL1", "R2_div_RL2", "event",
    ]

    logger.info(
        "\n%s\n%s\n%s",
        f"bse parameters: m1={config.m1:.2f} M_sun, m2={config.m2:.2f} M_sun, Z={config.metallicity:.4f}, ecc={config.ecc:.3f}",
        "bse result:",
        df[columns_show].to_string(index=False),
        extra={"console": True},
    )
