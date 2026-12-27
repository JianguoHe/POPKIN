"""Single-star evolution driver."""

import pandas as pd

from popkin.config import SSEConfig
from popkin.runtime.logger import get_logger
from popkin.stars.single_star import SingleStar
from popkin.tracks import process_single_star_data

from ._track import evolve_one

logger = get_logger(__name__)


def sse(config: SSEConfig, report) -> None:
    """Run single-star evolution and save the result to CSV."""
    limits = dict(max_evolution_time_myr=config.max_evolution_time,
                  max_evolution_steps=config.max_evolution_steps)

    logger.info(
        f"Initializing single star: mass={config.mass:.2f} M_sun, Z={config.metallicity:.4f}, type={config.star_type}",
        extra={"console": True},
    )

    def create_track():
        return SingleStar(config.star_type, config.metallicity, config.mass, config.index, **limits)

    with report.measure("processing"):
        star = evolve_one(create_track, config, report)

    with report.measure("output"):
        star_data = process_single_star_data(star)
        df_star = pd.DataFrame(star_data)

        df_star[config.output_columns].to_csv(config.data_dir / "star.csv", index=False,
                                               float_format=f"%.{config.output_precision}g")
        report.output("star.csv", len(df_star))

    _log_evolution_summary(df_star, config)


def _log_evolution_summary(data: pd.DataFrame, config: SSEConfig) -> None:
    """Log a compact evolution summary.

    Args:
        data: Evolution data.
    """
    df = data[
        (data["type"] != data["type"].shift()) | (data["event"] != "")
    ]

    columns_show = ["time", "type", "mass", "M_core", "R", "R_core", "L", "event"]

    logger.info(
        "\n%s\n%s\n%s",
        f"sse parameters: mass={config.mass:.2f} M_sun, Z={config.metallicity:.4f}, type={config.star_type}",
        "sse result:",
        df[columns_show].to_string(index=False),
        extra={"console": True},
    )
