"""Single-star evolution driver."""

import pandas as pd

from popkin.config import SSEConfig
from popkin.runtime.logger import get_logger, timer
from popkin.stars.single_star import SingleStar
from popkin.tracks import process_single_star_data

logger = get_logger(__name__)


@timer("Single Star Evolution")
def sse(config: SSEConfig) -> None:
    """Run single-star evolution and save the result to CSV."""
    limits = dict(max_evolution_time_myr=config.max_evolution_time,
                  max_evolution_steps=config.max_evolution_steps)

    logger.info(
        f"Initializing single star: mass={config.mass:.2f} M_sun, Z={config.metallicity:.4f}, type={config.star_type}",
        extra={"console": True},
    )

    star = SingleStar(type=config.star_type, mass=config.mass, Z=config.metallicity, index=config.index, **limits)

    logger.info("Running evolution...", extra={"console": True})
    star.evolve()
    logger.info(f"Evolution completed: steps={len(star.data)}", extra={"console": True})

    star_data = process_single_star_data(star)
    df_star = pd.DataFrame(star_data)

    output_path = config.data_dir / "star.csv"
    df_star[config.output_columns].to_csv(output_path, header=True, index=False, float_format=f'%.{config.output_precision}g')
    logger.info(f"Data saved: {output_path}", extra={"console": True})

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
