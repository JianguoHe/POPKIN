"""Binary-star evolution driver."""

import pandas as pd

from popkin.config import BSEConfig
from popkin.runtime.logger import get_logger, timer
from popkin.stars.single_star import SingleStar
from popkin.stars.binary_star import BinaryStar
from popkin.tracks import process_single_star_data, process_binary_star_data

logger = get_logger(__name__)


@timer("Binary Star Evolution")
def bse(config: BSEConfig) -> None:
    """Run binary-star evolution and save results to CSV."""
    limits = dict(max_evolution_time_myr=config.max_evolution_time,
                  max_evolution_steps=config.max_evolution_steps)

    logger.info(
        f"Initializing binary: m1={config.m1:.2f} M_sun, m2={config.m2:.2f} M_sun, "
        f"Z={config.metallicity:.4f}, ecc={config.ecc:.3f}",
        extra={"console": True},
    )

    star1 = SingleStar(type=config.type1, mass=config.m1, Z=config.metallicity, index=config.index, **limits)
    star2 = SingleStar(type=config.type2, mass=config.m2, Z=config.metallicity, index=config.index, **limits)
    logger.info("Single-star instances created")

    if config.period is not None:
        binary = BinaryStar(star1=star1, star2=star2, period=config.period, ecc=config.ecc, index=config.index, **limits)
        logger.info(f"Initialized from orbital period: period={config.period:.2f} days", extra={"console": True})
    else:
        binary = BinaryStar(star1=star1, star2=star2, sep=config.sep, ecc=config.ecc, index=config.index, **limits)
        logger.info(f"Initialized from semi-major axis: sep={config.sep:.2f} R_sun", extra={"console": True})

    logger.info("Running evolution...", extra={"console": True})
    try:
        binary.evolve()
        logger.info(f"Evolution completed: steps={len(binary.data)}", extra={"console": True})
    except Exception as e:
        logger.error(f"Evolution failed: {type(e).__name__}: {e}", extra={"console": True})
        raise

    star1_data = process_single_star_data(star1)
    star2_data = process_single_star_data(star2)
    binary_data = process_binary_star_data(binary, star1, star2)

    df_star1 = pd.DataFrame(star1_data)
    df_star2 = pd.DataFrame(star2_data)
    df_binary = pd.DataFrame(binary_data)

    with open(config.data_dir / "binary.csv", "w") as file:
        df_binary[config.output_columns].to_csv(file, header=True, index=False, float_format=f'%.{config.output_precision}g')

    with open(config.data_dir / "star1.csv", "w") as file:
        df_star1[config.star_output_columns].to_csv(file, header=True, index=False, float_format=f'%.{config.output_precision}g')

    with open(config.data_dir / "star2.csv", "w") as file:
        df_star2[config.star_output_columns].to_csv(file, header=True, index=False, float_format=f'%.{config.output_precision}g')

    logger.info(f"Data saved: {config.data_dir}", extra={"console": True})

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
