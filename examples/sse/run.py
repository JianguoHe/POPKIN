"""Compare three single-star tracks using the same mass and physics."""

from pathlib import Path

from popkin import SSEConfig, run


if __name__ == "__main__":
    for Z in (0.001, 0.01, 0.02):
        config = SSEConfig(mass=20.0, metallicity=Z, data_dir=f"data/Z_{Z:g}")
        run(config, workspace=Path(__file__).resolve().parent)
