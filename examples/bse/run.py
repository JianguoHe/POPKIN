"""Evolve one binary with an explicit common-envelope efficiency."""

from pathlib import Path

from popkin import BSEConfig, EvolutionConfig, run


config = BSEConfig(
    m1=20.0, m2=2.0, metallicity=0.02,
    period=1000.0,   # Days. Use sep in solar radii to specify a separation.
    ecc=0.0,
    index=2129,
    evolution=EvolutionConfig(ce_alpha=0.8),
)


if __name__ == "__main__":
    run(config, workspace=Path(__file__).resolve().parent)
