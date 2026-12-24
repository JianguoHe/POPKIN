"""Draw Galactic births and follow their orbits. Requires Agama and galpy."""

from pathlib import Path

from popkin import MilkyWayConfig, POPSINConfig, run


config = POPSINConfig(
    jit_enabled=False,  # Skip compilation for this small grid.
    environment="milky_way",
    metallicity=(0.0001, 0.06),
    n_grid=12,
    m_range=(1.0, 30.0),
    sampling_seed=11,
    parallel=2,
    milky_way=MilkyWayConfig(
        enable_orbital_integration=True,
        enable_evolving_background=True,
        birth_metallicity_gradients={"high_alpha_disk": {(3.0, 5.0): -0.030}},
        disk_star_formation_rate={"low_alpha_disk": (1.9,) + (0.5,) * 12},
        birth_radial_fractions={"low_alpha_disk": {
            (0.0, 1.0): (.05, .10, .35, .25, .15, .07, .03),
        }},
    ),
    targets=[{"filename": "galactic_stars"}],
    output_columns=["index", "time", "type", "mass", "weight", "dt", "Z"],
    output_format="csv",
)


if __name__ == "__main__":
    run(config, workspace=Path(__file__).resolve().parent)
