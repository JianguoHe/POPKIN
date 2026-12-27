"""Evolve a small binary grid and save both stellar and orbital quantities."""

from pathlib import Path

from popkin import POPBINConfig, run


config = POPBINConfig(
    jit_enabled=False,  # Skip compilation for this small grid.
    environment=None,
    metallicity=0.02,
    n_grid=3,
    m1_range=(5.0, 30.0),
    q_range=(0.1, 1.0),  # M2/M1
    binary_orbit_scheme="sana2012",  # Extrapolate the O-star law to lower masses and longer periods.
    log10_period_range=(0.5, 4.0),  # log10(P/day)
    sampling_method="jitter",
    sampling_seed=11,
    parallel=2,
    max_evolution_time=120.0,
    targets=[{"filename": "binaries", "binary": "bound"}],
    output_columns={
        "binary": ["index", "time", "m1", "m2", "type1", "type2", "period",
                   "ecc", "event", "state", "bound", "weight", "dt", "Z"],
        "star1": ["R", "L"],
        "star2": ["R", "L"],
    },
)


if __name__ == "__main__":
    run(config, workspace=Path(__file__).resolve().parent)
