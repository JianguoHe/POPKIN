"""Select compact remnants on two single-star metallicity grids."""

from pathlib import Path

from popkin import POPSINConfig, run


config = POPSINConfig(
    jit_enabled=False,  # Skip compilation for this small grid.
    environment=None,
    metallicity=[0.002, 0.02],
    n_grid=16,
    m_range=(10.0, 70.0),
    sampling_seed=7,
    max_evolution_time=100.0,
    parallel=2,
    targets=[{"filename": "remnants", "star": "(type == 'NS') | (type == 'BH')"}],
    output_columns=["index", "time", "type", "mass", "event", "weight", "dt", "Z"],
    output_format="csv",
)


if __name__ == "__main__":
    run(config, workspace=Path(__file__).resolve().parent)
