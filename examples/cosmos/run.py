"""Sample continuous cosmic metallicities and save the proposal densities."""

from pathlib import Path

from popkin import POPBINConfig, run


config = POPBINConfig(
    jit_enabled=False,  # Skip compilation for this small grid.
    environment="cosmos",
    metallicity=(0.0001, 0.03),
    n_grid=2,
    m1_range=(5.0, 40.0),
    sampling_seed=11,
    parallel=2,
    max_evolution_time=120.0,
    targets=[{"filename": "cosmic_binaries"}],
    output_columns={"binary": ["index", "time", "type1", "type2", "m1", "m2",
                               "event", "bound", "weight", "dt", "Z"]},
    output_format="npy",
)


if __name__ == "__main__":
    run(config, workspace=Path(__file__).resolve().parent)
