"""Copy this file to a working directory and run python run.py.

Change MODE below, or select a mode for one run with e.g. python run.py popbin.
Results go to data/<mode>/ next to this file. See logs/popkin.log for progress.
Check logs/run_summary.json for matches and step limits, logs/failed_systems.csv
for any failed tracks and logs/run_config.json for the actual settings and seed.
Reusing the same output names replaces earlier results.
"""

import argparse
from pathlib import Path

from popkin import BSEConfig, EvolutionConfig, MilkyWayConfig, POPBINConfig, POPSINConfig, SSEConfig, run

MODE = "sse"  # "sse", "bse", "popsin" or "popbin"

# For help without running a calculation, try these in a terminal.
# python -m popkin describe fryer2012_rapid
# python -m popkin search --mode popbin


def make_config(mode):
    """Build only the selected calculation. Masses are in solar masses."""
    # Shared stellar physics. Change jit_enabled in the individual mode below.
    config_evol = EvolutionConfig(
        # Remnants: "fryer2012_rapid", "fryer2012_delayed", "mandel2020", "maltsev2025"
        ccsn_remnant_prescription="maltsev2025",
        ccsn_remnant_maltsev_fallback=0.5,  # Fallback fraction for maltsev2025
        ccsn_kick_prescription="maxwellian",  # "zero", "maxwellian", "lognormal", "mandel2020"
        ccsn_kick_maxwellian_sigma=217.0,     # km/s, for Maxwellian kicks
        wind_model="merritt2026",  # "hurley2000", "belczynski2010", "merritt2026"
        # Binary mass transfer and common-envelope evolution
        mass_accretion_model="rotation dependent",  # Also "half accretion" or "thermal equilibrium"
        ce_alpha=1.0,
        ce_lambda_prescription="xl2010",  # "xl2010" or "wjl2016"
    )

    # SSE — one star
    if mode == "sse":
        return SSEConfig(
            jit_enabled=False,
            mass=10.0,
            metallicity=0.02,  # Metal mass fraction Z
            index=10,          # Random seed for this track
            evolution=config_evol,
        )

    # BSE — one binary
    if mode == "bse":
        return BSEConfig(
            jit_enabled=False,
            m1=20.0, m2=2.0, metallicity=0.02,
            period=1000.0,  # Days. Replace this line with sep=... in solar radii to use separation.
            ecc=0.0,
            index=2129,
            evolution=config_evol,
        )

    # Population runs use JIT by default. For a quick test, try jit_enabled=False,
    # environment=None, metallicity=0.02 and n_grid=20 (POPSIN) or 5 (POPBIN).
    # For "milky_way" or "cosmos", use metallicity=None or a (Z_min, Z_max) tuple.
    # With environment=None, use a fixed Z or a list of Z values for separate runs.
    # The Milky Way sampler requires Agama. Keep orbits off for other environments.
    config_mw = MilkyWayConfig(
        enable_orbital_integration=False,
        enable_evolving_background=False,
        enable_bar=False,
        enable_spiral=False,
    )

    # Both examples select black holes. If none match, no catalogue is written.
    # To see all eligible systems, use targets=[{"filename": "all"}].
    # Output formats include "parquet", "csv", "npy" and "hdf5".
    # simplify_output=True also keeps initial rows, type changes and events.
    # For present-day Galactic counts, filter the rows again and sum num.

    # POPSIN — single-star population
    if mode == "popsin":
        return POPSINConfig(
            jit_enabled=True,
            environment="milky_way",
            metallicity=None,
            milky_way=config_mw,
            n_grid=10_000,
            m_range=(0.1, 150.0),
            sampling_method="jitter",
            sampling_seed=1,
            parallel=4,
            evolution=config_evol,
            targets=[{"filename": "BH", "star": "type == 'BH'"}],
            output_format="parquet",
            output_columns=[
                "index", "time", "type", "mass", "M_core", "R", "L", "spin", "spin_ratio",
                "event", "weight", "dt", "Z", "v_kick_x", "v_kick_y", "v_kick_z",
            ],
        )

    # POPBIN — binary population
    if mode == "popbin":
        return POPBINConfig(
            jit_enabled=True,
            environment="milky_way",
            metallicity=None,
            milky_way=config_mw,
            n_grid=50,  # Cells per axis. The total number of binaries can be much larger.
            m1_range=(0.1, 150.0),
            m2_range=(0.1, 150.0),
            binary_orbit_scheme="sana2012",
            log10_period_range=(0.15, 5.5),  # log10(P/day). For "hurley2002", use sep_range.
            sampling_method="jitter",  # "jitter" or "grid"
            sampling_seed=1,
            parallel=4,
            evolution=config_evol,
            # Both component assignments are tested, so either star can be the BH.
            targets=[{
                "filename": "BH",
                "star1": "type == 'BH'",
                "star2": "",    # e.g. "type == 'MS'"
                "binary": "",   # e.g. "bound"
                "events": {},   # e.g. {"binary": ["CE"]}
            }],
            output_format="parquet",
            output_columns={
                "binary": [
                    "index", "time", "ecc", "period", "sep", "type1", "type2", "m1", "m2", "mc1", "mc2",
                    "R1_div_RL1", "R2_div_RL2", "event", "bound", "state", "weight", "dt", "Z",
                    "v_offset_x", "v_offset_y", "v_offset_z",
                    "v1_offset_x", "v1_offset_y", "v1_offset_z", "v2_offset_x", "v2_offset_y", "v2_offset_z",
                    "v1_kick_x", "v1_kick_y", "v1_kick_z", "v2_kick_x", "v2_kick_y", "v2_kick_z",
                ],
                "star1": [],  # Add e.g. ["R", "L", "spin", "spin_ratio"] for the first component.
                "star2": [],
            },
        )

    raise ValueError(f"Unknown mode {mode!r}. Choose sse, bse, popsin or popbin.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default=MODE, choices=("sse", "bse", "popsin", "popbin"))
    config = make_config(parser.parse_args().mode)
    output = run(config, workspace=Path(__file__).resolve().parent)
    print(f"Output directory: {output}")
