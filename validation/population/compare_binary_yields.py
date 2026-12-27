"""Compare weighted present-day Galactic counts over several independent grid seeds."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from popkin import run

if __package__:
    from .benchmark_popbin import benchmark_config
else:
    from benchmark_popbin import benchmark_config


# Preserve the existing benchmark's broad WD + nondegenerate selection.
# This is a proxy and imposes no spectroscopic Be or rotation criterion.
_WD = ("HeWD", "COWD", "ONeWD")
_COMPANION = ("MS", "HG", "GB", "CHeB", "EAGB", "TPAGB")


def _types(names):
    return " | ".join(f"(type == '{name}')" for name in names)


def _configuration(workers, n, seed, scheme):
    config = benchmark_config(workers)
    targets = [
        dict(filename="WD_Be", star1=_types(_WD), star2=f"({_types(_COMPANION)}) & (mass >= 3)"),
        dict(filename="DWD", star1=_types(_WD), star2=_types(_WD)),
        dict(filename="DNS", star1="type == 'NS'", star2="type == 'NS'"),
    ]
    for target in targets:
        target["binary"] = "state == 'detached'"
    models = dict(binary_mass_ratio_scheme="popkin2026", binary_orbit_scheme="popkin2026",
                  binary_ecc_scheme="moe2017") if scheme == "popkin2026" else {}
    return replace(config, **models, log10_period_range=(.15, 5.5), n_grid=n, sampling_seed=seed, targets=targets,
                   output_columns={"binary": ["index", "time", "type1", "type2", "m1", "m2",
                                              "state", "event", "weight", "dt", "Z"]})


def _counts(path, name):
    if not path.exists():
        return 0, 0., 0.
    # Target catalogues also retain the starting row, transitions and events.
    data = pq.read_table(path).to_pandas()
    wd1, wd2 = data.type1.isin(_WD), data.type2.isin(_WD)
    if name == "WD_Be":
        selected = ((wd1 & data.type2.isin(_COMPANION) & (data.m2 >= 3.))
                    | (wd2 & data.type1.isin(_COMPANION) & (data.m1 >= 3.)))
    elif name == "DWD":
        selected = wd1 & wd2
    else:
        selected = (data.type1 == "NS") & (data.type2 == "NS")
    selected &= (data.state == "detached") & (data.num > 0.)
    contributions = data[selected].groupby("index").num.sum().to_numpy()
    total = contributions.sum()
    effective = total**2 / (contributions @ contributions) if total else 0.
    return len(contributions), total, effective


def measure(config):
    with TemporaryDirectory(prefix="popkin-joint-") as workspace:
        output = run(config, workspace=workspace)
        summary = json.loads((Path(workspace) / "logs/run_summary.json").read_text())
        if summary["failed_systems"] or summary["status"] not in ("completed", "no_matches"):
            failures = Path(workspace) / "logs/failed_systems.csv"
            if failures.exists():
                print(failures.read_text()[:1600], flush=True)
            raise RuntimeError(f"Invalid run {summary['run_id']}: {summary['status']}, "
                               f"{summary['failed_systems']} failed systems")
        batch = summary["batches"][0]
        for target in config.targets:
            name = target["filename"]
            count, total, effective = _counts(output / f"{name}.parquet", name)
            assert count == batch["outputs"][name]["matched_systems"]
            print(f"{config.binary_mass_ratio_scheme:12} {config.sampling_seed:4d} {summary['processed_systems']:7d}"
                  f" {batch['initial_weight']:.9f} {name:5} {count:7d} {total:12.2f} {effective:8.2f}", flush=True)
            yield name, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--grid", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=60000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds")
    results = {}
    print("scheme       seed   grids      weight target matches    sum(num)    eff.N", flush=True)
    for seed in args.seeds:
        for scheme in ("uniform", "popkin2026"):
            config = replace(_configuration(args.workers, args.grid, seed, scheme),
                             max_evolution_steps=args.max_steps)
            for name, total in measure(config):
                results.setdefault((scheme, name), []).append(total)
    print("Means and sample standard deviations over seeds")
    for (scheme, name), values in results.items():
        std = np.std(values, ddof=1) if len(values) > 1 else np.nan
        print(f"{scheme:12} {name:5} {np.mean(values):12.2f} {std:12.2f}")


if __name__ == "__main__":
    main()
