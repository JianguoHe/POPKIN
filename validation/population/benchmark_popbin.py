"""Measure Galactic POPBIN throughput across independent JIT compilations."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from popkin import MilkyWayConfig, POPBINConfig, run


def benchmark_config(workers):
    return POPBINConfig(
        jit_enabled=True, parallel=workers, n_grid=32, sampling_seed=1,
        environment="milky_way", milky_way=MilkyWayConfig(enable_orbital_integration=False),
        enable_gw_snr=False, m1_range=(1., 50.), m2_range=(.5, 50.),
        targets=[{
            "filename": "WD_Be",
            "star1": "(type == 'HeWD') | (type == 'COWD') | (type == 'ONeWD')",
            "star2": "((type == 'MS') | (type == 'HG') | (type == 'GB') | (type == 'CHeB') "
                     "| (type == 'EAGB') | (type == 'TPAGB')) & (mass >= 3)",
            "binary": "state == 'detached'",
        }],
        output_format="parquet",
        output_columns={"binary": [
            "index", "time", "ecc", "period", "sep", "type1", "type2", "m1", "m2", "mc1", "mc2",
            "R1_div_RL1", "R2_div_RL2", "event", "bound", "state", "weight", "dt", "Z",
            "v_offset_x", "v_offset_y", "v_offset_z", "v1_offset_x", "v1_offset_y", "v1_offset_z",
            "v2_offset_x", "v2_offset_y", "v2_offset_z", "v1_kick_x", "v1_kick_y", "v1_kick_z",
            "v2_kick_x", "v2_kick_y", "v2_kick_z",
        ]},
    )


def measure(config):
    # Each parent starts cold and runs its own normal POPBIN worker pool.
    with TemporaryDirectory(prefix="popkin-benchmark-") as root:
        process = mp.get_context("spawn").Process(target=run, args=(config,), kwargs={"workspace": root})
        process.start()
        process.join()
        if process.exitcode:
            raise RuntimeError(f"POPBIN exited with code {process.exitcode}")
        report = json.loads((Path(root) / "logs/run_summary.json").read_text())
        if report["status"] == "failed" or report["evolution_failures"] or report["postprocessing_failures"]:
            raise RuntimeError(f"Invalid benchmark run {report['run_id']}")
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    config = benchmark_config(args.workers)
    reports = [measure(config) for _ in range(args.repeats)]
    print("  sys/s   sample (s)   JIT (s)   processing (s)   total (s)   systems   step limit   matches   rows")
    for report in reports:
        times = report["seconds"]
        print(f"{report['systems_per_second']:7.1f} {times['sampling']:12.2f}"
              f" {times['jit_warmup']:9.2f} {times['processing']:16.2f}"
              f" {times['total']:11.2f} {report['processed_systems']:9} {report['step_limit_reached']:12}"
              f" {report['matched_systems']:9} {report['output_rows']:6}")
    counts = ("processed_systems", "step_limit_reached", "matched_systems", "output_rows")
    if len({tuple(report[key] for key in counts) for report in reports}) != 1:
        raise RuntimeError("Output counts differ between runs. Check the workload before comparing rates.")
    rates = [report["systems_per_second"] for report in reports]
    print(f"Median {median(rates):.1f} sys/s, range {min(rates):.1f} to {max(rates):.1f}")
