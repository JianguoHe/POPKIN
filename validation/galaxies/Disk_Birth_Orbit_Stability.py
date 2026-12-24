"""Reproduce Figure C3: evolve each calibrated disk qDF in its birth snapshot."""

import argparse
import json
from pathlib import Path

import numpy as np

from popkin.config.model_defaults import milky_way_birth_radial_fractions, milky_way_birth_radius_edges_kpc
from popkin.galaxies import MilkyWay
from popkin.galaxies.MW.birth_sampling import _disk_parameters
from popkin.galaxies.MW.potential import _background_parameters


TIMES_GYR = np.linspace(0., 2., 21)
EXAMPLE_WINDOWS = {"low": (0., 1.), "high": (5., 7.)}
BLUE = "#15628c"
NAME = "SFH_QDF_Orbit_Stability"
HERE = Path(__file__).resolve().parent


def simulate(count, seed):
    import agama
    from galpy.util.conversion import time_in_Gyr

    # Test the parent disk qDFs, before any bulge transfer or metallicity selection.
    galaxy = MilkyWay(bulge_transfer_fraction=0.)
    galaxy.prepare_birth_sampler(enable_evolving_background=True, seed=seed)
    history = _background_parameters(None)
    edges = np.asarray(milky_way_birth_radius_edges_kpc)
    report = dict(seed=seed, count_per_cohort=count, time_gyr=TIMES_GYR.tolist(),
                  background_parameters=history, radius_edges_kpc=edges.tolist(), cohorts=[])
    for key, sequence, epoch, _ in _disk_parameters(None):
        disk = galaxy._birth_sampler.disks[key]
        backend = disk.phase_space.backend
        tau, _ = backend.snapshot
        potential, length, speed, _ = backend.model
        time_unit = time_in_Gyr(speed, length)
        rng = np.random.default_rng(np.random.SeedSequence([seed, key]))
        # Stratify the production radial CDF to reduce sampling noise in the marginal.
        radius = disk.radial_profile.ppf((np.arange(count) + rng.random(count)) / count)
        z, vr, vt, vz = disk.phase_space.sample(radius, rng=rng).T
        phi = rng.uniform(-np.pi, np.pi, count)
        c, s = np.cos(phi), np.sin(phi)
        initial = np.column_stack((radius*c, radius*s, z, vr*c - vt*s, vr*s + vt*c, vz))
        initial /= [length]*3 + [speed]*3
        time, tracks = agama.orbit(
            ic=initial, potential=potential, time=TIMES_GYR[-1] / time_unit, trajsize=len(TIMES_GYR),
            method="dop853", accuracy=1e-9, separateTime=True, dtype="float64", verbose=False,
        )
        if not np.isfinite(tracks).all():
            raise RuntimeError(f"Nonfinite orbit states in {sequence} {epoch}")
        np.testing.assert_allclose(time * time_unit, np.broadcast_to(TIMES_GYR, time.shape),
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(tracks[:, 0], initial, rtol=1e-12, atol=1e-12)

        abs_z = np.abs(tracks[:, :, 2]) * length
        mean_z, p90_z = abs_z.mean(axis=0), np.quantile(abs_z, .9, axis=0)
        radii = np.hypot(tracks[:, :, 0], tracks[:, :, 1]) * length
        evolved_cdf = np.array([np.searchsorted(np.sort(r), edges[1:], side="right") / count for r in radii.T])
        cumulative = evolved_cdf[0]
        target = np.asarray(milky_way_birth_radial_fractions[sequence][epoch])
        target = np.cumsum(target / target.sum())
        np.testing.assert_allclose(cumulative, disk.radial_profile.cdf(edges[1:]), atol=1 / count, rtol=0.)
        r0, r1 = disk.radial_profile.support
        outside = np.mean((radii < r0) | (radii > r1), axis=0)

        start, end = tracks[:, 0], tracks[:, -1]

        def energy(state):
            return (.5*np.sum(state[:, 3:]**2, axis=1) + potential.potential(state[:, :3])) * speed**2

        def angular_momentum(state):
            x, y, _, vx, vy, _ = state.T
            return (x*vy - y*vx) * length * speed

        energy_error = float(np.max(np.abs(energy(end) - energy(start))))
        lz_error = float(np.max(np.abs(angular_momentum(end) - angular_momentum(start))))
        if energy_error > .5 or lz_error > .02:
            raise RuntimeError(f"Poor endpoint conservation in {sequence} {epoch}: {energy_error:g}, {lz_error:g}")
        report["cohorts"].append(dict(
            sequence=sequence, age_window_gyr=epoch, birth_snapshot_gyr=tau,
            birth_radius_support_kpc=[r0, r1], target_cumulative=target.tolist(),
            cumulative_radius=evolved_cdf.tolist(), outside_birth_support=outside.tolist(),
            mean_abs_z_kpc=mean_z.tolist(), p90_abs_z_kpc=p90_z.tolist(),
            max_endpoint_energy_error_kms2=energy_error, max_endpoint_lz_error_kpc_kms=lz_error,
        ))
        relative = np.array([mean_z / mean_z[0], p90_z / p90_z[0]])
        mean_change, tail_change = 100*np.max(np.abs(relative - 1.), axis=1)
        print(f"{sequence} {epoch}: max vertical change "
              f"{mean_change:.2f}% (mean), {tail_change:.2f}% (P90); "
              f"radial error birth {100*np.max(np.abs(cumulative - target)):.2f} pp, "
              f"all times {100*np.max(np.abs(evolved_cdf - target)):.2f} pp", flush=True)
    return report


def plot(report, output, *, preview=False):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, StrMethodFormatter

    style = {"pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False,
             "axes.spines.right": False, "axes.linewidth": .8}
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(7., 4.15), sharey="row",
                                 layout="constrained")
        time = np.asarray(report["time_gyr"])
        marks = [np.argmin(np.abs(time - t)) for t in np.linspace(time[0], time[-1], 5)]
        edges = report["radius_edges_kpc"]
        ring_labels = [f"{lo:g}–{hi:g}" for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
        rings = np.arange(len(ring_labels))
        for col, name in enumerate(("low", "high")):
            top, bottom = axes[:, col]
            cohorts = [row for row in report["cohorts"] if row["sequence"] == f"{name}_alpha_disk"]
            heights = np.asarray([row["mean_abs_z_kpc"] for row in cohorts])
            ratios = heights / heights[:, :1]
            index = next(i for i, row in enumerate(cohorts)
                         if tuple(row["age_window_gyr"]) == EXAMPLE_WINDOWS[name])
            lo, hi = EXAMPLE_WINDOWS[name]
            reference_line = dict(color="#87929a", linewidth=.65, zorder=1.5)
            top.set_title(rf"({chr(97 + col)}) {name.capitalize()}-$\alpha$ disk", loc="left")
            top.axhline(1., **reference_line)
            top.fill_between(time, ratios.min(axis=0), ratios.max(axis=0),
                             color="#c9dae4", linewidth=0, label="Range across age windows")
            top.plot(time, ratios[index], color=BLUE, marker="o", markevery=marks,
                     ms=3.3, lw=1.2, label=f"{lo:g}–{hi:g} Gyr cohort")
            top.set(xlabel="Integration time (Gyr)", xlim=(-.03, 2.03))
            top.xaxis.set_major_locator(MultipleLocator(.5))
            top.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
            top.legend(loc="upper left", fontsize=7.3, frameon=False, handlelength=1.7)

            cumulative = np.asarray(cohorts[index]["cumulative_radius"])
            fractions = 100. * np.diff(cumulative, axis=1, prepend=0.)
            # The denominator is the full cohort, even if some tracers leave the birth annuli.
            changes = fractions - fractions[0]
            bottom.set_title(f"({chr(99 + col)}) {lo:g}–{hi:g} Gyr cohort", loc="left")
            bottom.axhline(0., **reference_line)
            lower, upper = changes.min(axis=0), changes.max(axis=0)
            midpoint = .5 * (lower + upper)
            bottom.errorbar(rings, midpoint, yerr=.5 * (upper - lower), fmt="none", ecolor=BLUE,
                            elinewidth=1.15, capsize=2.7, capthick=1., label="Range over 2 Gyr", zorder=2)
            bottom.plot(rings, changes[-1], ls="none", marker="o", ms=3.8, mfc="white", mec=BLUE,
                        mew=1., label="After 2 Gyr", zorder=3)
            bottom.set(xlabel="Annulus (kpc) and initial tracer share",
                       xticks=rings, xlim=(-.48, rings[-1] + .48),
                       xticklabels=[f"{label}\n{share:.1f}%" for label, share in
                                    zip(ring_labels, fractions[0], strict=True)])
            bottom.yaxis.set_major_locator(MultipleLocator(.5))
            for ax in (top, bottom):
                ax.tick_params(labelsize=8)
                ax.margins(y=.20)

        axes[1, 0].legend(loc="upper left", fontsize=7.3, frameon=False, handlelength=1.7, ncols=2)
        axes[0, 0].set_ylabel(r"Mean $|z|$ / initial value")
        axes[1, 0].set_ylabel("Change from initial share (pp)")
        fig.savefig(output / f"{NAME}.pdf")
        if preview:
            fig.savefig(output / f"{NAME}.png", dpi=200)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures")
    parser.add_argument("--count", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=79152701)
    parser.add_argument("--from-summary", type=Path, help="Redraw from an existing JSON report.")
    parser.add_argument("--preview", action="store_true", help="Also save a PNG for review.")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.from_summary:
        report = json.loads(args.from_summary.read_text())
    else:
        report = simulate(args.count, args.seed)
        (args.output_dir / f"{NAME}.json").write_text(json.dumps(report, indent=2) + "\n")
    plot(report, args.output_dir, preview=args.preview)


if __name__ == "__main__":
    main()
