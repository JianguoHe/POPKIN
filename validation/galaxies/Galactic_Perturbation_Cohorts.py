"""Controlled 13 Gyr integrations from equal-size, fixed-radius disk qDF cohorts.

Use ``run low`` and ``run high`` to integrate, then ``plot`` to make both
orbit figures and the background history. The output directory holds tracks,
diagnostics, and figures.
The cohorts use the current oldest-bin qDF parameters from the production
configuration and a stronger-growth sensitivity background. Each group shares
a birth draw from its own axisymmetric background: present-day for static runs
and the oldest-bin midpoint for evolving runs. No radial, metallicity, or
formation weights apply.

Example (with galpy and Agama installed):
    OMP_NUM_THREADS=4 PYTHONPATH=src python validation/galaxies/Galactic_Perturbation_Cohorts.py run low --output /tmp/popkin-cohorts
    OMP_NUM_THREADS=4 PYTHONPATH=src python validation/galaxies/Galactic_Perturbation_Cohorts.py run high --output /tmp/popkin-cohorts
    PYTHONPATH=src python validation/galaxies/Galactic_Perturbation_Cohorts.py plot --output /tmp/popkin-cohorts
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from popkin.config.model_defaults import (
    milky_way_bar_parameters, milky_way_disk_qdf_parameters, milky_way_evolving_background_parameters,
    milky_way_spiral_parameters,
)
from popkin.galaxies.MW.potential import (
    RO_KPC, TIME_UNIT_GYR, VO_KMS, _background_parameters, galactic_orbit_potentials,
)

RADII = (1, 5, 9)
SEQUENCES = ("low", "high")
EPOCH = (11.0, 13.0)
# FIRE-motivated stronger-growth alternative; the default history is used in
# production and is separately compared with local disk constraints.
STRONG_GROWTH_TEST = dict(disk_initial_mass_fraction=.20, halo_initial_amplitude_fraction=.40)
AGE = EPOCH[1]
BIRTH_SNAPSHOT_GYR = 0.5 * sum(EPOCH)
AGE_GRID = np.linspace(0., AGE, 261)
LATE = AGE_GRID >= AGE - 1.
# Within a background group, only the nonaxisymmetric forces vary.
MODELS = {
    "static": (False, False, False, "Static axisym.", "#373737", ":"),
    "evolving": (True, False, False, "Strong-growth axisym.", "#8C6BB1", "--"),
    "bar": (False, True, False, "Bar only", "#D55E00", "-."),
    "spiral": (False, False, True, "Spirals only", "#0072B2", "--"),
    "both": (False, True, True, "Static + bar + spirals", "#009E73", (0, (4, 1.5, 1, 1.5))),
    "evolving_both": (True, True, True, "Strong growth + bar + spirals", "#AA3377", "-"),
}


def cohort_potentials():
    reference, evolving_background = galactic_orbit_potentials(
        enable_evolving_background=True, evolving_background_parameters=STRONG_GROWTH_TEST,
    )
    _, bar_potential = galactic_orbit_potentials(enable_bar=True)
    _, spiral_potential = galactic_orbit_potentials(enable_spiral=True)
    nref = len(reference)
    thin, thick = list(bar_potential)[nref:]
    spiral_terms = list(spiral_potential)[nref:]
    parameters = milky_way_bar_parameters
    growth = AGE - parameters["growth_gyr"][0]
    thick_start, thick_end = (AGE - t for t in parameters["thickening_gyr"])
    models = {}
    for name, (evolving, bar, spiral, *_rest) in MODELS.items():
        base = evolving_background if evolving else reference
        if spiral:
            for term in spiral_terms:
                base = base + term
        if bar:
            # Skip terms with identically zero amplitude. The native wrappers
            # otherwise evaluate the entire bar quadrature even in those ranges.
            segments = (
                (0., growth, base),
                (growth, thick_start, base + thin),
                (thick_start, thick_end, base + thin + thick),
                (thick_end, AGE, base + thick),
            )
        else:
            segments = ((0., AGE, base),)
        models[name] = tuple((t0, t1, pot) for t0, t1, pot in segments if t1 > t0)
        if not all(pot.hasC for _, _, pot in models[name]):
            raise RuntimeError(f"{name} requires native C forces")
    return models


def qdf_births(sequence, radii, count, *, evolving=False):
    import agama

    from popkin.galaxies.MW.agama_sampling import (
        AgamaFixedRadiusSampler, _DiskPotential, _qdf_distribution_function,
    )

    p = milky_way_disk_qdf_parameters[f"{sequence}_alpha_disk"][EPOCH]
    snapshot = None
    if evolving:
        parameters = _background_parameters(STRONG_GROWTH_TEST)
        snapshot = (BIRTH_SNAPSHOT_GYR, tuple(sorted(parameters.items())))
    pot, length, speed, actions = _DiskPotential(RO_KPC, VO_KMS, snapshot).model
    df = _qdf_distribution_function(agama, pot, length, speed, RO_KPC, p)
    sampler = AgamaFixedRadiusSampler(pot, df, actions, ro=length, vo=speed)
    for radius in radii:
        seed = 20261207 + 100 * (sequence == "high") + radius
        r = radius / length
        vc = np.sqrt(-r * pot.force(r, 0., 0.)[0]) * speed
        esc = np.sqrt(-2. * pot.potential(r, 0., 0.)) * speed
        sr = p["sr"] * np.exp((RO_KPC - radius) / p["hsr"])
        sz = p["sz"] * np.exp((RO_KPC - radius) / p["hsz"])
        vr = min(8 * sr, esc)
        vz = min(8 * sz, esc)
        draws = sampler.sample(radius, count, rng=seed, vR_bounds_kms=(-vr, vr),
                               vT_bounds_kms=(max(-esc, vc - 8*sr), min(esc, vc + 8*sr)),
                               vz_bounds_kms=(-vz, vz)).values
        if len(draws) != count:
            raise RuntimeError(f"Expected {count} Agama samples; got {len(draws)}")
        z, vr, vt, vz = draws.T
        phi = np.random.default_rng(seed).uniform(-np.pi, np.pi, count)
        yield radius, np.column_stack((np.full(count, radius/RO_KPC), vr/VO_KMS,
                                       vt/VO_KMS, z/RO_KPC, vz/VO_KMS, phi))


def run(output, sequence, radii, count, selected=MODELS):
    from galpy.orbit import Orbit

    times = (AGE_GRID - AGE) / TIME_UNIT_GYR
    models = cohort_potentials()
    groups = sorted({MODELS[model][0] for model in selected})
    births = {evolving: dict(qdf_births(sequence, radii, count, evolving=evolving))
              for evolving in groups}
    for radius in radii:
        print(sequence, radius, "Agama draws ready", flush=True)
        for model in selected:
            evolving = MODELS[model][0]
            birth_tau = BIRTH_SNAPSHOT_GYR if evolving else 0.
            initial = births[evolving][radius]
            segments = models[model]
            file = output / f"{sequence}_{radius}_{model}.npz"
            if file.exists():
                with np.load(file) as previous:
                    if (evolving and "birth_potential_lookback_gyr" not in previous) or (
                        "birth_potential_lookback_gyr" in previous
                        and float(previous["birth_potential_lookback_gyr"]) != birth_tau
                    ):
                        raise RuntimeError(f"{file} uses another birth potential; use a fresh output directory")
                    np.testing.assert_array_equal(previous["initial"], initial)
                continue
            start = perf_counter()
            state = initial
            tracks = []
            for lo, hi, potential in segments:
                i, j = np.searchsorted(AGE_GRID, [lo, hi])
                if not (AGE_GRID[i] == lo and AGE_GRID[j] == hi):
                    raise RuntimeError("Bar boundaries must be on the cohort output grid")
                orbit = Orbit(state, ro=RO_KPC, vo=VO_KMS)
                orbit.integrate(times[i:j+1], potential, method="dop853_c", progressbar=False)
                segment = orbit.getOrbit()
                tracks.append(segment if not tracks else segment[:, 1:, :])
                state = segment[:, -1, :].copy()
            states = np.concatenate(tracks, axis=1)
            if states.shape != (count, len(times), 6) or not np.isfinite(states).all():
                raise RuntimeError(f"Invalid orbit series in {sequence}, {radius}, {model}")
            np.testing.assert_allclose(states[:, 0, :5], initial[:, :5], rtol=1e-10, atol=1e-12)
            temporary = file.with_suffix(".partial")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, states=states[..., :5], initial=initial,
                                    birth_potential_lookback_gyr=birth_tau, seconds=perf_counter()-start)
            temporary.replace(file)
            print(sequence, radius, model, f"{perf_counter()-start:.2f}s", flush=True)


def circular_map():
    # Invert |L_z| using the midplane circular curve of the reference potential.
    # The sign records reversals in rotation; no orbit is dropped from the RMS.
    from scipy.interpolate import PchipInterpolator

    background, _ = galactic_orbit_potentials()
    r = np.r_[0., np.geomspace(1e-8, 250., 16384)]
    lz = np.r_[0., r[1:] * background.vcirc(r[1:], use_physical=False)]
    if not np.all(np.diff(lz) > 0.):
        raise RuntimeError("Circular angular momentum must increase with radius")
    invert = PchipInterpolator(lz, r, extrapolate=False)

    def signed_guiding_radius(j):
        rg = np.sign(j) * invert(np.abs(j)) * RO_KPC
        if not np.isfinite(rg).all():
            raise RuntimeError("An orbit is outside the circular-momentum interpolation range")
        return rg

    return signed_guiding_radius


def summarize(output):
    invert = circular_map()
    data = {}
    for sequence in SEQUENCES:
        for radius in RADII:
            cohort_initial = {}
            for model, (evolving, *_) in MODELS.items():
                expected_tau = BIRTH_SNAPSHOT_GYR if evolving else 0.
                path = output / f"{sequence}_{radius}_{model}.npz"
                with np.load(path) as result:
                    initial, states = result["initial"], result["states"]
                    birth_tau = float(result.get("birth_potential_lookback_gyr", 0.))
                if birth_tau != expected_tau:
                    raise RuntimeError(f"{path} uses another birth potential; regenerate its tracks")
                matched_initial = cohort_initial.setdefault(evolving, initial)
                np.testing.assert_array_equal(initial, matched_initial)
                np.testing.assert_allclose(states[:, 0, :], initial[:, :5], rtol=1e-10, atol=1e-12)
                j = states[..., 0] * states[..., 2]
                rg = invert(j)
                delta = rg - rg[:, :1]
                vz = states[..., 4] * VO_KMS
                inside = (states[..., 0]*RO_KPC < 2) & (np.abs(states[..., 3])*RO_KPC < 2)
                inside_final = inside[:, -1]
                sigma_z = vz.std(axis=0, ddof=1)
                # Fixed cohorts and final aperture selection measure different things.
                data[sequence, radius, model] = dict(
                    rms_rg=np.sqrt(np.mean(delta**2, axis=0)),
                    sigma_z=sigma_z,
                    birth_potential_lookback_gyr=birth_tau,
                    sigma_z_birth=float(sigma_z[0]),
                    sigma_z_50_myr=float(sigma_z[1]),
                    late_mean_shift_rms=float(np.sqrt(np.mean((invert(j[:, LATE].mean(axis=1)) - rg[:, 0])**2))),
                    mean_late_sigma_z=float(sigma_z[LATE].mean()),
                    mean_late_central_n=float(inside[:, LATE].sum(axis=0).mean()),
                    central_n=int(inside_final.sum()), n=len(initial),
                    central_sigma_z=(float(vz[inside_final, -1].std(ddof=1))
                                     if inside_final.sum() > 1 else None),
                    retrograde_final=int(np.sum(j[:, -1] < 0)),
                    retrograde_ever=int(np.sum(np.any(j < 0, axis=1))),
                )
                if model in ("static", "evolving"):
                    np.testing.assert_array_less(data[sequence, radius, model]["rms_rg"], 1e-6)
    return data


def plot(output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import AutoMinorLocator

    data = summarize(output)
    tau = AGE - AGE_GRID
    bar_growth = milky_way_bar_parameters["growth_gyr"]
    bar_thickening = milky_way_bar_parameters["thickening_gyr"]
    spiral_peaks = [peak for peak, *_ in milky_way_spiral_parameters["episodes"]]
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 11, "axes.titlesize": 11,
                         "xtick.direction": "in", "ytick.direction": "in",
                         "pdf.fonttype": 42, "mathtext.fontset": "stix"})
    for metric, stem, ylabel in (
        ("rms_rg", "Galactic_Radial_Migration", r"RMS $\Delta R_{\rm g}$ (kpc)"),
        ("sigma_z", "Galactic_Vertical_Dispersion", r"$\sigma_z$ (km s$^{-1}$)"),
    ):
        fig, axes = plt.subplots(2, 3, figsize=(9.0, 4.9), sharex=True, sharey=True)
        fig.subplots_adjust(left=.105, right=.985, top=.83, bottom=.13, hspace=.14, wspace=.08)
        ymax = max(np.max(row[metric]) for row in data.values())
        for i, sequence in enumerate(SEQUENCES):
            for jj, radius in enumerate(RADII):
                ax = axes[i, jj]
                ax.axvspan(*bar_growth, facecolor="#D55E00", alpha=.09, linewidth=0)
                ax.axvspan(*bar_thickening, facecolor="#D55E00", alpha=.045, linewidth=0)
                for peak in spiral_peaks:
                    ax.axvline(peak, lw=.65, color="#0072B2", alpha=.28, dashes=(2, 3))
                for model, (*_, color, style) in MODELS.items():
                    if model == "evolving" and metric == "rms_rg":
                        continue  # Both axisymmetric models conserve Lz and overlap.
                    vals = data[sequence, radius, model][metric]
                    ax.plot(tau, vals, color=color, ls=style, lw=1.35,
                            zorder=4 if model in ("static", "evolving_both") else 3)
                ax.grid(axis="y", color="#e9e9e9", linewidth=.6)
                ax.tick_params(top=True, right=True, labelleft=jj == 0, labelbottom=i == 1)
                ax.xaxis.set_minor_locator(AutoMinorLocator(2))
                ax.yaxis.set_minor_locator(AutoMinorLocator(2))
                ymin = -.035*ymax if metric == "rms_rg" else 0
                ax.set(xlim=(AGE, 0), ylim=(ymin, 1.08*ymax), xticks=(13, 9, 6, 3, 0))
                if i == 0:
                    title = rf"$R_{{\rm birth}} = {radius}$ kpc"
                    ax.set_title(title + (" (sensitivity test)" if radius == 9 else ""), pad=6)
                if jj == 0:
                    ax.text(.035, .92, f"{sequence.capitalize()} $\\alpha$", transform=ax.transAxes,
                            va="top", ha="left", fontsize=10,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=.80, pad=1.5))
        handles = []
        for model, (*_, label, color, style) in MODELS.items():
            if metric == "rms_rg":
                if model == "evolving":
                    continue
                if model == "static":
                    label = "Static / strong-growth axisym."
            handles.append(Line2D([0], [0], color=color, ls=style, lw=1.6, label=label))
        fig.legend(handles=handles, ncols=3, loc="upper center", bbox_to_anchor=(.55, 1.005),
                   frameon=False, columnspacing=1.6, handlelength=2.8)
        fig.supxlabel("Lookback time (Gyr)", y=.035, x=.54, fontsize=11)
        fig.supylabel(ylabel, x=.011, fontsize=11)
        fig.savefig(output / f"{stem}.pdf", dpi=200)
        plt.close(fig)
    rows = []
    for (sequence, radius, model), row in data.items():
        summary = {key: (float(value[-1]) if key in ("rms_rg", "sigma_z") else value)
                   for key, value in row.items()}
        rows.append(dict(sequence=sequence, radius=radius, model=model, **summary))
    (output / "summary.json").write_text(json.dumps(rows, indent=2)+"\n")



def smooth_fraction(tau, older, younger):
    x = np.clip((older - np.asarray(tau)) / (older - younger), 0., 1.)
    return x**3 * (10. + x * (-15. + 6. * x))


def background_fractions(tau, overrides=None):
    """Disk mass, halo amplitude, and extended share of the evolving background."""
    p = {**milky_way_evolving_background_parameters, **(overrides or {})}
    start, halo_break = p["growth_start_gyr"], p["halo_break_gyr"]
    d0 = p["disk_initial_mass_fraction"]
    h0, h1 = p["halo_initial_amplitude_fraction"], p["halo_break_amplitude_fraction"]
    extended = smooth_fraction(tau, start, 0.)
    disk = d0 + (1. - d0) * extended
    halo = h0 + (h1 - h0) * smooth_fraction(tau, start, halo_break) + (1. - h1) * smooth_fraction(tau, halo_break, 0.)
    return disk, halo, extended


def plot_background(output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator

    tau = np.linspace(0., AGE, 521)
    disk, halo, extended = background_fractions(tau)
    disk_test, halo_test, _ = background_fractions(tau, STRONG_GROWTH_TEST)
    fig, (mass_ax, shape_ax) = plt.subplots(2, 1, figsize=(3.68, 3.18), sharex=True,
                                             layout="constrained")
    for ax in (mass_ax, shape_ax):
        ax.axvspan(12., AGE, color="0.92", lw=0)
        for knot in (9., 12.):
            ax.axvline(knot, color="0.78", lw=.75, ls=":", zorder=0)
        ax.grid(axis="y", color="0.9", lw=.6)
        ax.set(ylim=(-.035, 1.045), yticks=(0., .5, 1.))
        ax.tick_params(which="both", top=False, right=False, labelsize=9)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    mass_ax.plot(tau, disk, color="#0072B2", lw=1.65, label="Disk mass")
    mass_ax.plot(tau, halo, color="#D55E00", lw=1.65, ls="--", label="Halo amplitude")
    for history, color in ((disk_test, "#0072B2"), (halo_test, "#D55E00")):
        mass_ax.plot(tau, history, color=color, lw=1.2, ls=":", alpha=.6)
    mass_ax.set_ylabel("Relative to today", fontsize=9)
    mass_ax.legend(frameon=False, fontsize=8, loc="lower right", ncols=2, columnspacing=.9)
    shape_ax.plot(tau, 1.-extended, color="#009E73", lw=1.65, label="Compact")
    shape_ax.plot(tau, extended, color="#AA3377", lw=1.65, ls="-.", label="Extended")
    shape_ax.set(xlim=(AGE, 0.), xticks=(13, 12, 9, 6, 3, 0))
    shape_ax.set_xlabel("Lookback time (Gyr)", fontsize=9)
    shape_ax.set_ylabel("Share of disk mass", fontsize=9)
    shape_ax.text(11., .72, "Compact", color="#008563", ha="center", fontsize=8)
    shape_ax.text(2., .72, "Extended", color="#AA3377", ha="center", fontsize=8)
    fig.savefig(output / "Galactic_Background_History.pdf", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "plot", "background"))
    parser.add_argument("sequence", nargs="?", choices=SEQUENCES)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--radii", nargs="+", choices=RADII, default=RADII, type=int)
    parser.add_argument("--n", default=192, type=int)
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=tuple(MODELS))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.action == "run":
        if args.sequence is None or args.n < 2:
            parser.error("run requires low or high and at least two draws")
        run(args.output, args.sequence, args.radii, args.n, args.models)
    elif args.action == "plot":
        plot(args.output)
        plot_background(args.output)
    else:
        plot_background(args.output)


if __name__ == "__main__":
    main()
