"""Compare evolved disk tracers to published present-day heights and velocities."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from astropy.io import fits
from galpy.orbit import Orbit
from scipy.special import ndtr

from popkin.config.controls_default import milky_way_disk_qdf_parameters
from popkin.galaxies.MW.birth_chemistry import SOLAR_Z
from popkin.galaxies.MW.birth_sampling import _sample_window_birth
from popkin.galaxies.MW.galaxy import MilkyWay
from popkin.galaxies.MW.potential import (
    RO_KPC, TIME_UNIT_GYR, VO_KMS, galactic_orbit_potentials,
)

HEIGHT_AGES = (1., 2.51, 5.01, 7.94, 10., 15.85)
HEIGHT_LIMIT = 5.0
HEIGHT_RADII = (7., 9.)
VELOCITY_RADII = (7.5, 8.5)
ORBIT_UNITS = np.array([RO_KPC, VO_KMS, VO_KMS, RO_KPC, VO_KMS, 1.])
VELOCITY_DATA = Path(__file__).parent / "data/Disk_Velocity_Mackereth2019_Fig5.json"


# Freeze the comparison baseline now that the package defaults are warmer.
ORIGINAL_SZ = {
    "low_alpha_disk": dict(zip((0., 1., 3., 5., 7., 9., 11.),
                               (4., 5.4, 8.3, 11.1, 14., 14., 14.), strict=True)),
    "high_alpha_disk": dict.fromkeys((3., 5., 7., 9., 11.), 24.),
}


@lru_cache(maxsize=3)
def potential(moving, axisymmetric_only):
    perturbations = moving and not axisymmetric_only
    return galactic_orbit_potentials(
        enable_evolving_background=moving, enable_bar=perturbations, enable_spiral=perturbations,
        evolving_background_parameters=dict(disk_initial_mass_fraction=.20,
                                            halo_initial_amplitude_fraction=.40),
    )[1]


def integrate(initial, age, *, moving, axisymmetric_only=False, rtol=1e-7, atol=1e-9):
    pot = potential(moving, axisymmetric_only)
    if not pot.hasC:
        raise RuntimeError("This diagnostic requires native galpy forces")
    endpoints = np.empty_like(initial)
    for block in range(0, len(initial), 1024):
        sl = slice(block, block + 1024)
        times = age[sl, None] * np.array([-1., 0.]) / TIME_UNIT_GYR
        orbit = Orbit(initial[sl], ro=RO_KPC, vo=VO_KMS)
        orbit.integrate(times, pot, method="dop853_c", rtol=rtol, atol=atol, progressbar=False)
        endpoints[sl] = orbit.getOrbit()[:, -1, :]
    if not np.all(np.isfinite(endpoints)):
        raise RuntimeError("Nonfinite orbit endpoints")
    return endpoints * ORBIT_UNITS


def overrides(low_factor, old_slope, high_factor):
    # Fix the young low-alpha anchor; vary one smooth low-alpha trend and one
    # common high-alpha reference dispersion. Leave sr unchanged for this scan.
    result = {}
    for sequence, epochs in milky_way_disk_qdf_parameters.items():
        result[sequence] = {}
        for epoch in epochs:
            if sequence == "high_alpha_disk":
                factor = high_factor
            elif epoch[0] == 0.:
                factor = 1.
            else:
                factor = low_factor + old_slope * max(0., np.mean(epoch)-2.)
            result[sequence][epoch] = {"sz": ORIGINAL_SZ[sequence][epoch[0]] * factor}
    return result


def inclusion_probability(phase):
    # Screen likely solar annulus visitors, but keep a positive chance outside.
    r, _, _, _, vt, _ = phase.T
    rg_proxy = r * vt / VO_KMS
    nearby = ((5.75 < r) & (r < 11.)) | ((5.75 < rg_proxy) & (rg_proxy < 10.5))
    adjacent = ((4. < r) & (r < 14.)) | ((4. < rg_proxy) & (rg_proxy < 13.))
    return np.where(nearby, .30, np.where(adjacent, .04, .004))


def run(args):
    parameters = overrides(args.low_factor, args.old_slope, args.high_factor)
    if args.n < 1 or any(p["sz"] <= 0. for epochs in parameters.values() for p in epochs.values()):
        raise ValueError("Sample size and all dispersions must be positive")
    start = perf_counter()
    galaxy = MilkyWay()
    galaxy.prepare_birth_sampler(qdf_parameters=parameters, seed=args.seed)
    rows = []
    completed = []
    metadata = json.dumps({"seed": args.seed, "n_per_cohort": args.n, "thin": args.thin,
                           "static": args.static, "reverse": args.reverse, "low_factor": args.low_factor,
                           "old_slope": args.old_slope, "high_factor": args.high_factor})
    cohorts = list(enumerate(galaxy._birth_cohorts))
    if args.reverse:
        cohorts.reverse()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for i, cohort in cohorts:
        window = cohort.window
        rng = np.random.default_rng(args.seed + 997 * (i + 1))
        age = rng.uniform(window.tau_min, window.tau_max, args.n)
        Z, phase, bulge = _sample_window_birth(galaxy, cohort, args.n, rng)
        prob = inclusion_probability(phase) if args.thin else np.ones(args.n)
        keep = ~bulge & (rng.random(args.n) < prob)
        if np.any(keep):
            initial = phase[keep][:, [0, 3, 4, 1, 5, 2]] / ORBIT_UNITS
            full = integrate(initial, age[keep], moving=True)
            static = integrate(initial, age[keep], moving=False) if args.static else np.full_like(full, np.nan)
            rows.append(np.column_stack((np.full(len(full), cohort.code), age[keep], Z[keep],
                                         window.formed_mass / (args.n * prob[keep]), initial, full, static)))
        completed.append((cohort.code, window.tau_min))
        print(window.origin, window.tau_min, int(keep.sum()), f"{perf_counter()-start:.1f} s", flush=True)
        temp = args.output.with_suffix(".partial.npz")
        np.savez_compressed(temp, rows=np.concatenate(rows) if rows else np.empty((0, 22)),
                            completed=completed, complete=len(completed) == len(cohorts), settings=metadata)
        temp.replace(args.output)


def replay_axisymmetric(args):
    """Hold initial positions and velocities fixed, and remove bar and spirals."""
    if args.output.resolve() == args.sample.resolve():
        raise ValueError("Use a different output file for the growth-only replay")
    with np.load(args.sample) as saved:
        data = {key: saved[key] for key in saved.files}
    rows = data["rows"]
    rows[:, 10:16] = integrate(rows[:, 4:10], rows[:, 1], moving=True, axisymmetric_only=True)
    data["primary_model"] = "growth_only"
    with args.output.open("wb") as handle:
        np.savez_compressed(handle, **data)


def load_imig(path):
    table = fits.getdata(path, 1)
    return table[np.isfinite(table["SMD_0"]) & (table["SMD_0"] > 0.)]


def imig_height_moments(cells):
    if len(cells) == 0:
        return None
    r = np.linspace(*HEIGHT_RADII, 161)
    r0 = 8.122  # density-fit origin in the public Imig code
    h_in, h_out, h0, r_break, flare = cells["PARAMS_MED"][:, :5].T[..., None]

    def log_radial_density(x):
        return -h_out * (x-r0) + (h_out-h_in) * np.minimum(x-r_break, 0.)

    h = h0 + flare * (r-r0)
    a = HEIGHT_LIMIT / h
    mid = cells["SMD_0"][:, None] * np.exp(log_radial_density(r)-log_radial_density(r0))
    # SMD_0 is proportional to the public release's positive-z integral to 10 kpc.
    mid /= -2*h0*np.expm1(-10. / h0)
    column = -2 * mid * h * np.expm1(-a) * r

    def annulus_integral(values):
        return np.trapezoid(values * column, r, axis=1)

    mean = h * (1 - a / np.expm1(a))
    tail = (np.exp(-1. / h) - np.exp(-a)) / -np.expm1(-a)
    return np.column_stack([annulus_integral(x) for x in (1., mean, tail)])


def imig_height(cells):
    moments = imig_height_moments(cells)
    if moments is None:
        return None
    mass, mean, tail = moments.sum(axis=0)
    return [mean / mass, tail / mass]


def age_probability(age, lo, hi, dex):
    if dex == 0.:
        return (lo <= age) & (age < hi)
    x = np.log10(age)
    return ndtr((np.log10(hi)-x)/dex) - ndtr((np.log10(lo)-x)/dex)


def model_summary(rows, alpha, lo, hi, start, radii, height_limit, age_scatter, cells=None):
    r, vr, _, z, vz, _ = rows[:, start:start + 6].T
    select = (rows[:, 0] == alpha) & (r >= radii[0]) & (r < radii[1]) & (np.abs(z) < height_limit)
    age, Z, formed_mass = rows[select, 1:4].T
    if cells is None:
        comparison_weight = age_probability(age, lo, hi, age_scatter)
    else:
        comparison_weight = np.zeros(len(age))
        mh = np.log10(Z / SOLAR_Z)
        for cell in cells:
            mask = (mh >= cell["MIN_M_H"]) & (mh < cell["MAX_M_H"])
            comparison_weight[mask] += age_probability(age[mask], cell["MIN_AGE"],
                                                       cell["MAX_AGE"], age_scatter)
    w = formed_mass * comparison_weight
    mass_in_aperture = w.sum()
    if mass_in_aperture <= 0.:
        return None
    w /= mass_in_aperture
    abs_z = np.abs(z[select])

    def dispersion(values):
        q = values[select]
        return np.sqrt(w @ (q - w @ q)**2)

    return dict(mean_abs_z=w @ abs_z, tail_1kpc=w @ (abs_z > 1.), sigma_z=dispersion(vz),
                sigma_R=dispersion(vr), n_eff=1./(w @ w), mean_true_age=w @ age,
                formed_mass_in_aperture=mass_in_aperture,
                fraction_true_age_in_bin=w @ ((lo <= age) & (age < hi)))


def compare(args):
    if not np.isfinite(args.age_scatter) or args.age_scatter < 0.:
        raise ValueError("Log-age scatter must be finite and nonnegative")
    table = load_imig(args.imig)
    points = np.array(json.loads(VELOCITY_DATA.read_text())["rows"])
    with np.load(args.sample) as saved:
        rows = saved["rows"]
        complete = bool(saved["complete"]) if "complete" in saved else None
        settings = json.loads(str(saved["settings"])) if "settings" in saved else None
        replay_settings = json.loads(str(saved["replay_settings"])) if "replay_settings" in saved else None
        model = str(saved["primary_model"]) if "primary_model" in saved else "full"
        static_model = "static_original_birth" if "original_vT" in saved else "static"
        if complete is not True and not args.allow_partial:
            raise RuntimeError("No complete run marker; use --allow-partial for exploratory comparisons")
    starts = {model: 10}
    if len(rows) and np.all(np.isfinite(rows[:, 16:])):
        starts[static_model] = 16
    results = dict(complete=complete, n_orbits=len(rows), settings=settings,
                   replay_settings=replay_settings, age_scatter_dex=args.age_scatter, height=[], velocity=[])
    for alpha, sequence in enumerate(("LOW", "HIGH")):
        for lo, hi in zip(HEIGHT_AGES[:-1], HEIGHT_AGES[1:]):
            cells = table[(table["ALPHA_M"] == sequence) & (table["AGE"] >= lo) & (table["AGE"] < hi)]
            target = imig_height(cells)
            if target is not None:
                results["height"].append(dict(alpha=sequence, ages=[lo, hi], observation=target, **{
                    key: model_summary(rows, alpha, lo, hi, start, HEIGHT_RADII, HEIGHT_LIMIT,
                                       args.age_scatter, cells) for key, start in starts.items()
                }))
        for age in np.unique(points[points[:, 0] == alpha, 1]):
            data = points[(points[:, 0] == alpha) & (points[:, 1] == age), 3:]
            if len(data) < 2:
                continue
            lo, hi = age-.75, age+.75
            results["velocity"].append(dict(alpha=sequence, ages=[lo, hi],
                observation=np.median(data, axis=0).tolist(),
                chemistry_span=np.percentile(data, [16, 84], axis=0).tolist(), **{
                    key: model_summary(rows, alpha, lo, hi, start, VELOCITY_RADII, 2.,
                                       args.age_scatter) for key, start in starts.items()
                }))
    report = json.dumps(results, indent=2, allow_nan=False)
    if args.output is None:
        print(report)
    else:
        args.output.write_text(report + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    sample = commands.add_parser("run")
    sample.set_defaults(action=run)
    sample.add_argument("--output", type=Path, required=True)
    sample.add_argument("--seed", type=int, default=20261216)
    sample.add_argument("--n", type=int, default=1500, help="Initial births per one-Gyr cohort")
    sample.add_argument("--low-factor", type=float, default=1.)
    sample.add_argument("--high-factor", type=float, default=1.)
    sample.add_argument("--old-slope", type=float, default=0., help="Change in low-alpha multiplier per Gyr after 2 Gyr")
    sample.add_argument("--static", action="store_true", help="Also integrate the exact same states in the static control")
    sample.add_argument("--thin", action="store_true", help="Use inverse probability weighted subsampling")
    sample.add_argument("--reverse", action="store_true", help="Process older high-alpha cohorts first")
    replay = commands.add_parser("growth-only")
    replay.set_defaults(action=replay_axisymmetric)
    replay.add_argument("sample", type=Path)
    replay.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("compare")
    check.set_defaults(action=compare)
    check.add_argument("sample", type=Path)
    check.add_argument("--imig", type=Path, required=True, help="Imig et al. public mw_density_params.fits")
    check.add_argument("--age-scatter", type=float, default=.15, help="Log-age scatter in dex; 0 disables")
    check.add_argument("--allow-partial", action="store_true")
    check.add_argument("--output", type=Path, help="Write clean JSON to this path")
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
