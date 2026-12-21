"""Create per-year files for Disk_Imig_Joint_Response.py using galpy C orbits.

With --archive, use Disk_Growth_Radial_Dispersion's saved ``moderate_36``
tracks instead of drawing new initial conditions. Both modes keep the phase
space (R, vR, vT, z, vz, phi) in kpc, km/s and radians in the output.
"""
import argparse
import csv
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.special import ndtri

from Disk_Candidate_Calibration import cohort_draws
from Disk_Imig_MDF_Sensitivity import chemistry_probabilities
from Disk_Velocity_Calibration import ORBIT_UNITS, RO_KPC, SOLAR_Z
from Disk_Velocity_Potential_Replay import pieces, replay
from popkin.config import controls_default as cfg
from popkin.galaxies import MilkyWay
from popkin.galaxies.MW.agama_sampling import _derived_seed
from popkin.galaxies.MW.birth_chemistry import MetallicityMarginal, metallicity_marginal
from popkin.galaxies.MW.birth_sampling import _disk_parameters
from popkin.galaxies.MW.potential import _smooth, galactic_orbit_potentials

RADIAL_PRIOR_TABLE = Path(__file__).with_name('data')/'Disk_Birth_Radial.csv'
TARGET = {'low': (2.51, 5.01), 'high': (7.94, 10.)}


def rank(radius, mass):
    order = np.argsort(radius)
    w = mass[order]/mass.sum()
    q = np.empty(len(w))
    q[order] = np.cumsum(w)-w/2.
    return ndtri(np.clip(q, 1.e-15, 1.-1.e-15))


def archives(path, alpha):
    with np.load(path) as f:
        rows, ends, solved, w, checks = (f[key] for key in ('rows', 'end', 'solved', 'weight', 'checks'))
    if not solved.all():
        raise ValueError(f'Incomplete orbits: {path}')
    correlation = dict(checks[:, :2])
    for y in np.unique(rows[:,0]).astype(int):
        selected = rows[:,0] == y
        sample = rows[selected]
        rscore = rank(sample[:,5], sample[:,4])
        mdf = metallicity_marginal(alpha+'_alpha_disk', y+.5)
        if y in correlation:
            rho = correlation[y]
        else:
            # Some legacy libraries do not log rho; infer it from the archived
            # abundance draws to reconstruct the chemistry probabilities.
            mscore = ndtri(np.clip(mdf.cdf(sample[:,3]),1.e-12,1.-1.e-12))
            weight = sample[:,4]/sample[:,4].sum()
            rho = np.clip((weight*rscore)@mscore / np.sqrt(((weight*rscore)@rscore)*((weight*mscore)@mscore)), -.995,.995)
        chemistry = chemistry_probabilities(MetallicityMarginal(mdf.bins, mdf.probabilities, rho), rscore)
        yield y, dict(age=sample[:,2], initial=sample[:,5:], mass=w[selected]*1.e9,
                      chemistry=chemistry, full=ends[selected], rho=rho)


def fresh(args):
    galaxy = MilkyWay()
    mh_bounds = np.log10(np.asarray(galaxy.Z)/SOLAR_Z)
    radial_fractions = cfg.milky_way_birth_radial_fractions
    if args.ratcliffe_radii:
        with RADIAL_PRIOR_TABLE.open(newline='') as f:
            row = next(r for r in csv.DictReader(f) if
                       (r['alpha'], r['tau_lo_gyr'], r['tau_hi_gyr']) == ('low', '3', '5'))
        edges = cfg.milky_way_birth_radius_edges_kpc
        fractions = tuple(float(row[f'R_{lo:g}_{hi:g}']) for lo, hi in zip(edges[:-1], edges[1:], strict=True))
        low = {**radial_fractions['low_alpha_disk'], (3., 5.): fractions}
        radial_fractions = {**radial_fractions, 'low_alpha_disk': low}
    with patch.object(cfg, 'milky_way_birth_radial_fractions', radial_fractions):
        galaxy.prepare_birth_sampler(enable_evolving_background=True, seed=args.seed)
    prepared = galaxy._birth_sampler
    sequence = args.alpha+'_alpha_disk'
    for key, seq, epoch, _ in _disk_parameters(None):
        if seq != sequence or (args.years and not any(epoch[0]<=y<epoch[1] for y in args.years)):
            continue
        disk = prepared.disks[key]
        if key not in prepared.disk_marginals:
            continue  # use native-age replays above 1 Gyr
        mdf = prepared.disk_marginals[key]
        radial = prepared.donor_profile if seq == 'high_alpha_disk' and epoch[0]==11. else disk.radial_profile
        if disk.diagnostics['max_cdf_error'] > .02:
            raise RuntimeError(f'Birth CDF inaccurate for {seq} {epoch}')
        for cohort in galaxy._birth_cohorts:
            y = int(cohort.window.tau_min)
            if (cohort.code != (args.alpha == 'high') or not epoch[0] <= y < epoch[1]
                    or (args.years and y not in args.years)):
                continue
            transfer = prepared.transfer if seq == 'high_alpha_disk' and y == 12 else None
            rows, _, _ = cohort_draws(cohort, {'baseline':mdf}, radial, transfer,
                                      seed=args.seed, qdf_key=key, n=args.n, mh_bounds=mh_bounds)
            r = rows[:,4]*RO_KPC
            q = np.clip(radial.cdf(r),1.e-15,1.-1.e-15)
            phase = disk.phase_space.sample(r, rng=np.random.default_rng(_derived_seed(args.seed,4251+key+100*y)))
            rows[:, [7,5,6,8]] = phase/ORBIT_UNITS[[3,1,2,4]]
            yield y, dict(age=rows[:,1], initial=rows[:,4:10]*ORBIT_UNITS, mass=rows[:,3],
                          chemistry=chemistry_probabilities(mdf, ndtri(q)), rho=mdf.rho,
                          max_cdf_error=disk.diagnostics['max_cdf_error'])


def early_weak_bar(restore_by):
    """Halve the growing bar, then restore today's amplitude smoothly."""
    background = cfg.milky_way_evolving_background_parameters
    _, base = galactic_orbit_potentials(enable_spiral=True, enable_evolving_background=True,
                                      evolving_background_parameters=background)
    reference, bar = galactic_orbit_potentials(enable_bar=True)
    thin, thick = list(bar)[len(reference):]
    growth_peak = cfg.milky_way_bar_parameters['growth_gyr'][1]
    if not 0. <= restore_by < growth_peak:
        raise ValueError('Bar amplitude must be restored between the end of growth and today')
    times, _ = pieces(True, True, True, background, None)[2:]

    def taper(potential):
        return .5*potential + _smooth(potential, (growth_peak, restore_by), amp=.5)

    return times, (base, base+taper(thin), base+taper(thin+thick), base+taper(thick))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('--alpha', choices=('low', 'high'), required=True)
    ap.add_argument('--archive', type=Path)
    ap.add_argument('--years', type=int, nargs='+')
    ap.add_argument('--target-ages-only', action='store_true')
    ap.add_argument('--ratcliffe-radii', action='store_true',
                    help='Restore the 3–5 Gyr low-alpha birth radii; keep the fiducial slope')
    ap.add_argument('--seed',type=int,default=923857)
    ap.add_argument('--n',type=int,default=1600,help='Approximate draws per birth year')
    ap.add_argument('--models',nargs='+', choices=('full','axisym','bar','spiral','weak_bar'),default=('full',))
    ap.add_argument('--bar-restoration-gyr', type=float, nargs='+', default=(),
                    help='Also replay a half-strength young bar restored by these lookback times')
    a = ap.parse_args()
    if a.ratcliffe_radii and (a.archive or a.alpha != 'low'):
        ap.error('--ratcliffe-radii requires a fresh low-alpha replay')
    start = perf_counter()
    branches = dict(full=(True,True,None), axisym=(False,False,None), bar=(True,False,None),
                    spiral=(False,True,None), weak_bar=(True,True,{'force_ratio':.10}))
    options = {name:pieces(True,bar,spiral,cfg.milky_way_evolving_background_parameters,bar_params)[2:]
               for name in a.models for bar,spiral,bar_params in (branches[name],)}
    options.update({f'early{tau:g}': early_weak_bar(tau) for tau in a.bar_restoration_gyr})
    a.output.mkdir(exist_ok=True,parents=True)
    for year, data in (archives(a.archive,a.alpha) if a.archive else fresh(a)):
        if a.years and year not in a.years:
            continue
        if a.target_ages_only:
            lo, hi = TARGET[a.alpha]
            keep = (data['age'] >= lo) & (data['age'] < hi)
            if not keep.any():
                continue
            data = {k:v[keep] if np.ndim(v)>0 else v for k,v in data.items()}
        for name, (times, pots) in options.items():
            if name not in data:
                data[name] = replay(data['initial']/ORBIT_UNITS, data['age'], times, pots)
        np.savez_compressed(a.output/f'{a.alpha}-{year}.npz', **data)
        print(a.alpha, year, len(data['age']), f'{perf_counter()-start:.1f} s', flush=True)


if __name__ == '__main__':
    main()
