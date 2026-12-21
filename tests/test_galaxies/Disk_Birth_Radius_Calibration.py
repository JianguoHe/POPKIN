"""Fit smooth birth-ring alternatives and test them on fresh orbit draws.

The Imig density fits in today's coordinates are targets, not birth profiles.
Fit only 3–5, 5–7, 9–11 kpc; hold out 7–9 and 11–13 kpc and adjacent age bins.
No other default is fitted. The age-error kernel is a sensitivity, as the
input SFH is itself based on inferred ages and is not deconvolved.
"""

import argparse
from itertools import product
import json
from pathlib import Path
import pickle
from time import perf_counter

import agama
import numpy as np
from scipy.special import ndtr, ndtri

from Disk_Birth_Chemistry import inner_disk_mass_factors
from Disk_Growth_Radial_Dispersion import QDF_SEED
from Disk_Candidate_Calibration import cohort_draws
from Disk_Historical_Birth_Calibration import Snapshot
from Disk_Imig_Chemical_Calibration import density_weights, spatial_integrals
from Disk_Imig_Global_Calibration import CHEM_EDGES, RADII, chemical_cell_indices, encode, mark, normalize
from Disk_Imig_MDF_Sensitivity import chemistry_probabilities
from Disk_Velocity_Calibration import HEIGHT_LIMIT, ORBIT_UNITS, RO_KPC, SOLAR_Z, load_imig
from Disk_Velocity_Potential_Replay import pieces, replay
from popkin.config import controls_default as defaults
from popkin.galaxies.MW.agama_sampling import (
    _DiskPhaseSpaceSampler, _derived_seed, _fit_guiding_radius_weights, _qdf_distribution_function,
)
from popkin.galaxies.MW.birth_chemistry import YoungDiskMetallicity, _YOUNG_SCATTER, _copula_for_radial_cdf
from popkin.galaxies.MW.birth_sampling import _DISK_R_MIN, _DONOR_KEY, _disk_parameters
from popkin.galaxies.MW.birth_radial import DiskBirthRadialProfile
from popkin.galaxies.MW.galaxy import MilkyWay


TRAIN = [0, 1, 3]
HELD = [2, 4]
SCATTERS = (0., .10, .15)
AGE_GROUPS = {
    'low': [(2.51, 5.01), (1., 2.51), (5.01, 7.94), (7.94, 10.), (10., 12.59)],
    'high': [(7.94, 10.), (5.01, 7.94), (10., 12.59), (3.16, 5.01)],
}
# A linear radial tilt, an optional broad shoulder near the solar-circle
# progenitor region, and separate proxy tests with relaxed radial support.
CHOICES = {
    'low': ('compact', 'strong_compact', 'compact_shoulder', 'shoulder'),
    'high': ('broad', 'shoulder', 'strong_shoulder'),
}
TILT = {'nominal': (0., 0.), 'compact': (.065, 0.), 'strong_compact': (.11, 0.),
        'compact_shoulder': (.085, .50), 'shoulder': (0., .40),
        'broad': (-.065, 0.), 'strong_shoulder': (0., .75)}
FREE = {'low': [(1., 3.), (3., 5.)], 'high': [(7., 9.), (9., 11.)]}
PROXY = {'low': ((11., 13.), (7., 9.)), 'high': ((3., 5.), (7., 9.))}
N_CHEM = len(CHEM_EDGES) + 1
CHEM_INTERVALS = np.column_stack((np.r_[-np.inf, CHEM_EDGES], np.r_[CHEM_EDGES, np.inf]))


def reference(path):
    table = load_imig(path)
    amp, _ = density_weights(table)
    cap = inner_disk_mass_factors(table) != 1.
    disk = {}
    for alpha in AGE_GROUPS:
        select = table['ALPHA_M'] == alpha.upper()
        cells = table[select]
        # Exactly the same fitted cells and abundance support for data and model.
        age, native = np.unique(np.column_stack([cells['MIN_AGE'], cells['MAX_AGE']]), axis=0, return_inverse=True)
        chem = chemical_cell_indices(cells)
        sums = np.array([spatial_integrals(cells, amp[select], cap[select], a, b, HEIGHT_LIMIT, 241)
                         for a, b in zip(RADII[:-1], RADII[1:], strict=True)])
        support = np.zeros((len(age), N_CHEM))
        support[native, chem] = 1.
        in_group = np.array([(age[:, 0] >= lo-1.e-6) & (age[:, 1] <= hi+1.e-6)
                             for lo, hi in AGE_GROUPS[alpha]])
        moments = np.zeros((len(in_group), len(RADII)-1, N_CHEM, 4))
        for group, keep in enumerate(in_group):
            for b in np.flatnonzero(support[keep].any(axis=0)):
                moments[group, :, b, :2] = sums[:, :, keep[native] & (chem == b)].sum(axis=2)
        disk[alpha] = dict(age=age, support=in_group[:, :, None]*support[None, :, :], obs=moments)
    return disk


def trial_fractions(base, edges, name, proxy_neighbor):
    if name == 'proxy':
        return .80*np.diff(base.cdf(edges)) + .20*proxy_neighbor
    beta, shoulder = TILT[name]
    if beta == shoulder == 0.:
        return np.diff(base.cdf(edges))
    r = base.ppf((np.arange(40000)+.5)/40000.)
    w = np.exp(-beta*r + shoulder*np.exp(-.5*((r-7.)/1.6)**2))
    return np.histogram(r, edges, weights=w)[0]/w.sum()


def moments(rows, chem, observed):
    ends = rows[:, 10:16]
    r, v, _, z, _, _ = ends.T
    mask = ((r[:, None] >= RADII[:-1]) & (r[:, None] < RADII[1:]) &
            (abs(z[:, None]) < HEIGHT_LIMIT)).T
    order = np.array([np.ones(len(rows)), abs(z), v, v**2])
    projection = (mask[:, None, :]*order[None, :, :]).reshape(-1, len(rows))
    hist = []
    # Each native fitted age–abundance cell is unique. Keep probability that
    # the model tracer is observed in that same support; do not renormalize it.
    for scatter in SCATTERS:
        age_p = mark(rows[:, 1], observed['age'], scatter)
        support = np.einsum('nt,gtm->gnm', age_p, observed['support'], optimize=True)
        hist.append(np.einsum('kn,gnm->gkm', projection, support*chem[None, :, :], optimize=True)
                    .reshape(len(support), len(mask), 4, N_CHEM).transpose(0, 1, 3, 2))
    return np.array(hist)


def saved_orbits(root, alpha, key, epoch, seed):
    """Use the existing fiducial dispersion replay where it covers this window.

    The older full-age orbit archive fills gaps for the pilot only. Some of
    its birth velocity scales differ from the production settings, which is
    an additional reason not to adopt a result from the pilot alone.
    """
    src = root/'growth_sr'/f'{alpha}_moderate_36_{seed}.npz'
    with np.load(src) as saved:
        r = saved['rows']
        use = (r[:, 2] >= epoch[0]) & (r[:, 2] < epoch[1])
        known = np.unique(r[use, 0])
        if not saved['solved'][use].all():
            raise ValueError(f'Incomplete archive: {src}')
        data = np.zeros((use.sum(), 22))
        data[:, 1] = r[use, 2]
        data[:, 3] = saved['weight'][use]*1.e9
        data[:, 4:10] = r[use, 5:]/ORBIT_UNITS
        data[:, 10:16] = saved['end'][use]
    if len(known) < epoch[1]-epoch[0]:
        with np.load(root/'imig_candidate'/'validation'/f'epoch-{alpha}-{key}-nominal.npz') as saved:
            earlier = saved['rows']
            data = np.concatenate((data, earlier[~np.isin(np.floor(earlier[:, 1]), known)]))
    return data


def run_grid(args, obs, choices=None, frozen=None):
    start = perf_counter()
    galaxy = MilkyWay()
    mh_bounds = np.log10(np.asarray(galaxy.Z)/SOLAR_Z)
    bg_params = defaults.milky_way_evolving_background_parameters
    _, bg, boundaries, pots = pieces(True, True, True, bg_params, None)
    edges = defaults.milky_way_birth_radius_edges_kpc
    # Use the production donor subtraction. Its radial target is never adjusted here.
    birth_seed = QDF_SEED if args.mode == 'pilot' else args.seed
    galaxy.prepare_birth_sampler(enable_evolving_background=True, seed=birth_seed)
    prepared = galaxy._birth_sampler
    result = {alpha: {} for alpha in AGE_GROUPS}
    for k, sequence, epoch, pars in _disk_parameters(None):
        alpha = sequence.split('_')[0]
        is_high = alpha == 'high'
        cohorts = [c for c in galaxy._birth_cohorts if c.code == is_high and epoch[0] <= c.window.tau_min < epoch[1]]
        base = prepared.disks[k]
        backend = Snapshot(float(np.mean(epoch)), bg_params)
        backend.check_forces(bg)
        options = ['nominal']
        if choices is None:
            if epoch in FREE[alpha]:
                options += CHOICES[alpha]
            if epoch == PROXY[alpha][0] and args.mode != 'pilot':
                options.append('proxy')
        elif choices[alpha].get(epoch, 'nominal') != 'nominal':
            options.append(choices[alpha][epoch])
        result[alpha][epoch] = {}
        pilot = args.mode == 'pilot'
        if pilot or (args.reuse_unchanged and len(options) == 1):
            archive = saved_orbits(args.archives, alpha, k, epoch, args.archive_seed)
        else:
            archive = None
        for name in options:
            target = np.asarray(defaults.milky_way_birth_radial_fractions[sequence][epoch])
            sampler, radial, fit = base.phase_space, base.radial_profile, base.diagnostics
            if name != 'nominal':
                neighbor = np.asarray(defaults.milky_way_birth_radial_fractions[sequence][PROXY[alpha][1]])
                target = (trial_fractions(radial, edges, name, neighbor) if frozen is None else frozen[alpha][epoch])
                pot, length, speed, _ = backend.model
                df = _qdf_distribution_function(agama, pot, length, speed, RO_KPC, pars)
                profile = DiskBirthRadialProfile(edges, target, pars['hr'], r_min=_DISK_R_MIN, r_max=edges[-1])
                weight, radial, fit = _fit_guiding_radius_weights(agama, pot, df, length, profile,
                    _derived_seed(args.seed, 100_000+k*10_000), sequence=sequence)
                sampler = _DiskPhaseSpaceSampler(backend, df, pars, profile.support, 10., weight,
                                                 _derived_seed(args.seed, k*10_000))
            if fit['max_cdf_error'] > .02:
                raise RuntimeError(f'Birth CDF inaccurate for {alpha}, {epoch}, {name}: {fit}')
            if k == 0:
                slope = defaults.milky_way_birth_metallicity_gradients[sequence][epoch]
                marginal = YoungDiskMetallicity(radial.edges, radial.probabilities, slope)
            else:
                marginal, _, slope = _copula_for_radial_cdf(sequence, epoch, radial)
            if k in prepared.disk_marginals and name == 'nominal':
                marginal = prepared.disk_marginals[k]
            if archive is not None:
                rows = archive.copy()
                if name != 'nominal':
                    # Orbit response with the original conditional velocities.
                    # Candidate support must be within nominal support here.
                    ring = np.clip(np.searchsorted(edges, rows[:, 4]*RO_KPC, side='right')-1, 0, len(edges)-2)
                    initial = np.diff(base.radial_profile.cdf(edges))
                    actual = np.diff(radial.cdf(edges))
                    if (actual[initial == 0.] > 1.e-10).any():
                        raise ValueError('The orbit pilot cannot add support in an empty birth annulus')
                    pre = rows[:, 3].copy()
                    ratio = np.divide(actual, initial, where=initial>0., out=np.zeros_like(actual))
                    rows[:, 3] *= ratio[ring]
                    for year in range(int(epoch[0]), int(epoch[1])):
                        at_age = np.floor(rows[:, 1]) == year
                        rows[at_age, 3] *= pre[at_age].sum()/rows[at_age, 3].sum()
                r = rows[:, 4]*RO_KPC
            else:
                initial_radial = prepared.donor_profile if k == _DONOR_KEY else radial
                draws = [cohort_draws(c, {'baseline': marginal}, initial_radial,
                                     prepared.transfer if c.window.tau_min == 12. and is_high else None,
                                     seed=args.seed, qdf_key=k, n=args.n, mh_bounds=mh_bounds)[0] for c in cohorts]
                rows = np.concatenate(draws)
                r = rows[:, 4]*RO_KPC
                phase = sampler.sample(r, rng=np.random.default_rng(_derived_seed(args.seed, 4251+k)))
                rows[:, [7, 5, 6, 8]] = phase/ORBIT_UNITS[[3, 1, 2, 4]]
                rows[:, 10:16] = replay(rows[:, 4:10], rows[:, 1], boundaries, pots)
            if k == 0:
                lo, hi = np.clip(CHEM_INTERVALS, *mh_bounds).T
                center = marginal._mean(r)[:, None]
                p = ndtr((hi-center)/_YOUNG_SCATTER)-ndtr((lo-center)/_YOUNG_SCATTER)
                p = normalize(p)
            else:
                rank_cdf = prepared.donor_profile if k == _DONOR_KEY else radial
                rank = ndtri(np.clip(rank_cdf.cdf(r), np.finfo(float).eps, np.nextafter(1., 0.)))
                p = chemistry_probabilities(marginal, rank)
            h = moments(rows, p*rows[:, 3, None], obs[alpha])
            result[alpha][epoch][name] = dict(moments=h, fractions=target, rho=getattr(marginal, 'rho', None),
                                                slope=slope, cdf=float(fit['max_cdf_error']), n=len(rows))
            print(alpha, epoch, name, len(rows), f'CDF {fit["max_cdf_error"]:.4g}; {perf_counter()-start:.1f} s', flush=True)
    return result


def total(grid, choices):
    return sum(entries[choices.get(epoch, 'nominal')]['moments'] for epoch, entries in grid.items())


def tv(a, b):
    return float(.5*np.abs(a-b).sum())


def joint_tv(a, b, rings):
    x, y = a[rings].ravel(), b[rings].ravel()
    return tv(normalize(x), normalize(y))


def results(model, obs):
    out = []
    for m in model:
        by_age = []
        for a, b in zip(m, obs, strict=True):
            x, y = a[:, :, 0], b[:, :, 0]
            xr, yr = normalize(x.sum(axis=1)), normalize(y.sum(axis=1))
            cdf = (xr-yr).cumsum()
            vel_mom = a.sum(axis=1)[2]
            h = vel_mom[1] / vel_mom[0]
            sigma = np.sqrt(max(0., vel_mom[3]/vel_mom[0]-(vel_mom[2]/vel_mom[0])**2))
            by_age.append(dict(train=joint_tv(x, y, TRAIN), held=joint_tv(x, y, HELD),
                               all=joint_tv(x, y, slice(None)), radial=tv(xr, yr), solar_mdf=tv(normalize(x[2]), normalize(y[2])),
                               solar_abs_err=abs(xr[2]-yr[2]), radial_cdf_max=max(abs(cdf)),
                               share=xr, mdf=normalize(x), height=h, sigma_R=sigma))
        out.append(by_age)
    return out


def fit(grid, obs, alpha):
    epochs = FREE[alpha]
    trials = []
    for combo in product(*(grid[e] for e in epochs)):
        choices = dict(zip(epochs, combo, strict=True))
        m = total(grid, choices)[0, 0, :, :, 0]
        y = obs[0, :, :, 0]
        prior = np.mean([tv(grid[e][c]['fractions'], grid[e]['nominal']['fractions']) for e, c in choices.items()])
        penalty = .30*prior
        mass = tv(normalize(m[TRAIN].sum(axis=1)), normalize(y[TRAIN].sum(axis=1)))
        trials.append((joint_tv(m, y, TRAIN) + .50*mass + penalty, combo))
    return [(score, combo) for score, combo in sorted(trials)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('imig', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--mode', choices=('fit', 'pilot', 'test', 'proxy'), default='fit')
    p.add_argument('--trained', type=Path, help='Fit output pickle for independent test')
    p.add_argument('--archives', type=Path, default=Path(__file__).resolve().parent/'qdf_results')
    p.add_argument('--archive-seed', type=int, default=112945)
    p.add_argument('--reuse-unchanged', action='store_true', help='Reuse existing orbit archives only in unchanged windows')
    p.add_argument('--seed', type=int, default=678314)
    p.add_argument('--n', type=int, default=900, help='Approximate draws per one-Gyr interval')
    args = p.parse_args()
    if args.mode == 'test' and args.trained is None:
        p.error('--mode test requires --trained')
    if args.n < 1:
        p.error('--n must be positive')
    obs = reference(args.imig)
    choices = frozen = None
    if args.mode == 'test':
        with args.trained.open('rb') as f:
            training = pickle.load(f)
        choices = training['choices']
        frozen = {alpha: {epoch: training['grid'][alpha][epoch][name]['fractions']
                          for epoch, name in selected.items()} for alpha, selected in choices.items()}
    elif args.mode == 'proxy':
        choices = {alpha: {spec[0]: 'proxy'} for alpha, spec in PROXY.items()}
    grid = run_grid(args, obs, choices, frozen)
    rankings = None
    if choices is None:
        rankings = {alpha: fit(g, obs[alpha]['obs'], alpha) for alpha, g in grid.items()}
        choices = {alpha: dict(zip(FREE[alpha], entries[0][1], strict=True)) for alpha, entries in rankings.items()}
    report = dict(seed=args.seed, n=args.n, mode=args.mode, archive_seed=args.archive_seed, reuse_unchanged=args.reuse_unchanged, age_scatter=SCATTERS, radii=RADII, chemistry_edges=CHEM_EDGES,
                  choices={alpha: [[*epoch, name] for epoch, name in ch.items()] for alpha, ch in choices.items()},
                  training_rankings=rankings, observation={}, comparisons={}, profiles={})
    for alpha, g in grid.items():
        data = obs[alpha]['obs']
        report['observation'][alpha] = dict(age_groups=AGE_GROUPS[alpha], share=normalize(data[..., 0].sum(axis=-1)),
                                            mdf=normalize(data[..., 0]),
                                            height=data.sum(axis=2)[:, 2, 1]/data.sum(axis=2)[:, 2, 0])
        models = {'nominal': {}, 'selected': choices[alpha]}
        if args.mode == 'fit':
            models['proxy'] = {PROXY[alpha][0]: 'proxy'}
        report['comparisons'][alpha] = {name: results(total(g, mapping), data) for name, mapping in models.items()}
        report['profiles'][alpha] = {str(epoch): {name: {key: val for key, val in e.items() if key != 'moments'}
                                                for name, e in entries.items()} for epoch, entries in g.items()}
        print(alpha, choices[alpha], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix('.json').write_text(json.dumps(report, default=encode, indent=2)+'\n')
    with args.output.with_suffix('.pkl').open('wb') as f:
        pickle.dump(dict(grid=grid, choices=choices, observation=obs, report=report), f)


if __name__ == '__main__':
    main()
