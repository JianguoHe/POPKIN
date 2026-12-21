"""Paired tests of birth potentials and warmer disk birth DFs.

Keep the replay's age, physical birth radius, azimuth and mass weights fixed.
Use the corrected chemistry of each parent population and compare to the
same Imig age/abundance support, not just the number in the solar annulus.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtri

from Disk_Candidate_Calibration import match_slope
from Disk_Imig_Chemical_Calibration import CHECK_AGES, density_weights, make_comparison, spatial_integrals
from Disk_Imig_Global_Calibration import RADII, encode
from Disk_Imig_MDF_Sensitivity import chemistry_probabilities
from Disk_Birth_Chemistry import inner_disk_mass_factors
from Disk_Velocity_Calibration import HEIGHT_LIMIT, RO_KPC, VO_KMS, load_imig, overrides
from Disk_Velocity_Potential_Replay import MILD, STRONG, pieces, replay
from popkin.config import controls_default as controls
from popkin.galaxies.MW.agama_sampling import (
    _DiskPhaseSpaceSampler, _DiskPotential, _derived_seed, _fit_guiding_radius_weights,
    _qdf_distribution_function,
)
from popkin.galaxies.MW.birth_chemistry import metallicity_marginal
from popkin.galaxies.MW.birth_radial import DiskBirthRadialProfile
from popkin.galaxies.MW.birth_sampling import _DISK_R_MIN, _disk_parameters


def select_catalog(path, n, rng):
    with np.load(path) as data:
        rows, groups = data['rows'], data['strata']
    indices = np.argsort(groups, kind='stable')
    partitions = np.split(indices, np.flatnonzero(np.diff(groups[indices])) + 1)
    batch = []
    for ids in partitions:
        take = ids if len(ids) <= n else rng.choice(ids, n, replace=False)
        sample = rows[take].copy()
        sample[:, 3] *= rows[ids, 3].sum() / sample[:, 3].sum()
        batch.append((sample, groups[take]))
    return np.concatenate([b[0] for b in batch]), np.concatenate([b[1] for b in batch])


def kinematics(rows, age_bounds):
    lo, hi = age_bounds
    keep = ((rows[:, 1] >= lo) & (rows[:, 1] < hi) & (rows[:, 10] >= 7.)
            & (rows[:, 10] < 9.) & (abs(rows[:, 13]) < 2.))
    w = rows[keep, 3]
    if not len(w) or w.sum() <= 0.:
        return None
    v = rows[keep, 11:15][:, [0, 1, 3]]
    mean = np.average(v, weights=w, axis=0)
    sigma = np.sqrt(np.average((v-mean)**2, weights=w, axis=0))
    return dict(n_eff=w.sum()**2/(w@w), v_phi=mean[1], sigma_r=sigma[0], sigma_z=sigma[2])


def run(args):
    import agama
    from Disk_Historical_Birth_Calibration import Snapshot

    alpha = args.alpha.upper()
    rows, groups = select_catalog(args.replay/f'{args.alpha}_nominal.npz', args.per_stratum,
                                  np.random.default_rng(args.seed))
    if args.ages is not None:
        use = (rows[:, 1] >= args.ages[0]) & (rows[:, 1] < args.ages[1])
        rows, groups = rows[use], groups[use]

    table = load_imig(args.imig)
    amplitude, _ = density_weights(table)
    cap = inner_disk_mass_factors(table) != 1.
    masks = table['ALPHA_M'] == alpha
    fm, fh = map(np.array, zip(*(spatial_integrals(table, amplitude, cap, lo, hi, HEIGHT_LIMIT, 401)
                                for lo, hi in zip(RADII[:-1], RADII[1:], strict=True)), strict=True))
    growth = MILD if args.history == "mild" else STRONG
    _, _, boundaries, pots = pieces(True, not args.axisymmetric, not args.axisymmetric, growth, None)
    variants, diagnostics = {}, {}
    slopes = {(r['alpha'], int(r['tau_lo_gyr']), int(r['tau_hi_gyr'])): float(r['target_slope_dex_per_kpc'])
              for r in np.genfromtxt(Path(__file__).with_name('data')/'Disk_Birth_Chemistry.csv',
                                     delimiter=',', names=True, dtype=None, encoding='utf-8')}
    ages = CHECK_AGES[alpha]
    start = perf_counter()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.models[0] != 'present' and args.control is None:
        raise ValueError('Start with present or specify --control')
    if args.control is not None:
        with np.load(args.control) as initial:
            np.testing.assert_array_equal(initial['strata'], groups)
            np.testing.assert_array_equal(initial['rows'][:, :5], rows[:, :5])
            if 'chemistry' not in initial:
                raise ValueError('Control is missing chemical probabilities; regenerate it with --models present')
            chemistry = initial['chemistry']
    for name in args.models:
        output = rows.copy()
        # All variants share the chemistry/rank of their input births. Compute
        # it with the present calibration and reuse it when just the DF changes.
        p = None
        diagnostic = []
        qdf = overrides(1., 0., 1.)
        if name == 'warm':
            qdf = overrides(2.6, -.10, 1.75)
        elif name == 'moderate' and alpha == 'HIGH':
            qdf = overrides(1., 0., 1.5)
        elif name == 'moderate':
            qdf = {'low_alpha_disk': {epoch: {'sz': sz} for epoch, sz in
                    zip(((1., 3.), (3., 5.), (5., 7.), (7., 9.), (9., 11.), (11., 13.)),
                        (16., 20., 22., 22., 22., 22.), strict=True)}}

        for key, seq, epoch, pars in _disk_parameters(qdf):
            if not seq.startswith(args.alpha):
                continue
            use = (rows[:, 1] >= epoch[0]) & (rows[:, 1] < epoch[1])
            if not use.any():
                continue
            backend = Snapshot(float(np.mean(epoch)), growth) if name != 'present' else _DiskPotential(RO_KPC, VO_KMS)
            pot, length, speed, _ = backend.model
            df = _qdf_distribution_function(agama, pot, length, speed, RO_KPC, pars)
            fractions = controls.milky_way_birth_radial_fractions[seq][epoch]
            target = DiskBirthRadialProfile(controls.milky_way_birth_radius_edges_kpc,
                                            fractions, pars['hr'], r_min=_DISK_R_MIN, r_max=25.)
            weights, radial, checks = _fit_guiding_radius_weights(
                agama, pot, df, length, target, _derived_seed(582015, 100_000+key*10_000), sequence=seq)
            sampler = _DiskPhaseSpaceSampler(backend, df, pars, target.support, 10., weights,
                                             _derived_seed(args.seed, key*10_000))
            radius = rows[use, 4]*RO_KPC
            coord = sampler.sample(radius, rng=np.random.default_rng(_derived_seed(args.seed, key*100)))
            output[use, 5:9] = coord[:, [1, 2, 0, 3]] / np.array([VO_KMS, VO_KMS, RO_KPC, VO_KMS])
            if name == 'present':
                if epoch[0] > 0.:
                    marginal = metallicity_marginal(seq, float(np.mean(epoch)))
                    marginal, _ = match_slope(marginal, radial, slopes[(args.alpha, *epoch)])
                    rank = ndtri(np.clip(radial.cdf(radius), 1.e-15, 1.-1.e-15))
                    prob = chemistry_probabilities(marginal, rank)
                else:
                    from Disk_Imig_Global_Calibration import CHEM_EDGES
                    from Disk_Velocity_Calibration import SOLAR_Z
                    prob = np.eye(len(CHEM_EDGES)+1)[np.searchsorted(CHEM_EDGES, np.log10(rows[use, 2]/SOLAR_Z))]
                if p is None:
                    p = np.empty((len(rows), prob.shape[1]))
                p[use] = prob
            diagnostic.append(dict(epoch=epoch, cdf_error=checks['max_cdf_error'], s_r=pars['sr'], s_z=pars['sz']))
        if p is not None:
            chemistry = p
        output[:, 10:16] = replay(output[:, 4:10], output[:, 1], boundaries, pots)
        variants[name] = (output, groups, chemistry)
        diagnostics[name] = dict(fits=diagnostic, solar_kinematics={f'{lo:g}–{hi:g}': kinematics(output,(lo,hi)) for lo,hi in ages})
        np.savez_compressed(args.output.with_name(f'{args.output.stem}_{name}.npz'), rows=output, strata=groups, chemistry=chemistry)
        report = dict(configuration=dict(seed=args.seed, history=args.history, axisymmetric=args.axisymmetric,
                                         n=len(rows), per_stratum=args.per_stratum), diagnostics=diagnostics,
                      comparison=make_comparison(table[masks], fm[:, masks], fh[:, masks], variants, alpha))
        args.output.write_text(json.dumps(report, default=encode, allow_nan=False, indent=2)+'\n')
        print(args.alpha, name, len(rows), f'{perf_counter()-start:.1f} s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--alpha', required=True, choices=('low', 'high'))
    parser.add_argument('--imig', type=Path, required=True)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--models', nargs='+', choices=('present', 'snapshot', 'warm', 'moderate'),
                        default=['present', 'snapshot'])
    parser.add_argument('--control', type=Path, help='Reuse chemistry from a matching prior present run')
    parser.add_argument('--ages', nargs=2, type=float, help='Restrict the true-age replay for a pilot')
    parser.add_argument('--history', choices=('mild', 'strong'), default='mild')
    parser.add_argument('--axisymmetric', action='store_true')
    parser.add_argument('--per-stratum', type=int, default=14)
    parser.add_argument('--seed', type=int, default=6435019)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args())
