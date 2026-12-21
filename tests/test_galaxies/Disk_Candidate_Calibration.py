"""Test revised Milky Way chemistry and a modest old high-alpha birth-radius tail.

New age/radius-stratified draws. Chemistry-only alternatives share one phase
sample and orbit replay; the tail also refits the guiding-radius weights.
Neither the production controls nor the manuscript are inputs to be edited.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from galpy.potential import MWPotential2014
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri, roots_legendre

from Disk_Birth_Chemistry import RHO_LIMIT, TARGET_GRADIENTS, age_fractions, inner_disk_mass_factors
from Disk_Historical_Birth_Calibration import Snapshot
from Disk_Imig_Calibration_Followup import BANDS, mass_geometry
from Disk_Imig_Global_Calibration import (
    CHEM_EDGES, RADII, age_and_chemistry_cells, annulus_masks, encode, mark,
    normalize, obs_annuli, payload, species,
)
from Disk_Paired_Observation import bootstrap_factors
from Disk_Velocity_Calibration import ORBIT_UNITS, RO_KPC, SOLAR_Z, load_imig, overrides
from Disk_Velocity_Potential_Replay import MILD, pieces, replay
from popkin.config import controls_default as controls
from popkin.galaxies.MW.agama_sampling import (
    _DiskPhaseSpaceSampler, _derived_seed, _fit_guiding_radius_weights, _qdf_distribution_function,
)
from popkin.galaxies.MW.birth_chemistry import (
    _YOUNG_SCATTER, MetallicityMarginal, YoungDiskMetallicity, _copula_for_radial_cdf, _normal_interval,
)
from popkin.galaxies.MW.birth_radial import DiskBirthRadialProfile
from popkin.galaxies.MW.birth_sampling import (
    _DISK_R_MIN, _DONOR_KEY, _BulgeTransfer, _DonorRadialCDF, _disk_parameters,
)
from popkin.galaxies.MW.bulge_sampling import _get_bulge_table
from popkin.galaxies.MW.galaxy import MilkyWay

TAIL_EPOCH = (9, 11)
TAIL_MASS = .04
HIGH_GRADIENT_SCALE = .50
# Split the broad outer bin so both the outer-disk birth tail and solar-orbit
# contributions are sampled. Include the tracer cutoff to make its take constant.
STRATA_EDGES = np.array([0., 2., 4., 5., 6., 7., 8., 9., 10., 12., 15., 25.])
DRAWS_PER_BAND = np.array([.023, .065, .085, .11, .14, .19, .19, .11, .06, .025, .015])


def recalc_low_mdf(cells, factors, epoch, rho):
    low = cells['ALPHA_M'] == 'LOW'
    rows = cells[low]
    mass = 10.**rows['LOG_STELLAR_MASS'] * age_fractions(rows, epoch)[:, 0] * factors[low]
    bins, inv = np.unique(np.column_stack((rows['MIN_M_H'], rows['MAX_M_H'])), axis=0, return_inverse=True)
    totals = np.bincount(inv, weights=mass)
    keep = totals > 0.
    return MetallicityMarginal(bins[keep], totals[keep], rho)


def slope_function(marginal, radial):
    """Population OLS slope of birth [M/H] on R, compatible with Disk_Birth_Chemistry."""
    x, w = roots_legendre(200)
    w /= 2.
    q, rank = (x+1.)/2., ndtri((x+1.)/2.)
    r = radial.ppf(q)
    dr = r - w @ r
    var_r = w @ dr**2

    def slope(rho):
        u = ndtr(rho*rank[:, None] + np.sqrt(1.-rho*rho)*rank[None, :])
        return float(((w*dr) @ (marginal.ppf(u) @ w))/var_r)

    return slope


def match_slope(marginal, radial, target):
    slope = slope_function(marginal, radial)
    cap = -RHO_LIMIT
    rho = cap if slope(cap) > target else brentq(lambda rho: slope(rho) - target, cap, 0.)
    return MetallicityMarginal(marginal.bins, marginal.probabilities, rho), slope(rho)


def compare_selection(marginal, transfer, mh_bounds):
    full = np.asarray(marginal.probability_between(*mh_bounds)).item()
    disk, tracer = transfer.metallicity_fractions(marginal, mh_bounds)
    np.testing.assert_allclose((1.-transfer.eta)*disk+transfer.eta*tracer, full, atol=5e-13, rtol=0.)
    return dict(parent=full, disk=disk, tracer=tracer)


def sample_chemistry(marginal, q, radius, gaussian, uniform, mh_bounds):
    if isinstance(marginal, YoungDiskMetallicity):
        mean = marginal._mean(radius)
        standardized = (np.asarray(mh_bounds)[:, None] - mean)/_YOUNG_SCATTER
        start, retained = _normal_interval(*standardized)
        z = ndtri(np.clip(start + uniform*retained, np.finfo(float).tiny, np.nextafter(1., 0.)))
        m = mean + _YOUNG_SCATTER*np.where(standardized[0] > 0., -z, z)
        np.testing.assert_array_less(-1e-12, retained)
    else:
        # R marginal stays the same, so sampling m|R is the same joint law as
        # production's m-first order for the full metallicity range used here.
        u = ndtr(marginal.rho*ndtri(q) + np.sqrt(1.-marginal.rho**2)*gaussian)
        m = marginal.ppf(u)
        retained = np.ones_like(m)
    return SOLAR_Z*10.**m, retained


def cohort_draws(cohort, variants, radial, transfer, *, seed, qdf_key, n, mh_bounds):
    """Allocate exact full-support mass per age and birth-radius stratum."""
    window = cohort.window
    year = int(window.tau_min)
    edges = STRATA_EDGES if transfer is None else np.union1d(STRATA_EDGES, transfer.edges)
    score_edges = np.clip(radial.cdf(edges), 0., 1.)
    donor = transfer is not None
    rows, strata, sampled = [], [], {name: [] for name in variants}
    for ring, (a, b) in enumerate(zip(score_edges[:-1], score_edges[1:], strict=True)):
        if b <= a:
            continue
        mid = (edges[ring] + edges[ring+1])/2.
        k = np.searchsorted(STRATA_EDGES, mid, side='right') - 1
        allocation = DRAWS_PER_BAND[k]*(edges[ring+1]-edges[ring])/np.diff(STRATA_EDGES)[k]
        count = max(12, round(n*allocation))
        rng = np.random.default_rng(np.random.SeedSequence([seed, qdf_key, year, ring]))
        q = np.clip(rng.uniform(a, b, count), np.finfo(float).eps, 1.-np.finfo(float).eps)
        radius = radial.ppf(q)
        take = transfer.take[transfer.ring(mid)] if donor else 0.
        w = np.full(count, window.unrestricted_formed_mass*(b-a)*(1.-take)/count)
        age = rng.uniform(window.tau_min, window.tau_max, count)
        phi = rng.uniform(-np.pi, np.pi, count)
        gaussian, uniform = rng.standard_normal(count), rng.random(count)
        for name, marginal in variants.items():
            z, retention = sample_chemistry(marginal, q, radius, gaussian, uniform, mh_bounds)
            sampled[name].append(z)
            if name == 'baseline':
                w *= retention
        data = np.full((count, 22), np.nan)
        data[:, [0, 1, 3, 4, 9]] = np.column_stack((np.full(count, cohort.code), age, w, radius/RO_KPC, phi))
        rows.append(data)
        strata.append(np.full(count, (year*100)+ring, dtype=int))
    rows, strata = np.concatenate(rows), np.concatenate(strata)
    expected = window.unrestricted_formed_mass * (1.-transfer.eta if donor else 1.)
    if isinstance(variants['baseline'], YoungDiskMetallicity):
        expected *= variants['baseline'].probability_between(*mh_bounds)
        # The smooth young-disk acceptance is integrated by quadrature above.
        # Only its within-stratum shape is estimated from the radial draws.
        np.testing.assert_allclose(rows[:, 3].sum(), expected, rtol=.003)
        rows[:, 3] *= expected/rows[:, 3].sum()
    np.testing.assert_allclose(rows[:, 3].sum(), expected, rtol=1e-12)
    return rows, strata, {name: np.concatenate(value) for name, value in sampled.items()}


def run(args):
    import agama

    start = perf_counter()
    galaxy = MilkyWay()
    mh_bounds = np.log10(np.asarray(galaxy.Z)/SOLAR_Z)
    if mh_bounds[0] > -1. or mh_bounds[1] < .5:
        raise ValueError('Use the full support of the Imig MDFs for this comparison')
    cells = load_imig(args.imig)
    jacobian, geom_check = mass_geometry(cells)
    low_factors = jacobian*inner_disk_mass_factors(cells)
    radial_edges = controls.milky_way_birth_radius_edges_kpc
    _, bg, boundaries, potentials = pieces(True, True, True, MILD, None)
    _, _, static_boundaries, static_potentials = pieces(False, False, False, None, None)
    diagnostics = {'mass_geometry': geom_check, 'seed': args.seed, 'df_seed': args.df_seed,
                   'tracers_per_year': args.n, 'static': args.static, 'epochs': {},
                   'force_model': {'evolving': MILD, 'bar': controls.milky_way_bar_parameters,
                                   'spiral': controls.milky_way_spiral_parameters},
                   'qdf': {'low_factor': 2.6, 'old_slope': -.10, 'high_factor': 1.75}}
    groups = {}
    for k, sequence, epoch, params in _disk_parameters(overrides(2.6, -.10, 1.75)):
        alpha = sequence.split('_')[0].upper()
        if args.alpha and args.alpha.upper() != alpha:
            continue
        is_high = alpha == 'HIGH'
        cohorts = [c for c in galaxy._birth_cohorts if c.code == is_high and epoch[0] <= c.window.tau_min < epoch[1]]
        if not cohorts:
            continue
        base_fractions = np.asarray(controls.milky_way_birth_radial_fractions[sequence][epoch], dtype=float)
        backend = Snapshot(float(np.mean(epoch)))
        f_error = backend.check_forces(bg)
        pot, length, speed, _ = backend.model
        df = _qdf_distribution_function(agama, pot, length, speed, RO_KPC, params)
        trial_tail = is_high and epoch == TAIL_EPOCH
        branches = ('nominal', 'tail') if trial_tail else ('nominal',)
        for branch in branches:
            fractions = base_fractions.copy()
            if branch == 'tail':
                fractions[1:3] *= 1.-TAIL_MASS/fractions[1:3].sum()
                fractions[3:5] += TAIL_MASS/2.
                np.testing.assert_allclose(fractions.sum(), base_fractions.sum(), atol=1e-12, rtol=0.)
            target = DiskBirthRadialProfile(radial_edges, fractions, params['hr'], r_min=_DISK_R_MIN, r_max=25.)
            weight, profile, fit = _fit_guiding_radius_weights(
                agama, pot, df, length, target, _derived_seed(args.df_seed, 100_000+k*10_000), sequence=sequence)
            radial = _DonorRadialCDF(target, profile) if k == _DONOR_KEY else profile
            base = (YoungDiskMetallicity(profile.edges, profile.probabilities) if epoch == (0, 1)
                    else _copula_for_radial_cdf(sequence, epoch, radial)[0])
            marginals = {'baseline': base}
            record = dict(fractions=fractions, actual=np.diff(radial.cdf(radial_edges)), fit=fit,
                          force_error=f_error, hr=params['hr'], sr=params['sr'], sz=params['sz'], variants={})
            if is_high:
                weak, _ = match_slope(base, radial, HIGH_GRADIENT_SCALE*TARGET_GRADIENTS[epoch])
                marginals['weak'] = weak
            elif epoch != (0, 1):
                candidate = recalc_low_mdf(cells, low_factors, epoch, base.rho)
                marginals['geometry'] = candidate
                marginals['geometry_refit'], _ = match_slope(candidate, radial, TARGET_GRADIENTS[epoch])
            for name, marginal in marginals.items():
                if not isinstance(marginal, YoungDiskMetallicity):
                    record['variants'][name] = dict(rho=marginal.rho, slope=slope_function(marginal, radial)(marginal.rho),
                                                    mean=float(marginal.probabilities @ marginal.bins.mean(axis=1)),
                                                    bins=marginal.bins, probabilities=marginal.probabilities)
            transfer = None
            if k == _DONOR_KEY and galaxy.bulge.formed_mass:
                bulge = _get_bulge_table(galaxy, MWPotential2014, (RO_KPC, ORBIT_UNITS[1], 25., 10., (48, 48), 10,
                                                                  controls.milky_way_bulge_parameters))
                transfer = _BulgeTransfer(radial, bulge, galaxy.bulge_transfer_fraction, radial_edges)
                parent_annular = np.diff(transfer.parent_q)
                np.testing.assert_allclose(parent_annular*transfer.take, np.diff(transfer.bulge_q)*transfer.eta,
                                           atol=2e-12, rtol=0.)
                record['transfer'] = dict(edges=transfer.edges, eta=transfer.eta, take=transfer.take,
                                          parent=parent_annular, tracer=np.diff(transfer.bulge_q))
                record['donor'] = {name: {key: compare_selection(marginal, transfer, bounds) for key, bounds in
                                          (('full', mh_bounds), ('metal_poor', (-.75, -.35)), ('metal_rich', (-.2, .2)))}
                                   for name, marginal in marginals.items()}
            results = [cohort_draws(c, marginals, radial, transfer if len(c.output_windows) == 2 else None,
                                    seed=args.seed, qdf_key=k, n=args.n, mh_bounds=mh_bounds) for c in cohorts]
            rows, strata = (np.concatenate(values) for values in zip(*(d[:2] for d in results), strict=True))
            chemistry = {name: np.concatenate([d[2][name] for d in results]) for name in marginals}
            if alpha == 'LOW' and epoch == (0, 1):
                chemistry.update(geometry=chemistry['baseline'], geometry_refit=chemistry['baseline'])
            checkpoint = args.output/f'epoch-{alpha.lower()}-{k}-{branch}.npz'
            sampler = _DiskPhaseSpaceSampler(backend, df, params, target.support, 10., weight,
                                             _derived_seed(args.df_seed, k*10_000))
            phase = sampler.sample(rows[:, 4]*RO_KPC, rng=np.random.default_rng(args.seed+997*(k+1)))
            rows[:, [7, 5, 6, 8]] = phase/ORBIT_UNITS[[3, 1, 2, 4]]
            rows[:, 10:16] = replay(rows[:, 4:10], rows[:, 1], boundaries, potentials)
            if args.static and branch == 'nominal':
                rows[:, 16:22] = replay(rows[:, 4:10], rows[:, 1], static_boundaries, static_potentials)
            rows[:, 2] = chemistry['baseline']
            np.savez_compressed(checkpoint, rows=rows, strata=strata, **chemistry)
            groups.setdefault((alpha, branch), []).append((rows, strata, chemistry))
            diagnostics['epochs'][f'{alpha} {epoch} {branch}'] = record
            print(alpha, epoch, branch, len(rows), f"CDF error {fit['max_cdf_error']:.3f}, {perf_counter()-start:.1f} s", flush=True)
    for (alpha, branch), chunks in groups.items():
        rows, strata = (np.concatenate(values) for values in zip(*(d[:2] for d in chunks), strict=True))
        chemistry = {name: np.concatenate([d[2][name] for d in chunks]) for name in chunks[0][2]}
        np.savez_compressed(args.output/f'{alpha.lower()}_{branch}.npz', rows=rows, strata=strata, **chemistry)
    suffix = f'_{args.alpha}' if args.alpha else ''
    (args.output/f'settings{suffix}.json').write_text(json.dumps(diagnostics, indent=2, default=encode, allow_nan=False)+'\n')


def resampled_mdf(cells, mask, observation, rows, ensemble, chemistry, scatter):
    """Score resampled model tracers with fixed reference and selection."""
    c = cells[mask]
    ages = np.column_stack((c['MIN_AGE'], c['MAX_AGE']))
    chem_idx = np.searchsorted(CHEM_EDGES, c['M_H'], side='right')
    probs = chemistry[:, chem_idx]*mark(rows[:, 1], ages, scatter)
    membership = probs @ np.eye(len(CHEM_EDGES)+1)[chem_idx]
    annuli = annulus_masks(rows)
    solar = annuli[:, 2]
    wide = annuli.any(axis=1)
    h_solar = normalize((ensemble*solar) @ membership)
    h_wide = normalize((ensemble*wide) @ membership)
    ref_wide = np.average(observation['mdf'], axis=0, weights=observation['annulus_mass'])
    tv = np.stack((.5*np.abs(h_solar-observation['mdf'][2]).sum(axis=1),
                   .5*np.abs(h_wide-ref_wide).sum(axis=1)))
    radial = (ensemble*membership.sum(axis=1)) @ annuli
    return tv, normalize(radial)[:, 2]


def split_weights(w, strata):
    """Independent interleaved half-catalogues, with each stratum's mass restored."""
    _, first, group = np.unique(strata, return_index=True, return_inverse=True)
    halves = np.arange(len(strata)) - first[group]
    totals = np.bincount(group, weights=w)
    result = []
    for parity in (0, 1):
        h = w*(halves % 2 == parity)
        found = np.bincount(group, weights=h, minlength=len(totals))
        if np.any((totals > 0.) & (found == 0.)):
            raise ValueError('Every positive-mass stratum must be present in both halves')
        factors = np.divide(totals, found, where=found > 0., out=np.zeros_like(totals))
        result.append(h*factors[group])
    return np.array(result)


def annual_birth_checks(rows, z):
    """Selected formed mass and the birth-metallicity tail, before orbit selection."""
    result = {}
    for year in np.unique(rows[:, 1].astype(int)):
        use = rows[:, 1].astype(int) == year
        w, metallicity = rows[use, 3], z[use]
        result[str(year)] = dict(formed_mass=float(w.sum()),
                                 mean_mh=float(np.average(np.log10(metallicity/SOLAR_Z), weights=w)),
                                 fraction_z_above_003=float(w[metallicity > .03].sum()/w.sum()))
    return result


def nearby_high_alpha(rows, z):
    """Exploratory Gaia-subgiant comparison, without applying an [M/H]–[Fe/H] conversion.

    Sun et al. 2026 use an angular-momentum and an age/metallicity selection
    in addition to the approximate spatial footprint. No Gaia selection
    likelihood is fitted here. The absolute [Fe/H] peaks are not direct targets.
    """
    r, vphi, height = rows[:, [10, 12, 13]].T
    mh = np.log10(z/SOLAR_Z)
    mask = (r >= 6.5) & (r < 9.5) & (np.abs(height) < 1.5) & (mh > -1.)
    lz = r*vphi
    summary = {}
    for name, use in (('spatial_only', mask), ('spatial_and_lz_below_1500', mask & (lz < 1500.))):
        bands = {}
        for lo, hi in ((10., 11.2), (11.8, 13.)):
            test = use & (rows[:, 1] >= lo) & (rows[:, 1] < hi)
            w = rows[test, 3]
            m = mh[test]
            bands[f'{lo:g}–{hi:g}'] = (None if not len(w) else
                dict(mean_mh=float(np.average(m, weights=w)), n_eff=float(w.sum()**2/(w @ w)),
                     formed_mass=float(w.sum())))
        summary[name] = bands
    return summary


def low_gradient_probe(rows, reference, settings, cells):
    """On saved 5–9 Gyr orbits, try two-thirds of the original gradient prior."""
    import agama

    jacobian, _ = mass_geometry(cells)
    factors = jacobian*inner_disk_mass_factors(cells)
    sequence = 'low_alpha_disk'
    galaxy = MilkyWay()
    radial_edges = controls.milky_way_birth_radius_edges_kpc
    mh_bounds = np.log10(np.asarray(galaxy.Z)/SOLAR_Z)
    revised = reference.copy()
    details = {}
    qdf = overrides(**settings['qdf'])
    for k, seq, epoch, params in _disk_parameters(qdf):
        if seq != sequence or epoch not in ((5, 7), (7, 9)):
            continue
        mask = (rows[:, 1] >= epoch[0]) & (rows[:, 1] < epoch[1])
        backend = Snapshot(float(np.mean(epoch)))
        pot, length, speed, _ = backend.model
        df = _qdf_distribution_function(agama, pot, length, speed, RO_KPC, params)
        target = DiskBirthRadialProfile(radial_edges, controls.milky_way_birth_radial_fractions[seq][epoch],
                                        params['hr'], r_min=_DISK_R_MIN, r_max=25.)
        _, profile, _ = _fit_guiding_radius_weights(
            agama, pot, df, length, target, _derived_seed(settings['df_seed'], 100_000+k*10_000), sequence=seq)
        saved = settings["epochs"][f"LOW {epoch} nominal"]["variants"]["baseline"]
        base = MetallicityMarginal(saved["bins"], saved["probabilities"], saved["rho"])
        corrected = recalc_low_mdf(cells, factors, epoch, base.rho)
        trial, slope = match_slope(corrected, profile, (2./3.)*TARGET_GRADIENTS[epoch])
        cohorts = (c for c in galaxy._birth_cohorts if c.code == 0 and epoch[0] <= c.window.tau_min < epoch[1])
        births = [cohort_draws(c, {'baseline': base, 'probe': trial}, profile, None, seed=settings['seed'],
                               qdf_key=k, n=settings['tracers_per_year'], mh_bounds=mh_bounds) for c in cohorts]
        redrawn = np.concatenate([r for r, _, _ in births])
        cols = [0, 1, 3, 4, 9]
        np.testing.assert_array_equal(redrawn[:, cols], rows[mask][:, cols])
        np.testing.assert_array_equal(np.concatenate([z['baseline'] for _, _, z in births]), rows[mask, 2])
        revised[mask] = np.concatenate([z['probe'] for _, _, z in births])
        details[str(epoch)] = dict(rho=trial.rho, slope=slope)
    return revised, details


def analyse(args):
    table = load_imig(args.imig)
    alphas = (args.alpha,) if args.alpha else ('low', 'high')
    joint = args.output/'settings.json'
    settings_by_alpha = {alpha: json.loads((joint if joint.exists() else args.output/f'settings_{alpha}.json').read_text())
                         for alpha in alphas}
    result = dict(radial_edges=RADII, m_h_edges=CHEM_EDGES, settings=settings_by_alpha, sequences={})
    for name_key, settings in settings_by_alpha.items():
        alpha = name_key.upper()
        cells = table[table['ALPHA_M'] == alpha]
        density, height = obs_annuli(cells)
        windows = BANDS[alpha] if alpha == 'LOW' else ((3.16, 7.94), *BANDS['HIGH'])
        ages = {f'{lo:g}–{hi:g}': (lo, hi) for lo, hi in windows}
        masks = {label: age_and_chemistry_cells(cells, interval, False) for label, interval in ages.items()}
        if alpha == 'HIGH':
            label = '7.94–12.59 common chemistry'
            ages[label] = (7.94, 12.59)
            masks[label] = age_and_chemistry_cells(cells, ages[label], True) & (cells['MIN_M_H'] >= -.700001)
        else:
            label = '2.51–5.01 without richest bin'
            ages[label] = (2.51, 5.01)
            masks[label] = masks['2.51–5.01'] & (cells['MAX_M_H'] <= .400001)
        obs = {label: species(cells, mask, density, height) for label, mask in masks.items()}
        final = result['sequences'][alpha] = dict(observation=obs, variants={})
        with np.load(args.output/f'{alpha.lower()}_nominal.npz') as data:
            rows, strata = data['rows'], data['strata']
            tags = {name: data[name] for name in data.files if name not in ('rows', 'strata')}
        if args.probe_low and alpha == 'LOW':
            tags['geometry_probe'], final['low_gradient_probe'] = low_gradient_probe(
                rows, tags['geometry_refit'], settings, table)
        samples = {name: (rows, strata, z) for name, z in tags.items()}
        if alpha == 'HIGH':
            with np.load(args.output/'high_tail.npz') as data:
                replace = (rows[:, 1] >= TAIL_EPOCH[0]) & (rows[:, 1] < TAIL_EPOCH[1])
                keep = ~replace
                tail = np.concatenate((rows[keep], data['rows']))
                tail_strata = np.r_[strata[keep], data['strata']]
                np.testing.assert_allclose(tail[:, 3].sum(), rows[:, 3].sum(), rtol=1e-12)
                for name, z in tags.items():
                    samples['tail_'+name] = (tail, tail_strata, np.r_[z[keep], data[name]])
        if settings['static']:
            static = rows.copy()
            static[:, 10:16] = rows[:, 16:22]
            samples['static_baseline'] = (static, strata, tags['baseline'])
        mc = {}
        final['annual_birth'] = {name: annual_birth_checks(phase, z)
                                 for name, (phase, _, z) in samples.items() if name != 'static_baseline'}
        if alpha == 'HIGH':
            final['gaia_footprint_sanity_check'] = {name: nearby_high_alpha(phase, z)
                                                     for name, (phase, _, z) in samples.items()}
        for name, (phase, group, z) in samples.items():
            w = phase[:, 3]
            ensemble = np.r_[w[None, :], w*bootstrap_factors(w, group, 150, seed=62492)]
            mdf_ensemble = np.r_[ensemble, split_weights(w, group)]
            memberships = np.searchsorted(CHEM_EDGES, np.log10(z/SOLAR_Z), side='right')
            onehot = np.eye(len(CHEM_EDGES)+1)[memberships]
            final['variants'][name] = {}
            for scatter in (0., .15):
                key = str(scatter)
                metrics = payload(cells, masks, ages, obs, phase, ensemble, onehot, scatter)
                for label, metric in metrics.items():
                    resampled_tv, resampled_solar = resampled_mdf(
                        cells, masks[label], obs[label], phase, mdf_ensemble, onehot, scatter)
                    metric['half_catalogue_mdf_tv'] = resampled_tv[:, -2:]
                    metric['half_catalogue_solar_radial_share'] = resampled_solar[-2:]
                    tv, solar = resampled_tv[:, :-2], resampled_solar[:-2]
                    metric['aperture_mdf_tv'] = tv[1, 0]
                    metric['aperture_mdf_tv_mc95'] = np.percentile(tv[1, 1:], [2.5, 97.5])
                    metric['solar_mdf_tv_mc95'] = np.percentile(tv[0, 1:], [2.5, 97.5])
                    if name == 'baseline':
                        mc[key, label] = (tv, solar)
                    elif name in (*tags.keys(), 'static_baseline'):
                        base_tv, base_solar = mc[key, label]
                        metric['paired_aperture_mdf_tv_change_mc95'] = np.percentile(tv[1, 1:]-base_tv[1, 1:], [2.5, 97.5])
                        metric['paired_solar_mdf_tv_change_mc95'] = np.percentile(tv[0, 1:]-base_tv[0, 1:], [2.5, 97.5])
                        metric['paired_solar_radial_share_change_mc95'] = np.percentile(solar[1:]-base_solar[1:], [2.5, 97.5])
                final['variants'][name][key] = metrics
    (args.output/'comparison.json').write_text(json.dumps(result, default=encode, allow_nan=False, indent=2)+'\n')
    if args.figure is not None:
        plot(result, args.figure)


def plot(report, path):
    import matplotlib.pyplot as plt

    low_older = 'geometry_probe' if 'geometry_probe' in report['sequences']['LOW']['variants'] else 'geometry_refit'
    fig, axes = plt.subplots(3, 2, figsize=(9., 8.6), layout='constrained')
    mid = (RADII[:-1] + RADII[1:])/2.
    x = (CHEM_EDGES[:-1] + CHEM_EDGES[1:])/2.
    names = dict(observation='Imig present-day fit', baseline='Candidate baseline',
                 geometry_refit='Reweighted MDF and refitted gradient', geometry_probe='Reweighted MDF and shallower gradient',
                 weak='Shallower high-$\\alpha$ gradient', tail_weak='Shallower gradient + 9-11 Gyr tail')
    colors = dict(observation='black', baseline='#7b526d', geometry_refit='#1c788a', geometry_probe='#1c788a',
                  weak='#1c788a', tail_weak='#ce7424')
    for r, (alpha, label, variants) in enumerate((('LOW', '2.51–5.01', ('geometry_refit',)),
                                                  ('LOW', '5.01–7.94', (low_older,)),
                                                  ('HIGH', '7.94–12.59', ('weak', 'tail_weak')))):
        data = report['sequences'][alpha]
        for variant in ('observation', 'baseline', *variants):
            observed = variant == 'observation'
            values = data['observation'][label] if observed else data['variants'][variant]['0.0'][label]
            opt = dict(color=colors[variant], label=names[variant], lw=1.55, ls='--' if observed else '-')
            axes[r, 0].step(x, np.asarray(values['mdf'])[2, 1:-1], where='mid', **opt)
            axes[r, 1].plot(mid, 100.*np.asarray(values['radial']), marker='o', ms=3, **opt)
            if not observed:
                a, b = values['solar_radial_mc95']
                axes[r, 1].vlines(8., 100*a, 100*b, color=colors[variant], lw=1., alpha=.6)
        age_label = label.replace('–', '-')
        axes[r, 0].set(title=f'{alpha.title()} $\\alpha$, {age_label} Gyr (7-9 kpc)', xlabel='[M/H] (dex)',
                       ylabel='Fraction per 0.1 dex', xlim=(-1.05, .55))
        axes[r, 1].set(title='Present-day radial profile', xlabel='$R$ (kpc)', ylabel='Fraction of 3-13 kpc mass (%)', xticks=mid)
        axes[r, 0].legend(frameon=False, fontsize=8, loc='upper right' if alpha == 'HIGH' else 'upper left')
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={'CreationDate': None, 'ModDate': None})

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--imig', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--alpha', choices=('low', 'high'), help='Run or analyse just one disk sequence')
    parser.add_argument('--n', type=int, default=1100)
    parser.add_argument('--seed', type=int, default=829191)
    parser.add_argument('--df-seed', type=int, default=591115)
    parser.add_argument('--static', action='store_true', help='Also integrate the same nominal rows in a static axisymmetric potential')
    parser.add_argument('--analyse-only', action='store_true')
    parser.add_argument('--probe-low', action='store_true', help='Also test a weaker low-alpha gradient at 5–9 Gyr')
    parser.add_argument('--figure', type=Path)
    args = parser.parse_args()
    if min(args.n, args.seed, args.df_seed) < 1:
        parser.error('Sample count and seeds must be positive')
    if args.alpha and args.figure:
        parser.error('Use both sequences to plot the summary figure')
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.analyse_only:
        run(args)
    if args.analyse_only or args.figure is not None:
        analyse(args)


if __name__ == '__main__':
    main()
