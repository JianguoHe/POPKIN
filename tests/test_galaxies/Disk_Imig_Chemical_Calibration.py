"""Reconstruct Imig MDFs with linear density amplitudes and annular volumes.

Use one immutable release and the paired stellar-orbit replay to calibrate
birth gradients. Absolute SFH normalization is audited separately. The export
is explicit so a diagnostic run cannot change the stellar-synthesis defaults.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from galpy.potential import MWPotential2014
from scipy.optimize import brentq
from scipy.special import ndtri

from Disk_Birth_Chemistry import RHO_LIMIT, TARGET_GRADIENTS, age_fractions, inner_disk_mass_factors
from Disk_Candidate_Calibration import TAIL_EPOCH, TAIL_MASS, match_slope, slope_function
from Disk_Historical_Birth_Calibration import Snapshot
from Disk_Imig_Global_Calibration import (
    CHEM_EDGES, RADII, age_and_chemistry_cells, annulus_masks, chemical_cell_indices,
    encode, normalize, payload, species,
)
from Disk_Imig_MDF_Sensitivity import chemistry_probabilities, column, summarize
from Disk_Paired_Observation import bootstrap_factors
from Disk_Velocity_Calibration import HEIGHT_LIMIT, RO_KPC, SOLAR_Z, VO_KMS, load_imig, overrides
from Imig_Disk_SFH import native_bin_fractions
from popkin.config import controls_default as controls
from popkin.galaxies.MW.agama_sampling import (
    _agama_potential, _derived_seed, _fit_guiding_radius_weights, _qdf_distribution_function,
)
from popkin.galaxies.MW.birth_chemistry import MetallicityMarginal
from popkin.galaxies.MW.birth_radial import DiskBirthRadialProfile
from popkin.galaxies.MW.birth_sampling import _DISK_R_MIN, _disk_parameters

CHECK_AGES = {'LOW': ((1., 2.51), (2.51, 5.01), (5.01, 7.94)),
              'HIGH': ((3.16, 7.94), (7.94, 10.), (10., 12.59), (7.94, 12.59))}
CALIBRATION_RINGS = (0, 1, 3)
HOLDOUT_RINGS = (2, 4)
SLOPE_SCALES = np.array([.15, .25, .4, .5, .6, 2./3., .75, .85, 1., 1.15])


def density_weights(cells):
    """Undo the release's two log conversions; retain relative normalizations.

    SMD_0 as *computed in the release* is N_obs times the isochrone factor
    times the one-sided solar column of PARAMS_MAX (in kpc), divided by 1e6.
    Use that identity only to recover N_obs times the isochrone factor. The
    release's NU_0 is log10(exp(log10(1 / V_eff))), not 1 / V_eff. Both uses are
    checked by reconstructing the old published mass before doing either fix.
    """
    z = np.linspace(1e-5, 10., 100)
    hz = cells['PARAMS_MAX'][:, 2, None]
    count_mass = cells['SMD_0']*1.e6/np.trapezoid(np.exp(-z/hz), z, axis=1)
    log_inverse_volume = np.log(10.)*cells['NU_0']
    radius = np.linspace(1.e-5, 30., 1000)
    line = np.trapezoid(column(cells, radius, 10.), radius, axis=1)
    ratio = count_mass*log_inverse_volume*line/10.**cells['LOG_STELLAR_MASS']
    np.testing.assert_allclose(ratio, 1., rtol=.02)
    # A common survey-volume scale would cancel from both the birth MDF and
    # the matched present-day MDF. Do not use these amplitudes as physical units.
    amplitude = count_mass*10.**log_inverse_volume
    amplitude /= np.median(amplitude)
    return amplitude, dict(n=len(cells), reconstruction_median=np.median(abs(ratio-1.)),
                           reconstruction_max=np.max(abs(ratio-1.)))


def spatial_integrals(cells, amplitude, cap, lo, hi, height, n):
    r = np.linspace(lo, hi, n)
    r_fit = np.where(cap[:, None], np.maximum(r, 2.5), r)
    r0 = 8.122
    hz0, flare = cells['PARAMS_MED'][:, [2, 4]].T[..., None]
    h = hz0 + flare*(r_fit-r0)
    rho = amplitude[:, None]*column(cells, r_fit, height)*(2.*np.pi*r)
    y = height/h
    mean_height = h*(1.+y*np.exp(-y)/np.expm1(-y))
    return (np.trapezoid(rho, r, axis=-1), np.trapezoid(rho*mean_height, r, axis=-1))


def as_marginal(cells, weights, rho=0.):
    bins, idx = np.unique(np.column_stack((cells['MIN_M_H'], cells['MAX_M_H'])), axis=0, return_inverse=True)
    mass = np.bincount(idx, weights=weights)
    p = mass > 0.
    return MetallicityMarginal(bins[p], mass[p], rho)


def qdf_profile(agama, key, sequence, epoch, params, *, historic, seed, use_tail=False):
    if historic:
        pot, length, speed, _ = Snapshot(float(np.mean(epoch))).model
    else:
        pot, length, speed = _agama_potential(agama, MWPotential2014, RO_KPC, VO_KMS)
    df = _qdf_distribution_function(agama, pot, length, speed, RO_KPC, params)
    fractions = np.array(controls.milky_way_birth_radial_fractions[sequence][epoch], dtype=float)
    if use_tail:
        fractions[1:3] *= 1.-TAIL_MASS/fractions[1:3].sum()
        fractions[3:5] += TAIL_MASS/2.
    target = DiskBirthRadialProfile(controls.milky_way_birth_radius_edges_kpc, fractions,
                                    params['hr'], r_min=_DISK_R_MIN, r_max=25.)
    _, radial, _ = _fit_guiding_radius_weights(
        agama, pot, df, length, target, _derived_seed(seed, 100_000+key*10_000), sequence=sequence)
    return radial


def ring_tv(marginal, rank, radial_mass, observed):
    p = chemistry_probabilities(marginal, rank)
    h = radial_mass.T @ p
    keep = observed['mdf'] > 0.
    return .5*np.abs(normalize(h*keep)-observed['mdf']).sum(axis=1)


def choose_gradient(marginal, radial, rank, radial_mass, observed, prior, tracer_support):
    slope = slope_function(marginal, radial)
    min_slope = slope(-RHO_LIMIT)
    solutions = []
    for scale in SLOPE_SCALES:
        target = scale*prior
        rho = -RHO_LIMIT if target <= min_slope else brentq(lambda r: slope(r)-target, -RHO_LIMIT, 0.)
        trial = MetallicityMarginal(marginal.bins, marginal.probabilities, rho)
        solutions.append((trial, slope(rho)))
    tv = np.array([ring_tv(p, rank, radial_mass, observed) for p, _ in solutions])
    rings = [i for i in CALIBRATION_RINGS if observed['annulus_mass'][i] > 0. and tracer_support[i] >= 18.]
    holdout = [i for i in HOLDOUT_RINGS if observed['annulus_mass'][i] > 0. and tracer_support[i] >= 18.]
    scores = np.full(len(solutions), np.nan)
    # Keep the search close to the spectroscopically motivated prior when the
    # sample is too sparse to resolve the difference. Never fit held-out rings.
    if len(rings) >= 2:
        ring_weight = np.sqrt(observed['annulus_mass'][rings])
        scores = np.average(tv[:, rings], axis=1, weights=ring_weight)+.08*(SLOPE_SCALES-1.)**2
        j = int(np.argmin(scores))
    else:
        j = int(np.flatnonzero(SLOPE_SCALES == 1.)[0])
    adopted, achieved = solutions[j]
    result = dict(prior=prior, scale=SLOPE_SCALES[j], replay_rho=adopted.rho, replay_slope=achieved,
                  training_rings=rings, holdout_rings=holdout, effective_tracers=tracer_support,
                  scales=SLOPE_SCALES, ring_tv=tv, train_scores=[float(x) if np.isfinite(x) else None for x in scores])
    return float(SLOPE_SCALES[j]*prior), result


def make_comparison(cells, obs_density, heights, variants, alpha):
    windows = {f'{lo:g}–{hi:g}': (lo, hi) for lo, hi in CHECK_AGES[alpha]}
    result = {}
    for scatter in (0., .1):
        masks = {name: age_and_chemistry_cells(cells, age, False) for name, age in windows.items()}
        obs = {name: species(cells, keep, obs_density, heights) for name, keep in masks.items()}
        result[str(scatter)] = dict(observation=obs, variants={})
        for name, (phase, groups, p) in variants.items():
            w = phase[:, 3]
            ensemble = np.vstack((w, w*bootstrap_factors(w, groups, 200)))
            result[str(scatter)]['variants'][name] = payload(cells, masks, windows, obs, phase, ensemble, p, scatter)
    return result


def run(args):
    import agama

    table = load_imig(args.imig)
    amplitude, audit = density_weights(table)
    capped = inner_disk_mass_factors(table) != 1.
    raw, _ = spatial_integrals(table, amplitude, np.zeros(len(table), dtype=bool), 0., 30., 10., 6001)
    mass, _ = spatial_integrals(table, amplitude, capped, 0., 30., 10., 6001)
    restricted, _ = spatial_integrals(table, amplitude, capped, 0., 20., 10., 4001)
    radii = np.array([8.122]); local = amplitude*column(table,radii,10.)[:,0]
    fit_mass, fit_height = map(np.array, zip(*[spatial_integrals(table, amplitude, capped, lo, hi, HEIGHT_LIMIT, 401)
                                               for lo, hi in zip(RADII[:-1], RADII[1:], strict=True)], strict=True))
    age_part = native_bin_fractions(table['MIN_AGE'],table['MAX_AGE'],np.arange(14))
    # M_sun / pc^2 divided by modeled mass per kpc^2, expressed as an effective area.
    now = mass*table['AGED_MASS_FRACTION']
    effective_area = now.sum()/(local@table['AGED_MASS_FRACTION'])
    report = dict(audit=audit, present_effective_area_kpc2=effective_area,
                  fitted_cohorts_surviving_mass_at_local_33p4=33.4e6*effective_area,
                  trial_sfh={}, windows={}, present={}, radial_edges=RADII)
    generated = {}
    for alpha in ('LOW','HIGH'):
        mask = table['ALPHA_M'] == alpha
        cells = table[mask]
        # Publish normalized SFH diagnostics only; no implied absolute rates.
        report['trial_sfh'][alpha] = dict(formed_mass_fraction=normalize(mass[mask] @ age_part[mask]),
                                         present_mass_share=now[mask].sum()/now.sum(),
                                         local_surviving_surface_mass_share=(local[mask]@table['AGED_MASS_FRACTION'][mask])/
                                                                            (local@table['AGED_MASS_FRACTION']))
        key_name = alpha.lower()
        settings = json.loads((args.replay/f'settings_{key_name}.json').read_text())
        with np.load(args.replay/f'{key_name}_nominal.npz') as f:
            rows, strata = f['rows'], f['strata']
        static = rows.copy(); static[:,10:16] = rows[:,16:22]
        p0 = np.eye(len(CHEM_EDGES)+1)[np.searchsorted(CHEM_EDGES, np.log10(rows[:,2]/SOLAR_Z), side='right')]
        chemistry = {name:p0.copy() for name in ('baseline','same_prior','calibrated','no_cap')}
        params = overrides(**settings['qdf'])
        tail_replay = None
        for (key, seq, epoch, historical), (_, _, _, default) in zip(_disk_parameters(params), _disk_parameters(None), strict=True):
            if seq.split('_')[0].upper() != alpha or epoch == (0,1):
                continue
            baseline = settings['epochs'][f'{alpha} {epoch} nominal']['variants']['baseline']
            base = MetallicityMarginal(baseline['bins'], baseline['probabilities'], baseline['rho'])
            ages = age_fractions(cells, epoch)[:,0]
            mdf = as_marginal(cells, mass[mask]*ages)
            mdf_uncapped = as_marginal(cells, raw[mask]*ages)
            radial = qdf_profile(agama, key, seq, epoch, historical, historic=True, seed=settings['df_seed'])
            active = (rows[:,1] >= epoch[0]) & (rows[:,1] < epoch[1])
            trials=rows[active]; q=np.clip(radial.cdf(trials[:,4]*RO_KPC),np.finfo(float).eps,1.-np.finfo(float).eps)
            rank=ndtri(q)
            radial_mass=annulus_masks(trials)*trials[:,3,None]
            support=np.divide(radial_mass.sum(axis=0)**2, (radial_mass**2).sum(axis=0),
                              where=(radial_mass > 0.).any(axis=0), out=np.zeros(len(RADII)-1))
            ref=species(cells, ages > 0., fit_mass[:,mask]*ages, fit_height[:,mask]*ages)
            literature=TARGET_GRADIENTS[epoch]
            prior=literature*(.5 if alpha == 'HIGH' else (2./3. if 5 <= epoch[0] < 9 else 1.))
            target, fit=choose_gradient(mdf,radial,rank,radial_mass,ref,prior,support)
            candidate = match_slope(mdf, radial, target)[0]
            no_cap = match_slope(mdf_uncapped, radial, target)[0]
            for name, model in (('baseline',base),('same_prior', match_slope(mdf,radial,literature)[0]),
                                ('calibrated', candidate), ('no_cap', no_cap)):
                chemistry[name][active]=chemistry_probabilities(model,rank)
            # Use the same static reference and radial calibration as the actual birth backend.
            prod_radial = qdf_profile(agama,key,seq,epoch,default,historic=False,seed=582015)
            prod, actual = match_slope(mdf, prod_radial, target)
            label=f'{key_name} {epoch[0]:g}–{epoch[1]:g}'
            report['windows'][label]=dict(baseline=summarize(base), calibrated=summarize(prod),
                no_cap=summarize(mdf_uncapped), outer20=summarize(as_marginal(cells,restricted[mask]*ages)),
                literature_gradient=literature, target=target, realized=actual, rho=prod.rho, fit=fit)
            generated[(key_name, int(epoch[0]),int(epoch[1]))]=(prod,actual,target)
            if alpha == 'HIGH' and epoch == TAIL_EPOCH:
                tail_path = args.replay/'high_tail.npz'
                if tail_path.exists():
                    with np.load(tail_path) as f:
                        tail_rows, tail_strata = f['rows'], f['strata']
                    tail_radial = qdf_profile(agama, key, seq, epoch, historical, historic=True,
                                              seed=settings['df_seed'], use_tail=True)
                    q_tail = np.clip(tail_radial.cdf(tail_rows[:, 4]*RO_KPC), 1.e-15, 1.-1.e-15)
                    tail_p = chemistry_probabilities(match_slope(mdf, tail_radial, target)[0], ndtri(q_tail))
                    np.testing.assert_allclose(tail_rows[:, 3].sum(), rows[active, 3].sum(), rtol=1.e-12)
                    tail_replay = (np.concatenate((rows[~active], tail_rows)),
                                   np.concatenate((strata[~active], tail_strata)),
                                   tail_p, ~active)
            print(label, f'target={target:.4f}, rho={prod.rho:.4f}, mean={report["windows"][label]["calibrated"]["mean_mh"]:.3f}',flush=True)
        models = {name:(rows, strata, p) for name,p in chemistry.items()}
        models['static_calibrated'] = (static, strata, chemistry['calibrated'])
        if tail_replay is not None:
            phase, groups, p, common = tail_replay
            models['radial_tail'] = (phase, groups, np.concatenate((chemistry['calibrated'][common], p)))
        report['present'][alpha] = make_comparison(cells, fit_mass[:,mask], fit_height[:,mask], models, alpha)
    args.report.write_text(json.dumps(report, default=encode, allow_nan=False, indent=2)+'\n')
    if args.export is not None:
        export(args.export, generated)


def export(path, models):
    with (path/'Disk_Birth_Metallicity_Bins.csv').open('w',newline='') as handle:
        writer=csv.writer(handle,lineterminator='\n')
        writer.writerow(('alpha','tau_lo_gyr','tau_hi_gyr','MH_lo','MH_hi','probability'))
        for key,(mdf,_,_) in sorted(models.items()):
            writer.writerows((*key,f'{a:.2f}',f'{b:.2f}',f'{p:.10g}') for (a,b),p in zip(mdf.bins,mdf.probabilities,strict=True))
    chem=path/'Disk_Birth_Chemistry.csv'
    with chem.open(newline='') as handle:
        reader=csv.DictReader(handle)
        old=list(reader)
    with chem.open('w',newline='') as handle:
        cols=('alpha','tau_lo_gyr','tau_hi_gyr','mean_MH','sd_MH','target_slope_dex_per_kpc','rho',
              'realized_slope_dex_per_kpc','frac_Z_gt_evolution_max','sfr_input_birth_mass_Msun')
        writer=csv.DictWriter(handle,fieldnames=cols,lineterminator='\n')
        writer.writeheader()
        for row in old:
            key=(row['alpha'],int(row['tau_lo_gyr']),int(row['tau_hi_gyr']))
            row['sfr_input_birth_mass_Msun']=row.get('sfr_input_birth_mass_Msun',row.get('capped_birth_mass_Msun'))
            if key in models:
                p,actual,target=models[key]
                s=summarize(p)
                sd=np.sqrt(p.probabilities@((p.bins.mean(axis=1)-s['mean_mh'])**2+np.diff(p.bins,axis=1).ravel()**2/12.))
                row.update(mean_MH=f'{s["mean_mh"]:.8g}',sd_MH=f'{sd:.8g}',target_slope_dex_per_kpc=f'{target:.8g}',
                           rho=f'{p.rho:.8g}',realized_slope_dex_per_kpc=f'{actual:.8g}',
                           frac_Z_gt_evolution_max=f'{s["fraction_z_gt_0p03"]:.8g}')
            writer.writerow({k: row[k] for k in cols})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--imig',type=Path,required=True)
    p.add_argument('--replay',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--export',type=Path,help='Optional staging directory with the existing chemistry summary CSV')
    run(p.parse_args())


if __name__ == '__main__':
    main()
