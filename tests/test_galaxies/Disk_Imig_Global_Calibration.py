"""Compare broad Imig radial and chemical constraints before changing the disk model."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.special import ndtr, ndtri

from Disk_Imig_Height_Calibration import RADIAL_CHECK_EDGES, end_states, fitted_density, refine, splice
from Disk_Imig_Radial_Sensitivity import shifted_masses
from Disk_Paired_Observation import bootstrap_factors, neff
from Disk_Velocity_Calibration import HEIGHT_LIMIT, SOLAR_Z, age_probability, load_imig


BANDS = {'HIGH': ((3.16, 7.94), (7.94, 12.59), (12.59, 15.85)),
         'LOW': ((1., 2.51), (2.51, 5.01), (5.01, 7.94), (7.94, 12.59), (12.59, 15.85))}
CHEM_EDGES = np.arange(-12, 8, dtype=float)/10.
RADII = np.array(RADIAL_CHECK_EDGES)
AGE_SCATTERS = (0., .10, .15)
SOLAR_INDEX = 2


def combine_high(root, replay):
    """Assemble the paired catalogues used in the previous radial experiment."""
    if replay == 'partial_tight':
        stem = 'tight'
    else:
        stem = 'normal'
    def pair(folder, tag):
        return end_states([root/folder/f'{tag}_{name}.npz' for name in ('present_scaled', 'snapshot')])
    pilot = pair('stratified', 'high')
    independent = pair('true_age_alpha', stem)
    supplemental = pair('imig_height', stem)
    ages = pilot[0][0][:, 1]
    combined = splice([pilot, independent], [(ages < 7.) | (ages >= 9.), np.ones(len(independent[1]), bool)])
    pair, strata = refine(combined, supplemental, pool=True)[0]
    return pair[0 if replay == 'present_scaled' else 1], strata


def data(root, name):
    if name in ('snapshot', 'present_scaled', 'partial_tight'):
        return combine_high(root, name)
    path = {'growth': 'imig_radial/growth.npz', 'low': 'stratified/low_sr1_snapshot.npz',
            'low_sr': 'stratified/low_sr1.5_snapshot.npz'}[name]
    with np.load(root/path) as f:
        return f['rows'], f['strata']


def safe_share(numer, denom):
    return np.divide(numer, denom, out=np.zeros_like(numer, dtype=float), where=denom > 0.)


def normalize(a):
    return safe_share(a, a.sum(axis=-1, keepdims=True))


def chemical_cell_indices(cells):
    """Split native abundance cells using integer tenths, keeping exact edges."""
    bins = np.rint(cells['MIN_M_H']*10).astype(int) + 13
    if np.any((bins <= 0) | (bins >= len(CHEM_EDGES))):
        raise ValueError('Imig abundance bins are outside the diagnostic domain')
    np.testing.assert_allclose(CHEM_EDGES[bins], cells['MAX_M_H'], atol=1e-7, rtol=0.)
    return bins


def obs_annuli(cells, *, release_profile=False):
    """Mass and height moments of Imig's density fits in the same aperture."""
    density, moment = [], []
    for a, b in zip(RADII[:-1], RADII[1:], strict=True):
        if release_profile:
            r = np.linspace(a, b, 161)
            radius = np.r_[r, 8.122]
            h, h0 = [], []
            shape = []
            for cell in cells:
                grid = cell['R_GRID']
                scale = np.interp(radius, grid, cell['HZ_R_PROFILE'])
                log_density = np.interp(radius, grid, np.log(cell['RADIAL_DENS_PROFILE']))
                h.append(scale[:-1])
                h0.append(scale[-1])
                shape.append(np.exp(log_density[:-1] - log_density[-1]))
            h, h0 = np.asarray(h), np.asarray(h0)[:, None]
            if not np.all(h > 0.) or not np.all(h0 > 0.) or not np.isfinite(shape).all():
                raise ValueError('Released Imig profiles are invalid in the comparison aperture')
            d = cells['SMD_0'][:, None] * shape * r*h/(-h0*np.expm1(-10./h0))
        else:
            r, h, d = fitted_density(cells, (a, b))
        y = HEIGHT_LIMIT/h
        d *= -np.expm1(-y)
        density.append(np.trapezoid(d, r, axis=-1))
        moment.append(np.trapezoid(d*h*(1.+y*np.exp(-y)/np.expm1(-y)), r, axis=-1))
    return np.array(density), np.array(moment)


def age_and_chemistry_cells(cells, age_bounds, strict_mh):
    lo, hi = age_bounds
    keep = (cells['MIN_AGE'] >= lo-1e-6) & (cells['MAX_AGE'] <= hi+1e-6)
    if not keep.any():
        raise ValueError(f'No fitted cells for {age_bounds}')
    if strict_mh:
        age_rows = np.unique(cells['MIN_AGE'][keep])
        bins = chemical_cell_indices(cells)
        supported = [set(bins[keep & (cells['MIN_AGE'] == t)]) for t in age_rows]
        common = set.intersection(*supported)
        if len(common) < 2:
            raise ValueError(f'No common abundance support across native age bins for {age_bounds}')
        keep &= np.isin(bins, sorted(common))
    return keep


def mark(age, cell_age, scatter):
    return age_probability(age[:, None], cell_age[:, 0], cell_age[:, 1], scatter).astype(float)


def empirical_copula(rows, weights, chemistry, rho, start, sequence):
    """Assign conditional MDFs at existing R, conserving both empirical marginals.

    Ranks are in one-Gyr *disk-only* cohorts, after the original transfer.
    This is a sensitivity in effective disk copula rho, not a replacement for
    the production parent copula. Both current radii and vertical trajectories
    remain identical. Rake to remove discretization error in the annual MDF.
    """
    probs = np.eye(len(CHEM_EDGES)+1)[chemistry]
    age = rows[:, 1].astype(int)
    for year in np.unique(age):
        mask = age == year
        if year < start:
            continue
        ii = np.flatnonzero(mask)
        ix = ii[np.argsort(rows[ii, 4], kind='stable')]
        scaled = weights[ix]/weights[ix].sum()
        p = np.bincount(chemistry[ix], weights=scaled, minlength=probs.shape[1])
        finite = np.flatnonzero(p > 0.)
        cum = np.clip(np.cumsum(p[finite]), 0., 1.)
        cum[-1] = 1.
        q = np.clip(np.cumsum(scaled)-.5*scaled, 1e-15, 1.-1e-15)
        bounds = ndtri(np.r_[0., cum])
        z = (bounds[None, :] - rho*ndtri(q)[:, None])/np.sqrt(1.-rho**2)
        trial = np.maximum(np.diff(ndtr(z), axis=1), 1e-100)
        for _ in range(300):
            trial *= (p[finite]/(scaled @ trial))[None, :]
            trial /= trial.sum(axis=1, keepdims=True)
            if np.max(np.abs(scaled @ trial-p[finite])) < 1e-11:
                break
        else:
            raise ValueError(f'MDF raking did not converge for {sequence} age {year}')
        probs[ix] = 0.
        probs[np.ix_(ix, finite)] = trial
    np.testing.assert_allclose(probs.sum(axis=1), 1., rtol=0., atol=1e-12)
    return probs


def annulus_masks(rows):
    r, z = rows[:, [10, 13]].T
    return (r[:, None] >= RADII[:-1]) & (r[:, None] < RADII[1:]) & (np.abs(z[:, None]) < HEIGHT_LIMIT)


def species(cells, select, matrix, heights):
    """Reduce fine cells to radial and chemical observables with mass weights."""
    geom = matrix[:, select]
    chem = chemical_cell_indices(cells[select])
    agg = np.eye(len(CHEM_EDGES)+1)[chem]
    radial = geom.sum(axis=-1)
    moment = heights[:, select].sum(axis=-1)
    mh = geom @ cells['M_H'][select]
    return dict(radial=normalize(radial), mdf=normalize(geom @ agg), height=safe_share(moment, radial),
                mean_mh=safe_share(mh, radial), aperture_mean_mh=float(mh.sum()/radial.sum()) if radial.sum() else None,
                annulus_mass=radial)


def stats(model, obs, weights, membership, mask):
    """Report radial and MDF distances, and support separately by radius."""
    n = [neff(weights*membership*m) for m in mask.T]
    clean = dict(model, neff=n)
    clean['radial_tv'] = .5*np.abs(model['radial']-obs['radial']).sum() if model['annulus_mass'].sum() else None
    mh_error = model['mean_mh']-obs['mean_mh']
    tv = .5*np.abs(model['mdf']-obs['mdf']).sum(axis=1)
    supported = (np.asarray(n) >= 15.) & (obs['annulus_mass'] > 0.)
    clean['mean_mh_error'] = [float(x) if ok else None for x, ok in zip(mh_error, supported, strict=True)]
    clean['mdf_tv'] = [float(x) if ok else None for x, ok in zip(tv, supported, strict=True)]
    clean['mdf_tv_obs_weighted'] = np.average(tv[supported], weights=obs['annulus_mass'][supported]) if supported.any() else None
    clean['obs_radial_mass_with_support'] = float(obs['annulus_mass'][supported].sum()/obs['annulus_mass'].sum())
    for key in ('mean_mh', 'height'):
        clean[key] = [float(x) if ok else None for x, ok in zip(model[key], supported, strict=True)]
    return clean


def payload(cells, masks, windows, obs, rows, ensemble, chemistry, scatter):
    rmask = annulus_masks(rows)
    dist = np.abs(rows[:, 13])
    chem = chemistry[:, chemical_cell_indices(cells)]
    time = mark(rows[:, 1], np.column_stack((cells['MIN_AGE'], cells['MAX_AGE'])), scatter)
    prob = chem*time
    weighted = prob * ensemble[0, :, None]
    pred = rmask.T @ weighted
    heights = (rmask*dist[:, None]).T @ weighted
    geo = rmask.astype(float)
    out = {}
    for key, select in masks.items():
        reference = obs[key]
        model = species(cells, select, pred, heights)
        member = prob[:, select].sum(axis=1)
        found = stats(model, reference, ensemble[0], member, rmask)
        radial = normalize((ensemble*member) @ geo)
        found['solar_radial_mc95'] = np.percentile(radial[1:, SOLAR_INDEX], [2.5, 97.5])
        # This model-only check ignores the fitted abundance support. It shows
        # whether a radial difference was induced by restricting the chemistry.
        all_member = age_probability(rows[:, 1], *windows[key], scatter)
        all_mass = (ensemble*all_member) @ geo
        found['radial_without_mh_cut'] = normalize(all_mass[0])
        found['solar_without_mh_cut_mc95'] = np.percentile(normalize(all_mass[1:])[:, SOLAR_INDEX], [2.5, 97.5])
        found['fraction_in_mh_support'] = safe_share(model['annulus_mass'], all_mass[0])
        only_middle = (cells['MIN_M_H'] >= -.600001) & (cells['MAX_M_H'] <= -.299999) & select
        mid = prob[:, only_middle].sum(axis=1)
        midhist = (ensemble*mid) @ geo
        withingroup = safe_share(midhist, (ensemble*member) @ geo)
        found['middle_mh_within_annulus'] = [float(x) if n >= 15. else None
                                             for x, n in zip(withingroup[0], found['neff'], strict=True)]
        found['middle_mh_solar_mc95'] = (np.percentile(withingroup[1:, SOLAR_INDEX], [2.5, 97.5])
                                        if found['neff'][SOLAR_INDEX] >= 15. else None)
        out[key] = found
    return out


def encode(data):
    if isinstance(data, np.ndarray):
        return data.tolist()
    if isinstance(data, np.generic):
        return data.item()
    raise TypeError(f'Cannot encode {type(data)}')


def donor_check():
    """Test the production transfer bookkeeping, using its pre-fit radial estimate."""
    from dataclasses import replace

    from popkin.galaxies.MW.birth_chemistry import _copula_for_radial_cdf
    from popkin.galaxies.MW.birth_sampling import _birth_transfer
    from popkin.galaxies.MW.component import BULGE_DONOR_DISK_EPOCH, BULGE_DONOR_SEQUENCE
    from popkin.galaxies.MW.galaxy import MilkyWay

    galaxy = MilkyWay()
    transfer = _birth_transfer(galaxy)
    eta = transfer.eta
    parent = np.diff(transfer.parent_q)
    tracer = np.diff(transfer.bulge_q)
    i = np.argmin(np.divide(parent, tracer, out=np.full_like(parent, np.inf), where=tracer > 0.))
    np.testing.assert_allclose(transfer.take*parent, eta*tracer, rtol=1e-12, atol=1e-14)
    disk = parent - eta*tracer
    marginal, _, _ = _copula_for_radial_cdf(BULGE_DONOR_SEQUENCE, BULGE_DONOR_DISK_EPOCH, transfer.parent)
    selections = {}
    for rho in (marginal.rho, -.6, -.4):
        trial = replace(marginal, rho=rho)
        cuts = {}
        for lo, hi in ((-2., 1.), (-.6, -.3), (-1., -.7), (-.3, 0.)):
            retained_disk, retained_bulge = transfer.metallicity_fractions(trial, (lo, hi))
            combined = (1. - eta)*retained_disk + eta*retained_bulge
            np.testing.assert_allclose(combined, trial.probability_between(lo, hi), rtol=0., atol=1e-12)
            cuts[f'{lo:g} to {hi:g}'] = dict(parent_fraction=combined, disk_fraction=retained_disk,
                                          tracer_fraction=retained_bulge,
                                          tracer_share_of_selection=eta*retained_bulge/combined)
        selections[f'{rho:g}'] = cuts
    return dict(eta=eta, edges=transfer.edges, parent_annuli=parent, tracer_annuli=tracer,
                remaining_disk_annuli=disk, limiting_annulus=transfer.edges[i:i+2],
                max_eta=parent[i]/tracer[i], metallicity_selections=selections)


def analyse(args):
    result = dict(radial_edges=RADII, m_h_edges=CHEM_EDGES, solar_index=SOLAR_INDEX,
                  donor_pre_fit=donor_check(), sequences={})
    fit = load_imig(args.imig)
    for name, windows in BANDS.items():
        cells = fit[fit['ALPHA_M'] == name]
        normal, heights = obs_annuli(cells)
        released, released_heights = obs_annuli(cells, release_profile=True)
        # Keep full fitted support and a check using only bins present at every
        # native age within the wider window, without imputed high-alpha ages.
        masks, ages = {}, {}
        sub_windows = ((7.94, 10.), (10., 12.59)) if name == 'HIGH' else ()
        for t in windows + sub_windows:
            label = f'{t[0]:g}–{t[1]:g}'
            masks[label] = age_and_chemistry_cells(cells, t, False)
            ages[label] = t
            if name == 'HIGH' and t == (7.94, 12.59):
                key = label+' common chemistry'
                masks[key] = age_and_chemistry_cells(cells, t, True) & (cells['MIN_M_H'] >= -.700001)
                ages[key] = t
            if name == 'LOW' and t in ((1., 2.51), (2.51, 5.01)):
                key = label+' without richest bin'
                masks[key] = masks[label] & (cells['MAX_M_H'] <= .400001)
                ages[key] = t
        obs = {k: species(cells, m, normal, heights) for k, m in masks.items()}
        for k, m in masks.items():
            obs[k]['middle_mh_within_annulus'] = safe_share(normal[:, m & (cells['MIN_M_H'] >= -.600001)
                                                               & (cells['MAX_M_H'] <= -.299999)].sum(axis=1),
                                                            obs[k]['annulus_mass'])
            obs[k]['native_cells'] = int(m.sum())
        group = dict(observation=obs,
                     release_profile={k: species(cells, m, released, released_heights) for k, m in masks.items()},
                     variants={})
        result['sequences'][name] = group
        names = ('snapshot', 'present_scaled', 'partial_tight', 'growth') if name == 'HIGH' else ('low', 'low_sr')
        runs = {}
        for variant in names:
            rows, strata = data(args.root, variant)
            mass = rows[:, 3]
            ens = np.vstack((mass, mass*bootstrap_factors(mass, strata, args.draws)))
            bins = np.searchsorted(CHEM_EDGES, np.log10(rows[:, 2]/SOLAR_Z), side='right')
            source = np.eye(len(CHEM_EDGES)+1)[bins]
            runs[variant] = (rows, ens, source)
            if variant == 'partial_tight':
                runs['partial tight + rho -0.4'] = (rows, ens, empirical_copula(rows, mass, bins, -.4, 5, name))
            if variant != names[0]:
                continue
            for rho in (-.8, -.6, -.4, 0.):
                start = 5 if name == 'HIGH' else 1
                runs[f'rho {rho:g}'] = (rows, ens, empirical_copula(rows, mass, bins, rho, start, name))
            if name == 'HIGH':
                from Disk_Imig_Radial_Sensitivity import chemical_bins
                _, _, joint = chemical_bins(rows, cells)
                moved, mix, result['shift'] = shifted_masses(
                    SimpleNamespace(shifted=args.root/'imig_radial/shifted.npz', draws=args.draws), rows, ens, joint)
                new_bins = np.searchsorted(CHEM_EDGES, np.log10(moved[:, 2]/SOLAR_Z), side='right')
                source_shift = np.eye(len(CHEM_EDGES)+1)[new_bins]
                # Re-use the same resampled mass when changing the eligible years.
                for cutoff in (7., 9., 10.):
                    original = rows[:, 1] >= cutoff
                    added = moved[len(rows):, 1] >= cutoff
                    keep = np.r_[np.ones(len(rows), bool), added]
                    weight = mix[:, keep].copy()
                    weight[:, :len(rows)] = np.where(original, weight[:, :len(rows)], ens)
                    np.testing.assert_allclose(weight.sum(axis=1), ens.sum(axis=1), rtol=1e-12)
                    phase = moved[keep]
                    runs[f'outer from {cutoff:g}'] = (phase, weight, source_shift[keep])
                    if cutoff == 9.:
                        runs['outer from 9 + rho -0.4'] = (phase, weight, empirical_copula(
                            phase, weight[0], new_bins[keep], -.4, 5, name))
        for variant, (rows, ens, chemistry) in runs.items():
            group['variants'][variant] = {str(x): payload(cells, masks, ages, obs, rows, ens, chemistry, x)
                                          for x in AGE_SCATTERS}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=encode, allow_nan=False)+'\n')


def plot(result_path, path):
    import matplotlib.pyplot as plt

    result = json.loads(result_path.read_text())
    high = result['sequences']['HIGH']
    low = result['sequences']['LOW']
    fig, ax = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    colors = ('#202124', '#23649b', '#ac5c14', '#087c67')
    old = '7.94–12.59'
    stages = ('3.16–7.94', '7.94–10', '10–12.59')
    series = ('snapshot', 'outer from 9', 'rho -0.4')
    labels = ('Birth snapshots', 'Older outer tail', r'Effective $\rho=-0.4$')
    s = result['solar_index']
    xi = np.arange(len(stages))
    rad, mdf, chem, profile = ax.ravel()

    for i, (name, label) in enumerate(zip((None, *series[:2]), ('Imig fit', *labels[:2]), strict=True)):
        offset = (i-1)*.21
        if name is None:
            v = [100*high['observation'][k]['radial'][s] for k in stages]
            rad.plot(xi+offset, v, 's', color=colors[i], label=label)
        else:
            model = [high['variants'][name]['0.0'][k] for k in stages]
            v = 100*np.array([m['radial_without_mh_cut'][s] for m in model])
            interval = 100*np.array([m['solar_without_mh_cut_mc95'] for m in model]).T
            err = np.maximum(0., np.array([v-interval[0], interval[1]-v]))
            rad.errorbar(xi+offset, v, yerr=err, fmt='o', capsize=3, color=colors[i], label=label)
    rad.set(xticks=xi, xticklabels=stages, xlabel='Age (Gyr)', ylabel='Mass at 7–9 kpc (%)',
            title='a. High α: solar-annulus share')
    rad.set_ylim(bottom=0)
    rad.legend(frameon=False, fontsize=8)

    entries = (('snapshot', labels[0], colors[1], '-'), ('rho -0.4', labels[2], colors[3], '--'),
               ('outer from 9 + rho -0.4', r'Outer tail + $\rho=-0.4$', colors[2], ':'))
    edges = result['m_h_edges']
    mdf.stairs(np.array(high['observation'][old]['mdf'][s][1:-1])*100, edges, color=colors[0], label='Imig fit')
    for name, label, color, style in entries:
        mdf.stairs(np.array(high['variants'][name]['0.0'][old]['mdf'][s][1:-1])*100, edges, label=label,
                   color=color, linestyle=style, linewidth=1.7)
    mdf.axvspan(-.6, -.3, color='#dce4ea', alpha=.7, zorder=0)
    mdf.set(xlim=(-1.05, .18), xlabel='[M/H] (dex)', ylabel='Mass per 0.1 dex (%)',
            title='b. High α: MDF at 7–9 kpc, ages 7.94–12.59 Gyr')
    mdf.legend(frameon=False, fontsize=8)

    stages = ('1–2.51', '2.51–5.01', '5.01–7.94', '7.94–12.59')
    xi = np.arange(len(stages))
    chem.axhline(0., color='.83', linewidth=.8)
    chem.plot(xi, [low['observation'][k]['mean_mh'][s] for k in stages], 'ks-', label='Imig fit')
    for name, label, color in (('low', 'Birth snapshots', colors[1]), ('low_sr', r'$1.5\,s_R$', colors[2]),
                               ('rho -0.4', labels[2], colors[3])):
        values = [low['variants'][name]['0.0'][k]['mean_mh'][s] for k in stages]
        chem.plot(xi, np.array(values, dtype=float), 'o--', color=color, label=label)
    chem.set(xticks=xi, xticklabels=stages, xlabel='Age (Gyr)', ylabel='Mean [M/H] (dex)',
             title='c. Low α: chemistry at 7–9 kpc')
    chem.set_ylim(top=.43)
    chem.legend(frameon=False, fontsize=8, ncols=2, loc='upper right')

    radii = result['radial_edges']
    oldest = '10–12.59'
    profile.stairs(np.array(high['observation'][oldest]['radial'])*100, radii, color=colors[0], label='Imig fit')
    for name, label, color in zip(series[:2], labels[:2], colors[1:3], strict=True):
        shape = high['variants'][name]['0.0'][oldest]['radial_without_mh_cut']
        profile.stairs(np.array(shape)*100, radii, color=color, label=label, linestyle='--', linewidth=1.7)
    profile.axvspan(7., 9., color='#dce4ea', alpha=.7, zorder=0)
    profile.set(xlim=(3., 13.), xticks=radii, xlabel='Present radius (kpc)', ylabel='Mass per annulus (%)',
                title='d. High α: radial shape, ages 10–12.59 Gyr')
    profile.legend(frameon=False, fontsize=8)
    fig.suptitle('Milky Way calibration: radial and chemical constraints', fontsize=15)
    fig.supxlabel('Aperture: 3–13 kpc, |z| < 5 kpc. No added age scatter. '
                  'Panels a and d: model without an abundance cut. Bars: model Monte Carlo only.', fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).parent/'qdf_results')
    parser.add_argument('--imig', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--figure', type=Path, help='Optionally plot the main comparisons')
    parser.add_argument('--draws', type=int, default=256)
    params = parser.parse_args()
    if params.draws < 1:
        parser.error('Require at least one Monte Carlo draw')
    analyse(params)
    if params.figure is not None:
        plot(params.output, params.figure)
