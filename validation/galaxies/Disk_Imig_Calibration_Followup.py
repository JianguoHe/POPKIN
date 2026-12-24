"""Audit the birth MDF, paired potential replays, and central tracer mass budget."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

from Disk_Birth_Chemistry import inner_disk_mass_factors
from Disk_Imig_Global_Calibration import CHEM_EDGES, RADII, data, donor_check, encode, obs_annuli
from Disk_Velocity_Calibration import HEIGHT_LIMIT, RO_KPC, SOLAR_Z, load_imig
from Imig_Disk_SFH import native_bin_fractions
from popkin.galaxies.MW.birth_chemistry import metallicity_marginal


BANDS = {'LOW': ((1., 2.51), (2.51, 5.01), (5.01, 7.94)),
         'HIGH': ((7.94, 10.), (10., 12.59), (7.94, 12.59))}


def summarize(mass, mh, *, tracer_weights=False):
    weight = np.asarray(mass)
    total = weight.sum()
    if total <= 0.:
        return None
    summary = {'mean_mh': float(weight @ mh / total), 'm_ge_0.4': float(weight[mh >= .4].sum()/total),
               'middle_mh': float(weight[(mh >= -.6000001) & (mh < -.3)].sum()/total)}
    if tracer_weights:
        summary.update(n_eff=float(total**2/(weight @ weight)), largest_weight_share=float(weight.max()/total))
    return summary


def orbit_summary(rows, lo, hi, *, birth=False):
    if birth:
        r, z = rows[:, [4, 7]].T*RO_KPC
    else:
        r, z = rows[:, [10, 13]].T
    age = (rows[:, 1] >= lo) & (rows[:, 1] < hi) & (np.abs(z) < HEIGHT_LIMIT)
    mh = np.log10(rows[:, 2]/SOLAR_Z)
    mass = rows[:, 3]
    wide = age & (r >= 3.) & (r < 13.)
    solar = age & (r >= 7.) & (r < 9.)
    out = {'solar': summarize(mass[solar], mh[solar], tracer_weights=True),
           '3–13 kpc': summarize(mass[wide], mh[wide], tracer_weights=True)}
    out['solar_share'] = float(mass[solar].sum()/mass[wide].sum())
    return out


def mass_geometry(cells):
    """Reproduce the release notebook's mass ratios and test annular geometry.

    SMD_0 is the notebook's positive-z integral with PARAMS_MAX at 8.122 kpc.
    The total-mass cell instead uses PARAMS_MED and its log/exp conversion of
    NU_0, and integrates the midplane-normalized column over R with no R factor.
    Carry forward the released masses and test only the relative R weighting.
    """
    r = np.linspace(1e-5, 30., 1000)
    z = np.linspace(1e-5, 10., 100)
    r0 = 8.122
    xi, xo, h0, turn, flare = cells['PARAMS_MED'].T[..., None]
    h = h0 + flare*(r - r0)
    if np.any(h <= 0.):
        raise ValueError('The median fit gives a nonpositive scale height')
    log_shape = -xo*(r - r0) + (xo - xi)*(np.minimum(r - turn, 0.) - np.minimum(r0 - turn, 0.))
    column = np.exp(log_shape)*h*(-2.*np.expm1(-10./h))
    release_solar_h = cells['PARAMS_MAX'][:, 2, None]
    midplane = cells['SMD_0']*1e6/np.trapezoid(np.exp(-z/release_solar_h), z, axis=1)
    radial_line = np.trapezoid(column, r, axis=1)
    recovered_mass = midplane*np.log(10.)*cells['NU_0']*radial_line
    ratio = recovered_mass/10.**cells['LOG_STELLAR_MASS']
    # Analytic integration over z rather than the notebook's finite z grid.
    np.testing.assert_allclose(ratio, 1., rtol=.02)
    jacobian = np.trapezoid(r*column, r, axis=1)/radial_line
    return jacobian, dict(n=len(cells), median_relative_error=np.median(np.abs(ratio-1.)),
                          max_relative_error=np.max(np.abs(ratio-1.)))


def mdf_construction(cells, alpha, jacobian):
    """Separate native/rebinned chronology from the global mass normalization."""
    mass = 10.**cells['LOG_STELLAR_MASS']
    cap = inner_disk_mass_factors(cells)
    radial_mass, _ = obs_annuli(cells)
    # This independent shape-weighting sensitivity is integrated cylindrically
    # at present. It is only for a 3–13 kpc aperture, not a new Galactic MDF.
    mh = cells['M_H']
    out = {}
    for lo, hi in BANDS[alpha]:
        age = (cells['MIN_AGE'] >= lo-1e-8) & (cells['MAX_AGE'] <= hi+1e-8)
        out[f'{lo:g}–{hi:g}'] = {
            'native_global': summarize(mass[age], mh[age]),
            'native_global_capped': summarize((mass*cap)[age], mh[age]),
            'native_with_R_factor': summarize((mass*jacobian)[age], mh[age]),
            'present_solar': summarize(radial_mass[2, age], mh[age]),
            'present_3–13 kpc': summarize(radial_mass[:, age].sum(axis=0), mh[age]),
        }
    seq = alpha.lower()+'_alpha_disk'
    formation_windows = ((1., 3.), (3., 5.), (5., 7.)) if alpha == 'LOW' else ((7., 9.), (9., 11.), (11., 13.))
    for lo, hi in formation_windows:
        age_overlap = native_bin_fractions(cells['MIN_AGE'], cells['MAX_AGE'], (lo, hi))[:, 0]
        mdf = metallicity_marginal(seq, (lo+hi)/2.)
        rebinned = mass*age_overlap
        capped = summarize(rebinned*cap, mh)
        np.testing.assert_allclose(capped['mean_mh'], mdf.probabilities @ mdf.bins.mean(axis=1), atol=1e-7)
        out[f'birth {lo:g}–{hi:g}'] = {
            'rebinned_global': summarize(rebinned, mh),
            'rebinned_global_capped': capped,
            'rebinned_with_R_factor': summarize(rebinned*jacobian, mh),
            'rebinned_with_R_factor_and_cap': summarize(rebinned*jacobian*cap, mh),
            'production': summarize(mdf.probabilities, mdf.bins.mean(axis=1)),
        }
    return out


def tracer_budget():
    budget = donor_check()
    f = budget['parent_annuli']
    b = budget['tracer_annuli']
    eta = budget['eta']
    # Extreme counterfactual: drain the innermost ring before taking from the
    # next. This freezes the total tracer mass but no longer reproduces its
    # designated birth-radius profile, given the same-ring sampling rule.
    greedy = np.minimum(f, np.maximum(0., eta - np.r_[0., np.cumsum(f[:-1])]))
    np.testing.assert_allclose(greedy.sum(), eta)
    np.testing.assert_allclose((f-greedy).sum(), 1.-eta)
    outer = budget['edges'][:-1] >= 4.
    return dict(edges=budget['edges'], parent=f, tracer_within_parent=eta*b,
                fraction_taken=np.divide(eta*b, f, out=np.zeros_like(f), where=f > 0.),
                disk_among_disk=(f-eta*b)/(1.-eta),
                inside_first_take=greedy, inside_first_disk_among_disk=(f-greedy)/(1.-eta),
                inside_first_implied_tracer=greedy/eta,
                max_extra_disk_share_rb_ge_4=float(np.sum(eta*b[outer])/(1.-eta)),
                fixed_r0_2_spare_parent=f[0]-eta*b[0], maximum_eta=budget['max_eta'])


def replay_files(root):
    from Disk_Velocity_Potential_Replay import pieces, replay

    clock = pieces(False, False, False, None, None)[2:]
    for key in ('low', 'snapshot'):
        rows, strata = data(root, key)
        rows = rows.copy()
        rows[:, 10:16] = replay(rows[:, 4:10], rows[:, 1], *clock)
        np.savez_compressed(root/'imig_global'/f'{key}_paired_static.npz', rows=rows, strata=strata)


def potential_checks(root, alpha):
    key = 'low' if alpha == 'LOW' else 'snapshot'
    full, strata = data(root, key)
    with np.load(root/'imig_global'/f'{key}_paired_static.npz') as f:
        static = f['rows']
        np.testing.assert_array_equal(f['strata'], strata)
    variants = {'full': full, 'static': static}
    if alpha == 'HIGH':
        for name in ('growth', 'bar', 'spiral'):
            with np.load(root/'imig_radial'/f'{name}.npz') as f:
                variants[name] = f['rows']
                np.testing.assert_array_equal(f['strata'], strata)
    for name, rows in variants.items():
        np.testing.assert_array_equal(rows[:, :10], full[:, :10], err_msg=name)
    return {f'{lo:g}–{hi:g}': {'birth': orbit_summary(full, lo, hi, birth=True),
                            **{name: orbit_summary(rows, lo, hi) for name, rows in variants.items()}}
            for lo, hi in BANDS[alpha]}


def low_mdf_replay(root, cells, jacobian):
    """Change only birth-metallicity labels at fixed low-alpha phase space."""
    rows, _ = data(root, 'low')
    ages = rows[:, 1]
    weights = rows[:, 3]
    mf = 10.**cells['LOG_STELLAR_MASS'] * inner_disk_mass_factors(cells)
    labels = np.searchsorted(CHEM_EDGES, cells['M_H'])
    scores = np.r_[CHEM_EDGES[0]-.05, (CHEM_EDGES[:-1]+CHEM_EDGES[1:])/2, CHEM_EDGES[-1]+.05]
    original_labels = np.searchsorted(CHEM_EDGES, np.log10(rows[:, 2]/SOLAR_Z), side='right')
    count = len(scores)
    observed, _ = obs_annuli(cells)
    selector = [(a <= ages) & (ages < b) for a, b in zip(cells['MIN_AGE'], cells['MAX_AGE'], strict=True)]
    epochs = ((1., 3.), (3., 5.), (5., 7.))
    targets = {}
    for lo, hi in epochs:
        overlap = native_bin_fractions(cells['MIN_AGE'], cells['MAX_AGE'], (lo, hi))[:, 0]
        for name, geometry in (('published', 1.), ('with_R_factor', jacobian)):
            p = np.bincount(labels, weights=mf*overlap*geometry, minlength=count)
            targets[lo, hi, name] = p/p.sum()

    out = {}
    for name in ('original', 'published', 'with_R_factor'):
        for rho in ((None,) if name == 'original' else (-.9, -.6)):
            proposed = np.eye(count)[original_labels]
            for lo, hi in epochs:
                if rho is None:
                    break
                target = targets[lo, hi, name]
                bins = np.flatnonzero(target > 0.)
                p = target[bins]
                cut = np.r_[0., np.cumsum(p)]
                cut[-1] = 1.
                for year in np.arange(lo, hi):
                    ii = np.flatnonzero((year <= ages) & (ages < year+1.))
                    if not len(ii):
                        continue
                    ix = ii[np.argsort(rows[ii, 4], kind='stable')]
                    w = weights[ix]/weights[ix].sum()
                    q = np.cumsum(w)-.5*w
                    z = (ndtri(cut)[None, :] - rho*ndtri(q)[:, None])/np.sqrt(1.-rho**2)
                    prob = np.maximum(np.diff(ndtr(z), axis=1), 1e-100)
                    for _ in range(500):
                        prob *= (p/(w @ prob))[None, :]
                        prob /= prob.sum(axis=1, keepdims=True)
                        if np.max(np.abs(w @ prob-p)) < 1e-10:
                            break
                    else:
                        raise ValueError(f'Cannot balance trial MDF in low alpha at age {year:g}')
                    proposed[ix] = 0.
                    proposed[np.ix_(ix, bins)] = prob
            np.testing.assert_allclose(proposed.sum(axis=1), 1., rtol=0., atol=1e-12)
            result = {}
            for lo, hi in BANDS['LOW'][:2]:
                age = (lo <= ages) & (ages < hi) & (np.abs(rows[:, 13]) < HEIGHT_LIMIT)
                cell_keep = (cells['MIN_AGE'] >= lo-1e-8) & (cells['MAX_AGE'] <= hi+1e-8)
                band = result[f'{lo:g}–{hi:g}'] = {}
                r_edges = list(zip(RADII[:-1], RADII[1:], strict=True)) + [(RADII[0], RADII[-1])]
                for i, (a, b) in enumerate(r_edges):
                    select = age & (a <= rows[:, 10]) & (rows[:, 10] < b)
                    mass = weights[select] @ proposed[select]
                    annulus = band[f'{a:g}–{b:g} kpc'] = summarize(mass, scores)
                    fit_weights = observed[i] if i < len(observed) else observed.sum(axis=0)
                    ids = np.flatnonzero(cell_keep)
                    obs_hist = np.bincount(labels[ids], weights=fit_weights[ids], minlength=count)
                    model_cell_weights = []
                    for cell in ids:
                        same = select & selector[cell]
                        model_cell_weights.append(weights[same] @ proposed[same, labels[cell]])
                    model_hist = np.bincount(labels[ids], weights=model_cell_weights, minlength=count)
                    annulus['fit_support_mdf_tv'] = float(.5*np.abs(obs_hist/obs_hist.sum()-model_hist/model_hist.sum()).sum())
                    annulus['mass_fraction_in_fit_support'] = float(model_hist.sum()/mass.sum())
            out[name if rho is None else f'{name}, rho={rho:g}'] = result
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).parent/'qdf_results')
    parser.add_argument('--imig', type=Path, required=True)
    parser.add_argument('--replay-static', action='store_true', help='Generate the paired C-integrator controls')
    args = parser.parse_args()
    out = args.root/'imig_global'
    out.mkdir(parents=True, exist_ok=True)
    if args.replay_static:
        replay_files(args.root)
    cells = load_imig(args.imig)
    jacobian, audit = mass_geometry(cells)
    result = {'tracer': tracer_budget(), 'published_mass_reconstruction': audit}
    for alpha in BANDS:
        selected = cells['ALPHA_M'] == alpha
        result[alpha] = {'mdf': mdf_construction(cells[selected], alpha, jacobian[selected]),
                         'paired': potential_checks(args.root, alpha)}
    low = cells['ALPHA_M'] == 'LOW'
    result['LOW']['fixed_orbit_mdf_trial'] = low_mdf_replay(args.root, cells[low], jacobian[low])
    (out/'followup.json').write_text(json.dumps(result, indent=2, default=encode, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
