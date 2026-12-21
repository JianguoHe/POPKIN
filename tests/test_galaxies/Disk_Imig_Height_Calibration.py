"""Refine the full high-alpha comparison in Imig's [M/H] bins."""

import argparse
import json
from pathlib import Path

import numpy as np
from galpy.potential import MWPotential2014, evaluatePotentials

from Disk_Inner_Alpha_Refinement import load
from Disk_Paired_Observation import bootstrap_factors, neff, read_pair
from Disk_Stratified_Kinematics import RO_KPC, SOLAR_Z, overrides, parent_coordinates
from Disk_Velocity_Calibration import HEIGHT_LIMIT, HEIGHT_RADII, age_probability, imig_height_moments, load_imig
from popkin.galaxies.MW.galaxy import MilkyWay

MODELS = ('present_scaled', 'snapshot')
FOCUS_AGE = (7., 13.)
FOCUS_MH = (-.7, -.6, -.5, -.4, -.3)
Z_GRID = np.array([.25, .5, .75, 1., 1.25, 1.5, 2., 2.5, 3., 4.])
AGE_GROUPS = ((3.16, 5.01), (5.01, 7.94), (7.94, 10.), (10., 12.59), (12.59, 15.85))
RADIAL_CHECK_EDGES = (3., 5., 7., 9., 11., 13.)


def candidates(args):
    """Make candidates in the confirmed high-local-mass, low-support abundance strips."""
    galaxy = MilkyWay()
    galaxy.prepare_birth_sampler(qdf_parameters=overrides(2.9, -.10, 1.75), seed=716221)
    rows, strata, metadata = [], [], []
    for c in galaxy._birth_cohorts:
        w = c.window
        if c.code != 1 or not FOCUS_AGE[0] <= w.tau_min < FOCUS_AGE[1]:
            continue
        donor_fraction = galaxy._birth_sampler.transfer if len(c.output_windows) == 2 else None
        for i, (lo, hi) in enumerate(zip(FOCUS_MH[:-1], FOCUS_MH[1:])):
            frac = float(c.marginal.probability_between(lo, hi))
            if frac <= 0.:
                continue
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, int(w.tau_min), i]))
            n = args.pool
            z, r = parent_coordinates(c, galaxy._birth_sampler, SOLAR_Z*10.**np.array([lo, hi]), n, rng)
            mass = np.full(n, w.unrestricted_formed_mass*frac/n)
            if donor_fraction is not None:
                mass *= 1. - donor_fraction.take[donor_fraction.ring(r)]
            positive = mass > 0.
            if not positive.any():
                continue
            data = np.full((n, 22), np.nan)
            data[:, [0, 1, 2, 3, 4, 9]] = np.column_stack(
                (np.ones(n), rng.uniform(w.tau_min, w.tau_max, n), z, mass, r/RO_KPC, rng.uniform(-np.pi, np.pi, n)))
            rows.append(data[positive])
            strata.append(np.full(positive.sum(), len(metadata), dtype=int))
            metadata.append(dict(age=int(w.tau_min), mh=[lo, hi], mass=float(mass.sum())))
    if not rows:
        raise RuntimeError('No candidates in the refinement window')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, rows=np.concatenate(rows), strata=np.concatenate(strata), complete=True,
                        strata_metadata=json.dumps(metadata), strata_settings=json.dumps(vars(args), default=str))
    print(f'{sum(map(len, rows))} phase candidates in {len(rows)} age–metallicity cells', flush=True)


def reach_score(rows):
    """Cheap sampling guide, not a condition on actual membership in the solar annulus."""
    r, vr, vphi, z, vz = rows[:, 4:9].T
    energy = evaluatePotentials(MWPotential2014, r, z, use_physical=False) + .5*(vr**2 + vphi**2 + vz**2)
    angular = r*vphi
    grid = np.linspace(*HEIGHT_RADII, 9)/RO_KPC
    barrier = evaluatePotentials(MWPotential2014, grid, np.zeros_like(grid), use_physical=False)
    return energy - np.min(barrier + .5*(angular[:, None]/grid)**2, axis=1)


def sample_phase(args):
    files = [load(p) for p in args.inputs]
    if [str(f['primary_model']) for f in files] != list(MODELS) or not all(bool(f['phase_complete']) for f in files):
        raise ValueError('Expected present-scaled and historical snapshot phase files, in that order')
    a, b = (f['rows'] for f in files)
    for key in ('row_id', 'strata', 'strata_metadata'):
        np.testing.assert_array_equal(files[0][key], files[1][key])
    np.testing.assert_array_equal(a[:, [0, 1, 2, 3, 4, 9]], b[:, [0, 1, 2, 3, 4, 9]])
    strata = files[0]['strata']
    catalog = json.loads(str(files[0]['strata_metadata']))
    tier = np.digitize(np.maximum(reach_score(a), reach_score(b)), [-.18, 0.])
    rng = np.random.default_rng(args.seed)
    selected, masses, new_groups, report = [], [], [], []
    for g in np.unique(strata):
        for t, share in enumerate((.22, .30, .48)):
            ii = np.flatnonzero((strata == g) & (tier == t))
            if not len(ii):
                continue
            total = a[ii, 3].sum()
            # The donor factor is constant within each of its annuli. Stratify
            # any distinct factors to preserve their mass without duplicates.
            for w in np.unique(a[ii, 3]):
                pool = ii[a[ii, 3] == w]
                submass = len(pool)*w
                n = min(len(pool), max(2, round(args.n*share*submass/total)))
                keep = rng.choice(pool, n, replace=False)
                selected.extend(keep)
                masses.extend([submass/n]*n)
                new_groups.extend([len(report)]*n)
                report.append(dict(**catalog[g], parent_cell=int(g), tier=t, candidates=len(pool), retained=n,
                                   phase_tier_mass=float(submass)))
    g_mass = np.bincount([x['parent_cell'] for x in report], weights=[x['phase_tier_mass'] for x in report])
    np.testing.assert_allclose(g_mass, [c['mass'] for c in catalog], rtol=1e-12)
    if len(np.unique(selected)) != len(selected):
        raise RuntimeError('Phase screening duplicated a candidate')
    for name, f in zip(MODELS, files, strict=True):
        r = f['rows'][selected].copy()
        r[:, 3] = masses
        f.update(rows=r, row_id=np.arange(len(selected)), strata=np.asarray(new_groups),
                 candidate_id=f['row_id'][selected], strata_metadata=json.dumps(report))
        np.savez_compressed(args.output.with_name(f'{args.output.stem}_{name}.npz'), **f)
    print(f'{len(selected)} selected paired phase states; {len(np.unique(selected))} distinct candidates', flush=True)


def age_mass(rows):
    return np.bincount(rows[:, 1].astype(int), weights=rows[:, 3], minlength=13)


def splice(parts, masks):
    """Stack paired catalogues without sharing resampling strata between draws."""
    groups = [np.unique(group[mask], return_inverse=True)[1] for (_, group), mask in zip(parts, masks, strict=True)]
    for i in range(1, len(groups)):
        groups[i] += groups[i-1].max(initial=-1)+1
    rows = [np.concatenate([pair[i][mask] for (pair, _), mask in zip(parts, masks, strict=True)]) for i in range(2)]
    return rows, np.concatenate(groups)


def end_states(paths):
    for p, expected in zip(paths, MODELS, strict=True):
        with np.load(p) as f:
            if str(f['primary_model']) != expected:
                raise ValueError('Expected present-scaled and historical snapshot replays in that order')
    result = read_pair(paths)
    if (result[0][0][:, 0] != 1).any():
        raise ValueError('Only high-alpha catalogues can be combined')
    return result


def tighter(paths, ordinary):
    result = end_states(paths)
    np.testing.assert_array_equal(result[1], ordinary[1])
    for a, b in zip(result[0], ordinary[0], strict=True):
        np.testing.assert_array_equal(a[:, :10], b[:, :10])
    return result


def refine(base, replacement, *, pool):
    source = base[0][0]
    age, z = source[:, 1:3].T
    focus = (FOCUS_AGE[0] <= age) & (age < FOCUS_AGE[1])
    mh = np.log10(z/SOLAR_Z)
    drop = focus & (FOCUS_MH[0] <= mh) & (mh < FOCUS_MH[-1])
    target, added = age_mass(source), age_mass(replacement[0][0])
    kept = age_mass(source[~drop])
    if np.any(target-added < 0.) or np.any((kept == 0.) & (target-added > 0.)):
        raise ValueError('Replacement does not leave enough supported original mass')
    scale = np.divide(target-added, kept, out=np.ones_like(target), where=kept > 0.)
    scaled = ([a.copy() for a in base[0]], base[1])
    supplemental = ([a.copy() for a in replacement[0]], replacement[1])
    sub = supplemental[0][0]
    retained = ~drop
    for a in scaled[0]:
        a[:, 3] *= scale[age.astype(int)]
    if pool:
        sub_age, sub_mh = sub[:, 1], np.log10(sub[:, 2]/SOLAR_Z)
        for yr in range(int(FOCUS_AGE[0]), int(FOCUS_AGE[1])):
            for lo, hi in zip(FOCUS_MH[:-1], FOCUS_MH[1:]):
                i = (yr <= age) & (age < yr+1) & (lo <= mh) & (mh < hi)
                j = (yr <= sub_age) & (sub_age < yr+1) & (lo <= sub_mh) & (sub_mh < hi)
                total = sub[j, 3].sum()
                if total and i.any():
                    # Two independent proposals estimate the same conditional
                    # phase distribution. Split the mass in half regardless of
                    # the number of solar-annulus arrivals in either proposal.
                    retained |= i
                    for a in scaled[0]:
                        a[i, 3] *= .5*total/a[i, 3].sum()
                    for b in supplemental[0]:
                        b[j, 3] *= .5
    combined = splice([scaled, supplemental], [retained, np.ones(len(replacement[1]), dtype=bool)])
    np.testing.assert_allclose(age_mass(combined[0][0]), target, rtol=1e-12)
    return combined, dict(replacement_only_dropped=int(drop.sum()), retained_original=int(retained.sum()),
                          target_strip_age_mass=added.tolist(), complement_scale=scale.tolist())


def fitted_density(cells, radii):
    r = np.linspace(*radii, 161)[None, :]
    r0 = 8.122
    h_in, h_out, h0, r_break, flare = cells['PARAMS_MED'][:, :5].T[..., None]
    def log_radial(x):
        return -h_out*(x-r0)+(h_out-h_in)*np.minimum(x-r_break, 0.)
    h = h0 + flare*(r-r0)
    if not np.all(h > 0.):
        raise ValueError('Nonpositive Imig scale height in the requested annulus')
    density = cells['SMD_0'][:, None]*np.exp(log_radial(r)-log_radial(r0))
    density *= r*h/(-h0*np.expm1(-10./h0))
    return r, h, density


def observed_shapes(cells):
    """Integrate Imig's fitted median density over the same cylindrical aperture."""
    r, h, density = fitted_density(cells, HEIGHT_RADII)
    cum = np.trapezoid(density[:, None, :]*(-np.expm1(-Z_GRID[None, :, None]/h[:, None, :])), r, axis=-1)
    moments = imig_height_moments(cells)
    cdf = cum/moments[:, [0]]
    np.testing.assert_allclose(1.-cdf[:, Z_GRID == 1.].ravel(), moments[:, 2]/moments[:, 0], rtol=2e-6)
    return moments[:, 0], np.column_stack((moments[:, 1:]/moments[:, [0]], cdf))


def moments_in_cells(data, cells, dex, draws):
    pair, group = data
    age, z_b, mass = pair[0][:, 1:4].T
    mh = np.log10(z_b/SOLAR_Z)
    f = bootstrap_factors(mass, group, draws)
    n_values = 2+len(Z_GRID)
    point, simulated = np.zeros((len(cells), 2, n_values)), np.zeros((draws, len(cells), 2, n_values))
    support, local_mass = np.zeros((len(cells), 2)), np.zeros((len(cells), 2))
    composition = np.zeros((len(cells), 2, 2))
    for model, a in enumerate(pair):
        z = abs(a[:, 13])
        annulus = (HEIGHT_RADII[0] <= a[:, 10]) & (a[:, 10] < HEIGHT_RADII[1]) & (z < HEIGHT_LIMIT)
        vals = np.column_stack((z, z > 1., z[:, None] <= Z_GRID))
        age_membership = np.column_stack(((age >= 7.) & (age < 9.), age >= 10.))
        for i, c in enumerate(cells):
            in_cell = annulus & (c['MIN_M_H'] <= mh) & (mh < c['MAX_M_H'])
            w = mass[in_cell]*age_probability(age[in_cell], c['MIN_AGE'], c['MAX_AGE'], dex)
            if not w.sum():
                continue
            v = vals[in_cell]
            support[i, model] = neff(w)
            local_mass[i, model] = w.sum()
            point[i, model] = (w @ v)/w.sum()
            wf = f[:, in_cell]*w
            simulated[:, i, model] = (wf @ v)/wf.sum(axis=-1, keepdims=True)
            composition[i, model] = (w @ age_membership[in_cell])/w.sum()
    return point, simulated, support, composition, local_mass


def aggregate(o, obs_mass, obs_values, eligible, c):
    point, samples, support, composition, _ = c
    keep = o & eligible
    mass = obs_mass[keep].sum()
    total = obs_mass[o].sum()
    if not total or not mass:
        return dict(coverage=float(mass/total) if total else None, cells=int(keep.sum()))
    w = obs_mass[keep]/mass
    observed = w @ obs_values[keep]
    model = np.einsum('c,cij->ij', w, point[keep])
    boot = np.einsum('c,bcij->bij', w, samples[:, keep])
    # Use absolute residuals cell by cell for the height, so thin and thick
    # residuals cannot cancel between chemical or age bins.
    gap = np.abs(point[keep, :, 0]-obs_values[keep, 0, None])
    boot_gap = np.abs(samples[..., 0][:, keep]-obs_values[keep, 0, None])
    err = w @ gap
    boot_err = np.einsum('c,bci->bi', w, boot_gap)
    perc = lambda d: np.percentile(d, [2.5, 16., 84., 97.5], axis=0).tolist()
    return dict(coverage=float(mass/total), cells=int(keep.sum()), minimum_neff=support[keep].min(axis=0).tolist(),
                obs=observed.tolist(), models=model.tolist(), model_intervals=perc(boot),
                height_delta=float(model[1, 0]-model[0, 0]), height_delta_intervals=perc(boot[:, 1, 0]-boot[:, 0, 0]),
                cell_weighted_height_abs_error=err.tolist(), error_delta=float(err[1]-err[0]),
                error_delta_intervals=perc(boot_err[:, 1]-boot_err[:, 0]),
                true_age_fractions=np.einsum('c,cij->ij', w, composition[keep]).tolist())


def radial_check(catalogues, cells, obs_mass, draws):
    """Check relative mass and radius of a broad group, without per-cell normalization."""
    older = (7.94 <= cells['AGE']) & (cells['AGE'] < 12.59)
    target = older & (cells['MIN_M_H'] >= -.600001) & (cells['MAX_M_H'] <= -.299999)
    edges = RADIAL_CHECK_EDGES
    if not target.any():
        raise ValueError('No fitted cells for the broad radial comparison')
    obs_radial = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        r, h, density = fitted_density(cells[target], (lo, hi))
        obs_radial.append(np.trapezoid(density*(-np.expm1(-HEIGHT_LIMIT/h)), r, axis=-1).sum())
    out = dict(ages=[7.94, 12.59], mh=[-.6, -.3], edges=edges,
               obs_annulus_share=float(obs_mass[target].sum()/obs_mass.sum()),
               obs_radial_fraction=(obs_radial/np.sum(obs_radial)).tolist(), variants={})
    for name, (pair, group) in catalogues.items():
        age, z_b, mass = pair[0][:, 1:4].T
        mh = np.log10(z_b/SOLAR_Z)
        f = bootstrap_factors(mass, group, draws)
        for dex in (0., .10, .15, .20):
            w_cells = np.stack([mass*age_probability(age, c['MIN_AGE'], c['MAX_AGE'], dex)
                                * (c['MIN_M_H'] <= mh) * (mh < c['MAX_M_H']) for c in cells])
            foreground, domain = w_cells[target].sum(axis=0), w_cells.sum(axis=0)
            stats = []
            for a in pair:
                r, z = a[:, 10], abs(a[:, 13])
                annulus = (HEIGHT_RADII[0] <= r) & (r < HEIGHT_RADII[1]) & (z < HEIGHT_LIMIT)
                num, den = foreground*annulus, domain*annulus
                if den.sum() == 0.:
                    raise ValueError('No synthetic mass in the comparison annulus')
                radial = np.array([foreground*((lo <= r) & (r < hi) & (z < HEIGHT_LIMIT))
                                   for lo, hi in zip(edges[:-1], edges[1:])]).T
                rhist = radial.sum(axis=0)
                b_hist = f @ radial
                pct = lambda x: np.percentile(x, [2.5, 16., 84., 97.5], axis=0).tolist()
                stats.append(dict(annulus_share=float(num.sum()/den.sum()),
                                  annulus_share_intervals=pct((f @ num)/(f @ den)), annulus_neff=neff(num),
                                  radial_neff=neff(radial.sum(axis=1)),
                                  radial_fraction=(rhist/rhist.sum()).tolist(),
                                  radial_intervals=pct(b_hist/b_hist.sum(axis=1, keepdims=True))))
            out['variants'].setdefault(str(dex), {})[name] = stats
    return out


def analyse(args):
    pilot, young, added = map(end_states, (args.pilot, args.young, args.normal))
    young_t = tighter(args.young_tight, young) if args.young_tight else young
    added_t = tighter(args.tight, added) if args.tight else added
    if bool(args.young_tight) != bool(args.tight):
        raise ValueError('Supply both partial tolerance controls or neither')
    not_young = (pilot[0][0][:, 1] < 7.) | (pilot[0][0][:, 1] >= 9.)
    full = np.ones(len(young[1]), dtype=bool)
    if not np.all((young[0][0][:, 1] >= 7.) & (young[0][0][:, 1] < 9.)):
        raise ValueError('Expected the independent 7–9 Gyr replacement')
    base = splice([pilot, young], [not_young, full])
    np.testing.assert_allclose(age_mass(base[0][0]), age_mass(pilot[0][0]), rtol=1e-12)
    base_t = splice([pilot, young_t], [not_young, full])
    refined, info = refine(base, added, pool=not args.replace_only)
    catalogues = {'refined': refined}
    if args.tight:
        catalogues['partial_tight'] = refine(base_t, added_t, pool=not args.replace_only)[0]
    cells = load_imig(args.imig)
    cells = cells[cells['ALPHA_M'] == 'HIGH']
    if not len(cells):
        raise ValueError('No high-alpha density fits in the input table')
    obs_mass, obs_values = observed_shapes(cells)
    scopes = {'all': np.ones(len(cells), dtype=bool)}
    scopes.update({f'{lo:g}–{hi:g}': (lo <= cells['AGE']) & (cells['AGE'] < hi) for lo, hi in AGE_GROUPS})
    by_scatter = {dex: {name: moments_in_cells(c, cells, dex, args.draws) for name, c in catalogues.items()}
                  for dex in (0., .10, .15, .20)}
    main_base = moments_in_cells(base, cells, .15, args.draws)
    joint = {dex: np.logical_and.reduce([c[2].min(axis=1) >= args.min_neff for c in reps.values()])
             for dex, reps in by_scatter.items()}
    common_scatter = np.logical_and.reduce([j for dex, j in joint.items() if dex > 0.])
    result = dict(models=MODELS, height_radius=HEIGHT_RADII, height_limit=HEIGHT_LIMIT, z_grid=Z_GRID.tolist(),
                  min_neff=args.min_neff, draws=args.draws, tracers={k: len(c[1]) for k, c in catalogues.items()},
                  proposal_mix='replacement' if args.replace_only else 'equal_mass_inside_strip_cell',
                  splice=info, mass_per_age=age_mass(refined[0][0]).tolist(), age_fraction_columns=['7–9', '>=10'],
                  baseline_coverage={s: float(obs_mass[o & (main_base[2].min(axis=1) >= args.min_neff)].sum()/obs_mass[o].sum())
                                     for s, o in scopes.items()}, variants={}, cells=[],
                  radial=radial_check(catalogues, cells, obs_mass, args.draws))
    for dex, reps in by_scatter.items():
        direct_age = (cells['MIN_M_H'] >= -.700001)
        selectors = {'fixed_over_scatter': common_scatter & joint[dex], 'matched': joint[dex],
                     'matched_without_imputed_ages': joint[dex] & direct_age}
        result['variants'][str(dex)] = {
            select: {name: {s: aggregate(o & (direct_age if select == 'matched_without_imputed_ages' else True),
                                          obs_mass, obs_values, eligible, c) for s, o in scopes.items()}
                     for name, c in reps.items()} for select, eligible in selectors.items()}
    for i, c in enumerate(cells):
        result['cells'].append(dict(age=[float(c['MIN_AGE']), float(c['MAX_AGE'])],
                                    mh=[float(c['MIN_M_H']), float(c['MAX_M_H'])],
                                    obs_mass_fraction=float(obs_mass[i]/obs_mass.sum()),
                                    base_neff=main_base[2][i].tolist(),
                                    neff={name: x[2][i].tolist() for name, x in by_scatter[.15].items()},
                                    model_mass_fraction_in_fit_domain={name: (x[4][i]/x[4].sum(axis=0)).tolist()
                                                                       for name, x in by_scatter[.15].items()},
                                    used=bool(joint[.15][i])))
    if args.output.resolve() in {p.resolve() for paths in [args.pilot, args.young, args.young_tight, args.normal, args.tight]
                                 if paths is not None for p in paths}:
        raise ValueError('Select a separate output file')
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    draw = sub.add_parser('candidates')
    draw.add_argument('--output', type=Path, required=True)
    draw.add_argument('--pool', type=int, default=1536)
    draw.add_argument('--seed', type=int, default=346795)
    thin = sub.add_parser('sample-phase')
    thin.add_argument('inputs', type=Path, nargs=2)
    thin.add_argument('--output', type=Path, required=True)
    thin.add_argument('--n', type=int, default=85)
    thin.add_argument('--seed', type=int, default=4431727)
    compare = sub.add_parser('analyse')
    for key in ('pilot', 'young', 'young-tight', 'normal', 'tight'):
        compare.add_argument(f'--{key}', nargs=2, type=Path, required=key in ('pilot', 'young', 'normal'))
    compare.add_argument('--imig', type=Path, required=True)
    compare.add_argument('--output', type=Path, required=True)
    compare.add_argument('--min-neff', type=float, default=15.)
    compare.add_argument('--draws', type=int, default=1024)
    compare.add_argument('--replace-only', action='store_true', help='Use new independent draws alone in target cells')
    a = p.parse_args()
    if a.mode == 'analyse':
        if not np.isfinite(a.min_neff) or a.min_neff < 2. or a.draws < 1:
            p.error('Require finite minimum effective size >= 2 and positive bootstrap draws')
    elif min(a.seed, getattr(a, 'pool', 2), getattr(a, 'n', 2)) < 2:
        p.error('Require positive sample sizes and seed')
    {'candidates': candidates, 'sample-phase': sample_phase, 'analyse': analyse}[a.mode](a)


if __name__ == '__main__':
    main()
