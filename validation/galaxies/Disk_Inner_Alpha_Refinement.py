"""Refine high-alpha birth strata selected by a previous solar-annulus pilot."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from astropy.io import fits

from Disk_Paired_Observation import bootstrap_factors, compare, measure, read_pair
from Disk_Stratified_Kinematics import OFFSETS, RO_KPC, SOLAR_Z, overrides, parent_coordinates
from Disk_Velocity_Calibration import age_probability
from Disk_Velocity_Potential_Replay import MILD, pieces, replay
from popkin.galaxies.MW.galaxy import MilkyWay

FOCUS_AGE = (7., 8.5)
FOCUS_FE = (-.5, -.4, -.3, -.2)
TOLERANCE_FE = (-.4, -.3)


def load(path):
    with np.load(path) as src:
        return {k: src[k] for k in src.files}


def allocate(pilot, catalog, per_cell):
    """Assign a fixed budget per target metallicity cell before drawing new rows."""
    window, = (v for v in pilot['velocity'] if tuple(v['ages']) == FOCUS_AGE)
    sizes = {}
    for fe0, fe1 in zip(FOCUS_FE[:-1], FOCUS_FE[1:]):
        cell, = (c for c in window['candidate_support'] if np.allclose(c['fe_h'], (fe0, fe1)))
        scores = {}
        for endpoint in cell['endpoints']:
            for ident, score in endpoint['leading_squared_weight_strata']:
                s = catalog[ident]
                if 5 <= s['age'] < 9 and s['r'][1] <= 6. and score >= .15:
                    scores[ident] = max(scores.get(ident, 0.), score)
                    np.testing.assert_allclose(s['m_h'], np.array([fe0, fe1]) + OFFSETS[1])
        ids = sorted(scores)
        if not ids or per_cell < 2*len(ids):
            raise ValueError('Missing suitable pilot support or too few draws')
        # A pilot stratum with larger squared-weight contribution gets more draws.
        # Scale by sqrt(old n) to undo the pilot's unequal allocation of draws.
        merit = np.sqrt([scores[i]*catalog[i]['retained'] for i in ids])
        allocation = 2 + (per_cell-2*len(ids))*merit/merit.sum()
        rounded = np.floor(allocation).astype(int)
        bonus = np.argsort(allocation-rounded)[::-1][:per_cell-rounded.sum()]
        rounded[bonus] += 1
        sizes.update(zip(ids, map(int, rounded)))
    return sizes


def draw(args):
    init = load(args.parent)
    catalog = json.loads(str(init['strata_metadata']))
    pilot = json.loads(args.pilot.read_text())
    if pilot['tracers'] != len(init['rows']) or list(pilot['fe_offset']) != list(OFFSETS):
        raise ValueError('The velocity pilot does not match the high-alpha parent')
    sizes = allocate(pilot, catalog, args.per_cell)
    galaxy = MilkyWay()
    galaxy.prepare_birth_sampler(qdf_parameters=overrides(2.9, -.10, 1.75), seed=args.cdf_seed)
    cohorts = {int(c.window.tau_min): c for c in galaxy._birth_cohorts if c.code == 1}
    blocks, strata = [], []
    for ident, n in sizes.items():
        cell = catalog[ident]
        age = cell['age']
        lo, hi = cell['r']
        bounds = SOLAR_Z*10.**np.asarray(cell['m_h'])
        mass = init['rows'][init['strata'] == ident, 3].sum()
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, ident]))
        sampled, left = [], n
        for _ in range(100):
            z, r = parent_coordinates(cohorts[age], galaxy._birth_sampler, bounds, max(1024, 4*left), rng)
            accepted = np.column_stack([z, r])[(r >= lo) & (r < hi)][:left]
            sampled.append(accepted)
            left -= len(accepted)
            if left == 0:
                break
        if left:
            raise RuntimeError(f'Could not fill birth stratum {ident}')
        z, r = np.concatenate(sampled).T
        rows = np.full((n, 22), np.nan)
        rows[:, [0, 1, 2, 3, 4, 9]] = np.column_stack([
            np.ones(n), rng.uniform(age, age+1., n), z, np.full(n, mass/n), r/RO_KPC,
            rng.uniform(-np.pi, np.pi, n),
        ])
        blocks.append(rows)
        strata.extend([ident]*n)
        print(ident, age, cell['m_h'], cell['r'], n, flush=True)
    settings = dict(parent=str(args.parent), pilot=str(args.pilot), cdf_seed=args.cdf_seed,
                    seed=args.seed, per_cell=args.per_cell, replacement_sizes=sizes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, rows=np.concatenate(blocks), strata=np.asarray(strata),
                        strata_metadata=init['strata_metadata'], strata_settings=json.dumps(settings), complete=True)


def fe_mask(rows, bounds):
    fe = np.log10(rows[:, 2]/SOLAR_Z)-OFFSETS[1]
    return (fe >= bounds[0]) & (fe < bounds[1])


def numeric(args):
    src = load(args.input)
    if not (bool(src['complete']) or bool(src.get('phase_complete', False))):
        raise ValueError('Input has no complete initial phase space')
    rows = src['rows']
    mask = np.ones(len(rows), dtype=bool) if not args.fe else fe_mask(rows, args.fe)
    if args.exclude:
        mask &= ~np.isin(src['strata'], np.unique(load(args.exclude)['strata']))
    if not mask.any() or not np.isfinite(rows[mask, 4:10]).all():
        raise ValueError('No valid initial phase-space rows')
    rows = rows[mask].copy()
    src.update(rows=rows, row_id=src['row_id'][mask], strata=src['strata'][mask],
               complete=True, rtol=args.rtol, atol=args.atol)
    edges, pots = pieces(True, True, True, MILD, None)[2:]
    start = perf_counter()
    for begin in range(0, len(rows), 256):
        ix = slice(begin, begin+256)
        rows[ix, 10:16] = replay(rows[ix, 4:10], rows[ix, 1], edges, pots, rtol=args.rtol, atol=args.atol)
        print(f'{min(ix.stop, len(rows))}/{len(rows)} {perf_counter()-start:.0f} s', flush=True)
    np.savez_compressed(args.output, **src)


def combine(args):
    pilot, repl = (load(p) for p in (args.pilot, args.replacement))
    if not bool(pilot['complete']) or not bool(repl['complete']):
        raise ValueError('Both replays must be complete')
    if str(pilot['primary_model']) != str(repl['primary_model']):
        raise ValueError('The two files must use the same birth potential')
    pr, rr = pilot['rows'], repl['rows']
    expected = fe_mask(pr, args.fe) if args.fe else np.ones(len(pr), dtype=bool)
    retained = expected & ~np.isin(pilot['strata'], np.unique(repl['strata']))
    selected = fe_mask(rr, args.fe) if args.fe else np.ones(len(rr), dtype=bool)
    rows = np.concatenate([pr[retained], rr[selected]])
    strata = np.r_[pilot['strata'][retained], repl['strata'][selected]]
    size = len(json.loads(str(repl['strata_metadata'])))
    np.testing.assert_allclose(np.bincount(strata, weights=rows[:, 3], minlength=size),
                               np.bincount(pilot['strata'][expected], weights=pr[expected, 3], minlength=size),
                               rtol=1e-12, atol=1e-7)
    # The high bits distinguish new rows from the original parent's stable row IDs.
    ids = np.r_[pilot['row_id'][retained], repl['row_id'][selected] + (1 << 32)]
    if len(np.unique(ids)) != len(ids):
        raise RuntimeError('Duplicate parent row IDs')
    np.savez_compressed(args.output, rows=rows, strata=strata, row_id=ids, complete=True,
                        primary_model=pilot['primary_model'], strata_metadata=repl['strata_metadata'],
                        strata_settings=repl['strata_settings'], inputs=np.array([str(args.pilot), str(args.replacement)]))
    print(f'{len(rows)} tracers; {rows[:,3].sum():.8g} Msun (unchanged)', flush=True)


def stability(args):
    """Measure integrator sensitivity on identical initial states and weights."""
    normal, groups = read_pair(args.normal)
    tight, tight_groups = read_pair(args.tight)
    normal_file, tight_file = load(args.normal[0]), load(args.tight[0])
    selected = fe_mask(normal[0], TOLERANCE_FE)
    normal = [rows[selected] for rows in normal]
    groups = groups[selected]
    np.testing.assert_array_equal(groups, tight_groups)
    np.testing.assert_array_equal(normal_file['row_id'][selected], tight_file['row_id'])
    for n, t in zip(normal, tight, strict=True):
        np.testing.assert_array_equal(n[:, :10], t[:, :10])
        if not fe_mask(t, TOLERANCE_FE).all():
            raise ValueError('Unexpected tight-replay metallicity coverage')

    sample = fits.getdata(args.sample, 1)
    fe_obs = sample['M_H'] - OFFSETS[1]
    obs_z = np.abs(sample['GALACTIC_Z'])
    obs = ((np.char.upper(np.char.strip(sample['ALPHA_BIN'].astype(str))) == 'HIGH')
           & (sample['AGE'] >= FOCUS_AGE[0]) & (sample['AGE'] < FOCUS_AGE[1])
           & (fe_obs >= TOLERANCE_FE[0]) & (fe_obs < TOLERANCE_FE[1]) & np.isfinite(obs_z))
    if not obs.any():
        raise ValueError('No observations for the target cell')
    center = float(np.median(obs_z[obs]))
    age, mass = normal[0][:, [1, 3]].T
    factors = bootstrap_factors(mass, groups, 256)
    numerical = [np.percentile(np.abs(t[:, [10, 11, 13, 14]]-n[:, [10, 11, 13, 14]]),
                               [50, 95], axis=0).tolist() for n, t in zip(normal, tight)]
    comparisons = []
    influential = []
    ids = normal_file['row_id'][selected]
    for scatter in (.15, 0.):
        base = mass * age_probability(age, *FOCUS_AGE, scatter)
        for width in (.25, None):
            weights, velocity = [], []
            for pair in (normal, tight):
                r = [a[:, 10] for a in pair]
                z = [np.abs(a[:, 13]) for a in pair]
                weights.append([base * (ri >= 7.5) * (ri < 8.5) * (zi < 2.)
                                * (np.exp(-.5*((zi-center)/width)**2) if width else 1.)
                                for ri, zi in zip(r, z)])
                velocity.append([a[:, [11, 14]] for a in pair])
            if scatter == .15 and width == .25:
                # Each normalized weighted residual contributes to sigma_z^2.
                # Track changes in that contribution from exactly the same birth row.
                for model in range(2):
                    a, b = (pair[model] for pair in (normal, tight))
                    states = (a, b)
                    w = [wt[model] for wt in weights]
                    if any(v.sum() <= 0. for v in w):
                        influential.append([])
                        continue
                    w = [v/v.sum() for v in w]
                    var = [v*(r[:,14]-v@r[:,14])**2 for v,r in zip(w,states)]
                    order = np.argsort(np.abs(var[0]-var[1]))[-6:][::-1]
                    influential.append([dict(row_id=int(ids[j]), age=float(age[j]),
                                             R_birth=float(a[j,4]*RO_KPC), section=int(groups[j]),
                                             final_R=[float(r[j,10]) for r in states],
                                             final_z=[float(r[j,13]) for r in states],
                                             final_vz=[float(r[j,14]) for r in states],
                                             selected_fraction=[float(v[j]) for v in w],
                                             contribution_vz_variance=[float(v[j]) for v in var]) for j in order])
            own = [compare(w, v, age, factors, 2., dispersion=True, age_window=FOCUS_AGE)
                   for w, v in zip(weights, velocity)]
            integrator = [compare(w, v, age, factors, 2., dispersion=True, age_window=FOCUS_AGE)
                          for w, v in zip(zip(*weights), zip(*velocity))]
            # Use the same stratified resamples for all four endpoints to estimate
            # the numerical sensitivity of the between-model difference itself.
            contrast_change, interval = None, None
            if all(q is not None for q in own):
                samples = [[measure(factors*w, v, dispersion=True) for w, v in zip(wt, vv)]
                           for wt, vv in zip(weights, velocity)]
                interaction = (samples[1][1]-samples[1][0]) - (samples[0][1]-samples[0][0])
                interval = np.percentile(interaction, [16, 84], axis=0).tolist()
                contrast_change = (np.array(own[1]['own']['delta'])-own[0]['own']['delta']).tolist()
            comparisons.append(dict(age_scatter=scatter, height_width=width, birth_effect=own,
                                    tolerance_effect=integrator, change_in_birth_effect=contrast_change,
                                    change_mc_68=interval))
    result = dict(age=FOCUS_AGE, fe_h=TOLERANCE_FE, tracers=len(age), median_height=center,
                  model_order=['present_scaled','snapshot'], tolerance_order=['standard','tighter'],
                  endpoint_abs_delta_columns=['R','vR','z','vz'], endpoint_abs_delta_percentiles=numerical,
                  comparisons=comparisons, dominant_variance_tracers=influential)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest='operation', required=True)
    d = subs.add_parser('draw')
    d.add_argument('parent', type=Path)
    d.add_argument('pilot', type=Path)
    d.add_argument('--per-cell', type=int, default=720)
    d.add_argument('--seed', type=int, default=317842)
    d.add_argument('--cdf-seed', type=int, default=716221)
    n = subs.add_parser('numeric')
    n.add_argument('input', type=Path)
    n.add_argument('--exclude', type=Path, help='Omit any birth stratum present in this parent file')
    n.add_argument('--fe', type=float, nargs=2)
    n.add_argument('--rtol', type=float, default=1e-7)
    n.add_argument('--atol', type=float, default=1e-9)
    c = subs.add_parser('combine')
    c.add_argument('pilot', type=Path)
    c.add_argument('replacement', type=Path)
    c.add_argument('--fe', type=float, nargs=2)
    s = subs.add_parser('stability')
    s.add_argument('--normal', type=Path, nargs=2, required=True)
    s.add_argument('--tight', type=Path, nargs=2, required=True)
    s.add_argument('--sample', type=Path, required=True)
    for cmd in (d, n, c, s):
        cmd.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if hasattr(a, 'fe') and a.fe is not None and not (np.isfinite(a.fe).all() and a.fe[0] < a.fe[1]):
        p.error('Require an increasing finite iron abundance interval')
    if a.operation == 'numeric' and not all(0. < v < 1. for v in (a.rtol, a.atol)):
        p.error('Require positive integration tolerances less than one')
    if a.operation == 'draw' and min(a.seed, a.cdf_seed) <= 0:
        p.error('Require positive seeds')
    if any(a.output.resolve() == getattr(a,k).resolve() for k in ('input','parent','pilot','replacement','exclude')
           if getattr(a, k, None) is not None):
        p.error('Select a separate output file')
    if any(a.output.resolve() == f.resolve() for f in (*getattr(a,'normal',()), *getattr(a,'tight',()))):
        p.error('Select a separate output file')
    dict(draw=draw, numeric=numeric, combine=combine, stability=stability)[a.operation](a)


if __name__ == '__main__':
    main()
