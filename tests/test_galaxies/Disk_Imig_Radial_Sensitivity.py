"""Separate orbit forces and birth assumptions in the Imig high-alpha comparison."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from Disk_Imig_Height_Calibration import (
    RADIAL_CHECK_EDGES, age_mass, end_states, fitted_density, refine, splice,
)
from Disk_Paired_Observation import bootstrap_factors, neff
from Disk_Velocity_Calibration import (
    HEIGHT_LIMIT, HEIGHT_RADII, ORBIT_UNITS, RO_KPC, SOLAR_Z, age_probability, load_imig,
)
from Disk_Velocity_Potential_Replay import MILD, pieces, replay


RADIAL_MODELS = {
    'growth': (False, False),
    'spiral': (False, True),
    'bar': (True, False),
    'full': (True, True),
}


def assemble(args):
    """Recreate the exact all-age sample from the preceding height comparison."""
    pilot, independent, supplement = map(end_states, (args.pilot, args.independent, args.supplement))
    age = pilot[0][0][:, 1]
    keep = (age < 7.) | (age >= 9.)
    joined = splice([pilot, independent], [keep, np.ones(len(independent[1]), dtype=bool)])
    np.testing.assert_allclose(age_mass(joined[0][0]), age_mass(pilot[0][0]), rtol=1e-12)
    refined, _ = refine(joined, supplement, pool=True)
    rows, strata = refined[0][1], refined[1]  # historical snapshot birth phase space
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, rows=rows, strata=strata, model='full',
                        source='snapshot birth; combined Imig height catalogue')
    print(f'{len(rows)} historical-snapshot births, including their existing full replay', flush=True)


def reorbit(args):
    """Keep all six birth coordinates, ages and weights fixed as the potential changes."""
    with np.load(args.input) as f:
        rows, strata = f['rows'], f['strata']
    bar, spiral = RADIAL_MODELS[args.model]
    edges, pots = pieces(True, bar, spiral, MILD, None)[2:]
    start = perf_counter()
    for begin in range(0, len(rows), 512):
        ix = slice(begin, begin+512)
        rows[ix, 10:16] = replay(rows[ix, 4:10], rows[ix, 1], edges, pots, rtol=args.rtol, atol=args.atol)
        print(f'{min(ix.stop, len(rows))}/{len(rows)} orbits, {perf_counter()-start:.0f} s', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, rows=rows, strata=strata, model=args.model,
                        rtol=args.rtol, atol=args.atol)



def shift_births(args):
    """Move a fixed mass fraction of older disk births out, and redraw their velocities."""
    import agama

    from Disk_Historical_Birth_Calibration import Snapshot, overrides
    from popkin.config import controls_default as controls
    from popkin.galaxies.MW.agama_sampling import (
        _DiskPhaseSpaceSampler, _derived_seed, _fit_guiding_radius_weights, _qdf_distribution_function,
    )
    from popkin.galaxies.MW.birth_radial import DiskBirthRadialProfile
    from popkin.galaxies.MW.birth_sampling import _DISK_R_MIN, _disk_parameters

    with np.load(args.input) as f:
        rows = f['rows']
    cells = load_imig(args.imig)
    _, _, joint = chemical_bins(rows, cells[cells['ALPHA_M'] == 'HIGH'])
    select = rows[:, 1] >= 7.
    mass = rows[:, 3]
    totals = np.bincount(joint[select], weights=mass[select], minlength=joint.max()+1)
    rng = np.random.default_rng(args.seed)
    index, weight = [], []
    allocation = np.sqrt(totals)
    for g in np.flatnonzero(totals):
        where = np.flatnonzero(select & (joint == g))
        n = max(6, round(args.n*allocation[g]/allocation.sum()))
        picks = (rng.permutation(np.arange(n)) + rng.random(n))/n
        cdf = np.cumsum(mass[where])/totals[g]
        cdf[-1] = 1.
        index.extend(where[np.searchsorted(cdf, picks, side='right')])
        weight.extend(np.full(n, args.fraction*totals[g]/n))
    index, weight = np.asarray(index, dtype=int), np.asarray(weight)
    sample = rows[index].copy()
    if not len(sample):
        raise ValueError('The input contains no eligible older disk births')
    sample[:, 3] = weight
    np.testing.assert_allclose(np.bincount(joint[index], weights=weight, minlength=len(totals)),
                               args.fraction*totals, rtol=2e-13)
    old_radius = sample[:, 4]*RO_KPC
    new_radius = old_radius + args.shift*np.maximum(0., 1.-old_radius/15.)
    sample[:, 4] = new_radius / RO_KPC
    # Fresh angles and conditional draws for moved births; the unshifted
    # complement remains identical to the original replay.
    sample[:, 9] = rng.uniform(-np.pi, np.pi, len(sample))
    print(f'{len(sample)} shifted birth draws, {len(np.unique(index))} parent rows', flush=True)
    _, background, edges, pots = pieces(True, True, True, MILD, None)
    covered = np.zeros(len(sample), dtype=bool)
    start = perf_counter()
    sequence = 'high_alpha_disk'
    for key, seq, epoch, params in _disk_parameters(overrides(2.9, -.10, 1.75)):
        where = (sample[:, 1] >= epoch[0]) & (sample[:, 1] < epoch[1])
        if seq != sequence or not where.any():
            continue
        backend = Snapshot(float(np.mean(epoch)))
        backend.check_forces(background)
        target = DiskBirthRadialProfile(controls.milky_way_birth_radius_edges_kpc,
                                        controls.milky_way_birth_radial_fractions[seq][epoch], params['hr'],
                                        r_min=_DISK_R_MIN, r_max=25.)
        potential, length, speed, _ = backend.model
        df = _qdf_distribution_function(agama, potential, length, speed, RO_KPC, params)
        weight, _, _ = _fit_guiding_radius_weights(agama, potential, df, length, target,
                                                   _derived_seed(29291122, 100_000+key*10_000), sequence=seq)
        support = (target.support[0], max(target.support[1], new_radius[where].max()))
        sampler = _DiskPhaseSpaceSampler(backend, df, params, support, 10., weight, _derived_seed(29291122, key*10_000))
        phase = sampler.sample(new_radius[where], rng=rng)
        rows_in_epoch = sample[where, 4:10]
        cols = [3, 1, 2, 4]
        rows_in_epoch[:, cols] = phase / ORBIT_UNITS[cols]
        sample[where, 4:10] = rows_in_epoch
        sample[where, 10:16] = replay(rows_in_epoch, sample[where, 1], edges, pots)
        covered |= where
        print(f'{epoch}: {where.sum()} shifted trajectories, {perf_counter()-start:.0f} s', flush=True)
    if not covered.all():
        raise ValueError('Some shifted stars are outside the qDF age windows')
    sample[:, 16:] = np.nan
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, rows=sample, strata=joint[index], parent_id=index, fraction=args.fraction,
                        shift=args.shift, model='shifted_births', seed=args.seed)


def angular_momentum(rows):
    """Change in physical Lz; radial excursions alone do not contribute."""
    rb, vt = (rows[:, 4:10]*ORBIT_UNITS)[:, [0, 2]].T
    return rows[:, 10]*rows[:, 12] - rb*vt


def chemical_bins(rows, cells):
    age = rows[:, 1].astype(int)
    m = np.log10(rows[:, 2] / SOLAR_Z)
    edges = np.unique(np.r_[cells['MIN_M_H'], cells['MAX_M_H']])
    chem = np.searchsorted(edges, m, side='right')
    _, age_group = np.unique(age, return_inverse=True)
    _, joint_group = np.unique(age_group*(len(edges)+1)+chem, return_inverse=True)
    return m, age_group, joint_group


def tilted(mass, radial, group, length, cap):
    """Tilt the joint birth distribution without changing any annual MDF-bin mass."""
    if length <= 0. or cap <= 0.:
        raise ValueError('The radial tilt length and cap must be positive')
    result = mass * np.exp(np.minimum(radial, cap)/length)
    for old, new in zip(mass, result, strict=True):
        target = np.bincount(group, weights=old)
        new *= (target / np.bincount(group, weights=new))[group]
        np.testing.assert_allclose(np.bincount(group, weights=new), target, rtol=2e-13)
    return result


def membership(age, m, cells, target, dex):
    membership = (cells['MIN_M_H'] <= m[:, None]) & (m[:, None] < cells['MAX_M_H'])
    ages = age_probability(age[:, None], cells['MIN_AGE'], cells['MAX_AGE'], dex)
    return (membership*ages)[:, target].sum(axis=1), (membership*ages).sum(axis=1)


def decorrelated(age, m, group, mass, cells, target, dex):
    """Use the product of the annual MDF and the existing phase distribution.

    Average over the annual MDF and keep the true age of every phase-space
    state. No orbit has to be reintegrated. This intervention
    removes the whole within-year chemistry–phase association in the disk
    after bulge assignment, not just a change in a fitted copula parameter.
    """
    chem = (cells['MIN_M_H'] <= m[:, None]) & (m[:, None] < cells['MAX_M_H'])
    age_kernel = age_probability(age[:, None], cells['MIN_AGE'], cells['MAX_AGE'], dex)
    all_weights = [np.empty_like(mass), np.empty_like(mass)]
    for yr in np.unique(group):
        where = group == yr
        local = mass[:, where]
        frac = (local @ chem[where].astype(float))/local.sum(axis=1, keepdims=True)
        kernel = age_kernel[where].T
        all_weights[0][:, where] = local*(frac[:, target] @ kernel[target])
        all_weights[1][:, where] = local*(frac @ kernel)
    return all_weights


def observation(cells, target):
    edges = RADIAL_CHECK_EDGES
    radial = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        r, h, density = fitted_density(cells, (lo, hi))
        radial.append(np.trapezoid(density*(-np.expm1(-HEIGHT_LIMIT/h)), r, axis=-1))
    radial = np.asarray(radial)
    solar = edges.index(HEIGHT_RADII[0])
    assert edges[solar+1] == HEIGHT_RADII[1]
    cohort = radial[:, target].sum(axis=1)
    return dict(annulus_share=float(cohort[solar]/radial[solar].sum()),
                radial_fraction=(cohort/cohort.sum()).tolist(),
                broad_share=float(cohort.sum()/radial.sum()),
                fitted_global_share=float(np.sum(10.**cells['LOG_STELLAR_MASS'][target])
                                          / np.sum(10.**cells['LOG_STELLAR_MASS'])))


def metrics(rows, weights, domain):
    edges = RADIAL_CHECK_EDGES
    r_birth = rows[:, 4]*RO_KPC
    r, z = rows[:, [10, 13]].T
    radial = (r[:, None] >= edges[:-1]) & (r[:, None] < edges[1:]) & (abs(z[:, None]) < HEIGHT_LIMIT)
    local = radial[:, edges.index(HEIGHT_RADII[0])]
    inner = r_birth < 5.
    hist = weights @ radial.astype(float)
    total = weights.sum(axis=1)
    present_local = weights @ local
    all_local = domain @ local
    total_broad = hist.sum(axis=1)
    dl = angular_momentum(rows)/ORBIT_UNITS[2]
    largest = np.argmax(weights[0]*local)
    return dict(annulus_share=present_local/all_local,
                annulus_max_weight_fraction=float(weights[0, largest]*local[largest]/present_local[0]),
                annulus_share_without_largest=float((present_local[0] - weights[0, largest]*local[largest])
                                                    / (all_local[0] - domain[0, largest]*local[largest])),
                radial_fraction=hist/total_broad[:, None],
                broad_share=total_broad/(domain @ radial.any(axis=1)),
                annulus_mass=present_local,
                parent_share=total/domain.sum(axis=1),
                annulus_neff=neff(weights[0]*local),
                reaches_solar_from_inner=(weights @ (local & inner))/(weights @ inner),
                rms_delta_lz_over_v0=np.sqrt((weights @ (dl**2))/total),
                birth_mean_r=(weights @ r_birth)/total,
                birth_inner=(weights @ inner)/total,
                fraction_within_solar_at_birth=(weights @ ((r_birth >= 7.) & (r_birth < 9.)))/total)


def summarise(results, reference):
    out = {}
    for key, value in results.items():
        if isinstance(value, float):
            out[key] = value
            continue
        if not np.isfinite(value).all():
            raise ValueError(f'Nonfinite metric {key}; check sample coverage')
        out[key] = np.asarray(value[0]).tolist()
        out[key+'_mc95'] = np.percentile(value[1:], [2.5, 97.5], axis=0).tolist()
        delta = value - reference[key]
        out[key+'_delta_full'] = np.asarray(delta[0]).tolist()
        out[key+'_delta_full_mc95'] = np.percentile(delta[1:], [2.5, 97.5], axis=0).tolist()
    return out


def shifted_masses(args, rows, ensemble, joint):
    """Split each old birth cell's mass between its original and moved samples."""
    with np.load(args.shifted) as f:
        moved, strata, parent = f['rows'], f['strata'], f['parent_id']
        fraction, distance = float(f['fraction']), float(f['shift'])
    np.testing.assert_array_equal(moved[:, :3], rows[parent, :3])
    np.testing.assert_array_equal(strata, joint[parent])
    if not np.isfinite(moved[:, :16]).all() or np.any(moved[:, 3] <= 0.) or np.any(moved[:, 1] < 7.):
        raise ValueError('Invalid shifted birth sample')
    moved_mass = moved[:, 3]
    draw = np.vstack((moved_mass, moved_mass*bootstrap_factors(moved_mass, strata, args.draws, seed=89392)))
    select = rows[:, 1] >= 7.
    out = ensemble.copy()
    out[:, select] *= 1.-fraction
    for g in np.unique(strata):
        original = select & (joint == g)
        added = strata == g
        before = ensemble[:, original].sum(axis=1)
        np.testing.assert_allclose(moved_mass[added].sum(), fraction*before[0], rtol=1e-12)
        draw[:, added] *= (fraction*before/draw[:, added].sum(axis=1))[:, None]
    np.testing.assert_allclose(out.sum(axis=1) + draw.sum(axis=1), ensemble.sum(axis=1), rtol=1e-12)
    return np.concatenate((rows, moved)), np.concatenate((out, draw), axis=1), dict(
        fraction=fraction, shift_kpc=distance, draws=len(moved), distinct_parents=len(np.unique(parent)))

def analyse(args):
    with np.load(args.full) as f:
        rows, strata = f['rows'], f['strata']
        if str(f['model']) != 'full':
            raise ValueError('The reference must include both perturbations')
    runs = {'full': rows}
    for path in args.replays:
        with np.load(path) as f:
            variant, tag = f['rows'], str(f['model'])
            if tag in runs:
                raise ValueError(f'Duplicate orbit replay: {tag}')
            np.testing.assert_array_equal(variant[:, :10], rows[:, :10])
            np.testing.assert_array_equal(f['strata'], strata)
            runs[tag] = variant
    cells = load_imig(args.imig)
    cells = cells[cells['ALPHA_M'] == 'HIGH']
    target = ((7.94 <= cells['AGE']) & (cells['AGE'] < 12.59)
              & (cells['MIN_M_H'] >= -.600001) & (cells['MAX_M_H'] <= -.299999))
    if not target.any():
        raise ValueError('No Imig fits for the chosen age and abundance interval')
    m, annual, joint = chemical_bins(rows, cells)
    mass = rows[:, 3]
    ensemble = np.vstack((mass, mass*bootstrap_factors(mass, strata, args.draws)))
    expanded = tilted(ensemble, rows[:, 4]*RO_KPC, joint, args.tilt_length, args.tilt_cap)
    result = dict(imig=observation(cells, target), radial_edges=RADIAL_CHECK_EDGES,
                  ages=[7.94, 12.59], m_h=[-.6, -.3], tilt_length=args.tilt_length, tilt_cap=args.tilt_cap,
                  count=len(rows), draws=args.draws, comparisons={})
    if args.shifted is not None:
        shifted_rows, mixed, result['shifted'] = shifted_masses(args, rows, ensemble, joint)
        shifted_m, shifted_annual, _ = chemical_bins(shifted_rows, cells)
    for scatter in (0., .10, .15, .20):
        selected, domain = membership(rows[:, 1], m, cells, target, scatter)
        weights, all_weights = ensemble*selected, ensemble*domain
        compare = {name: metrics(r, weights, all_weights) for name, r in runs.items()}
        compare['outward_tilt'] = metrics(rows, expanded*selected, expanded*domain)
        independent = decorrelated(rows[:, 1], m, annual, ensemble, cells, target, scatter)
        compare['independent_mdf'] = metrics(rows, *independent)
        compare['half_independent'] = metrics(rows, .5*(weights+independent[0]), .5*(all_weights+independent[1]))
        compare['tilt_and_independent'] = metrics(rows, *decorrelated(rows[:, 1], m, annual, expanded, cells, target, scatter))
        if args.shifted is not None:
            sm, sd = membership(shifted_rows[:, 1], shifted_m, cells, target, scatter)
            compare['shifted_births'] = metrics(shifted_rows, mixed*sm, mixed*sd)
            compare['shift_and_independent'] = metrics(shifted_rows, *decorrelated(
                shifted_rows[:, 1], shifted_m, shifted_annual, mixed, cells, target, scatter))
        result['comparisons'][str(scatter)] = {k: summarise(v, compare['full']) for k, v in compare.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


def plot(args):
    """Plot the radial shape beside the solar fraction's age sensitivity."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    result = json.loads(args.input.read_text())
    comp = result['comparisons']
    report = comp['0.15']
    edges = np.asarray(result['radial_edges'])
    obs = result['imig']
    styles = {
        'growth': ('Growth only', '#717580', ':'),
        'spiral': ('Spiral only', '#79833c', '--'),
        'bar': ('Bar only', '#a46e47', '--'),
        'full': ('Bar + spiral', '#a83b30', '-'),
        'shifted_births': ('Shift some births outward', '#255f88', '--'),
        'independent_mdf': ('Independent birth [M/H]', '#098378', '-'),
        'shift_and_independent': ('Shift + independent', '#754797', '-.'),
    }
    fig, (profile, age) = plt.subplots(1, 2, figsize=(10.6, 4.15), layout='constrained')
    profile.stairs(obs['radial_fraction'], edges, color='#202b3b', lw=2.3, label='Imig fit')
    profile.axvspan(*HEIGHT_RADII, color='#d3dce3', alpha=.55, lw=0)
    labels = ['0.0', '0.1', '0.15', '0.2']
    scatter = [float(v) for v in labels]
    age.axhline(obs['annulus_share'], color='#202b3b', lw=2.3, label='Imig fit')
    for tag, (label, color, line) in styles.items():
        if tag not in report:
            continue
        profile.stairs(report[tag]['radial_fraction'], edges, color=color, lw=1.6, linestyle=line, label=label)
        age.plot(scatter, [comp[k][tag]['annulus_share'] for k in labels], 'o',
                 color=color, lw=1.6, linestyle=line, ms=4)
    profile.set(title='A  Present radial profile at 0.15 dex', xlabel='Present radius (kpc)',
                ylabel='Formed-mass fraction in each annulus', ylim=(0, 1))
    profile.set_xticks(edges)
    age.set(title='B  Share of high-α mass at 7–9 kpc', xlabel='Additional scatter in log age (dex)',
            ylabel='Formed-mass fraction', ylim=(0, .45), xticks=scatter, xticklabels=['0', '0.10', '0.15', '0.20'])
    for ax in (profile, age):
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis='y', alpha=.25)
        ax.set_axisbelow(True)
    profile.legend(loc='upper right', fontsize=7.7, frameon=False)
    fig.suptitle(r'High-$\alpha$: ages 7.94–12.59 Gyr and $-0.6\leq[\mathrm{M/H}]<-0.3$', fontsize=13)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    plt.close(fig)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='task', required=True)
    a = sub.add_parser('assemble')
    for option in ('pilot', 'independent', 'supplement'):
        a.add_argument('--'+option, nargs=2, required=True, type=Path)
    a.add_argument('--output', required=True, type=Path)
    a.set_defaults(func=assemble)
    r = sub.add_parser('reorbit')
    r.add_argument('input', type=Path)
    r.add_argument('--model', choices=RADIAL_MODELS, required=True)
    r.add_argument('--rtol', type=float, default=1e-7)
    r.add_argument('--atol', type=float, default=1e-9)
    r.add_argument('--output', required=True, type=Path)
    r.set_defaults(func=reorbit)
    b = sub.add_parser('shift')
    b.add_argument('input', type=Path)
    b.add_argument('--imig', required=True, type=Path)
    b.add_argument('--fraction', type=float, default=.30)
    b.add_argument('--shift', type=float, default=2.5)
    b.add_argument('--n', type=int, default=1200)
    b.add_argument('--seed', type=int, default=19458)
    b.add_argument('--output', required=True, type=Path)
    b.set_defaults(func=shift_births)
    c = sub.add_parser('analyse')
    c.add_argument('full', type=Path)
    c.add_argument('--replays', nargs='*', type=Path, default=[])
    c.add_argument('--shifted', type=Path)
    c.add_argument('--imig', required=True, type=Path)
    c.add_argument('--draws', type=int, default=384)
    c.add_argument('--tilt-length', type=float, default=4.)
    c.add_argument('--tilt-cap', type=float, default=10.)
    c.add_argument('--output', required=True, type=Path)
    c.set_defaults(func=analyse)
    f = sub.add_parser('plot')
    f.add_argument('input', type=Path)
    f.add_argument('--output', required=True, type=Path)
    f.set_defaults(func=plot)
    args = p.parse_args()
    if args.task == 'analyse' and args.draws < 1:
        p.error('Use at least one Monte Carlo draw')
    if args.task == 'shift' and not (0 < args.fraction < 1 and 0 < args.shift < 15 and args.n > 0):
        p.error('Choose a fraction in (0, 1), a shift in (0, 15) kpc, and a positive count')
    if args.task == 'reorbit' and not all(0. < v < 1. for v in (args.rtol, args.atol)):
        p.error('Require positive finite tolerances below one')
    if args.task in ('reorbit', 'shift') and args.input.resolve() == args.output.resolve():
        p.error('Choose a different file for the new orbit endpoints')
    args.func(args)


if __name__ == '__main__':
    main()
