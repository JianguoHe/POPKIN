"""Test outward shifts of one high-alpha birth cohort using saved reference orbits.

Generate nominal.npz and full.npz with Disk_Old_Alpha_Radial_Diagnostics.py
first. Use the same Imig FITS release for both diagnostics. All orbit caches
and the JSON report go in the supplied output directory.
"""
import argparse
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
from galpy.potential import MWPotential2014, vcirc
from scipy.special import ndtr, ndtri

import Disk_Old_Alpha_Radial_Diagnostics as ref
from Disk_Imig_Global_Calibration import age_and_chemistry_cells, chemical_cell_indices
from Disk_Old_Alpha_Transport import density_weights, inner_disk_mass_factors, spatial_integrals

OLD = (7.94, 12.59)
YOUNGER = (6.31, 7.94)
AGES = {'old': OLD, 'gap': (7.94, 10.), '7.94–9': (7.94, 9.), '9–10': (9., 10.),
        '10–11': (10., 11.), '10–12.59': (10., 12.59), 'younger': YOUNGER}
# For the younger diagnostic compare the same modeled age range in all runs;
# use its full native Imig age–chemistry support.


def cells_in(cells, ages):
    return cells[age_and_chemistry_cells(cells, ages, False)]


def matched(rows, cells):
    a = np.column_stack((cells['MIN_AGE'], cells['MAX_AGE']))
    m = chemical_cell_indices(cells)
    return ref.selection(rows, (a, m))


def sample(rows, mw, seed, epoch, info):
    """Use the same uniforms per birth year and annulus as the reference draw."""
    result = rows.copy()
    changed = []
    for c in mw._birth_cohorts:
        y = int(c.window.tau_min)
        if c.window.origin != ref.SEQ or not epoch[0] <= y < epoch[1]:
            continue
        disk = mw._birth_sampler.disks[ref._disk_key(c.code, c.epoch_id)]
        radial = disk.radial_profile
        q = radial.cdf(ref.CUTS)
        frac = np.diff(q)
        mass = c.window.unrestricted_formed_mass/1.e9
        np.testing.assert_allclose(mass, info[str(y)]['mass'])
        for j, f in enumerate(frac):
            idx = (rows[:, 0] == y) & (rows[:, 1] == j)
            n = int(idx.sum())
            if not n:
                if f > 1.e-12:
                    raise ValueError('Cannot reuse reference strata with different radial support')
                continue
            rng = np.random.default_rng(np.random.SeedSequence([seed, y, j]))
            u = rng.random(n)
            age, phi = y+rng.random(n), rng.uniform(-np.pi, np.pi, n)
            np.testing.assert_array_equal(rows[idx][:, [2, 10]], np.column_stack((age, phi)))
            u_r = q[j]+f*u
            r = radial.ppf(u_r)
            rho = c.marginal.rho
            m = c.marginal.ppf(ndtr(rho*ndtri(u_r)+np.sqrt(1.-rho**2)*rng.standard_normal(n)))
            z, vr, vt, vz = disk.phase_space.sample(r, rng=rng).T
            result[idx, 3:] = np.column_stack((m, np.full(n, mass*f/n), r, vr, vt, z, vz, phi))
        np.testing.assert_allclose(result[rows[:, 0] == y, 4].sum(), mass)
        changed.append(y)
    np.testing.assert_array_equal(changed, np.arange(*epoch))
    return result, dict(rho=float(rho), calibrated_fractions=np.diff(radial.cdf(
        ref.cfg.milky_way_birth_radius_edges_kpc)).tolist(), cdf_error=disk.diagnostics['max_cdf_error'])


def shifted_fractions(fractions, shift):
    if not 0. < shift < 1.:
        raise ValueError("Shift must be a positive fraction below one")
    f = np.array(fractions)
    f[1:3] *= 1. - shift/f[1:3].sum()
    f[3:5] += shift/2.
    np.testing.assert_allclose(f.sum(), sum(fractions))
    if np.any(f < 0):
        raise ValueError('Shift exceeds the donor reservoir')
    return tuple(f)


def extend_endpoints(rows, end, solved, required, *, label):
    edges, potentials = ref.model('full')
    start = perf_counter()
    for idx in np.array_split(np.flatnonzero(required & ~solved), 4):
        if len(idx):
            end[idx] = ref.replay(rows[idx, 5:]/ref.UNITS, rows[idx, 2], edges, potentials)
            solved[idx] = True
            print(f'{label}: integrated {len(idx)} orbits in {perf_counter()-start:.1f}s cumulative', flush=True)


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with np.load(args.reference/'nominal.npz') as s:
        base, info, seed = s['disk'], json.loads(str(s['info'])), int(s['seed'])
    with np.load(args.reference/'full.npz') as s:
        np.testing.assert_array_equal(s['rows'], base)
        baseline_end, baseline_solved = s['endpoints'], s['mask']
        if str(s['force']) != 'full':
            raise ValueError('Expected the full (evolving background, bar, spiral) reference')
    cells = ref.load_imig(args.imig)
    cells = cells[cells['ALPHA_M'] == 'HIGH']
    old, young = cells_in(cells, OLD), cells_in(cells, YOUNGER)
    np.testing.assert_array_equal(baseline_solved, matched(base, old))
    considered = (base[:, 0] >= 6.) & (base[:, 0] < 9.)
    extend_endpoints(base, baseline_end, baseline_solved, considered & matched(base, young), label='reference/younger')
    np.savez_compressed(out/'baseline.npz', rows=base, end=baseline_end, solved=baseline_solved,
                        seed=seed, info=json.dumps(info))
    original = ref.cfg.milky_way_birth_radial_fractions
    mw = ref.setup('nominal')
    epoch = (float(args.epoch), float(args.epoch+2))
    eligible = (base[:, 0] >= epoch[0]) & (base[:, 0] < epoch[1])
    regenerated, _ = sample(base, mw, seed, epoch, info)
    np.testing.assert_allclose(regenerated, base, rtol=1.e-9, atol=1.e-9)
    for shift in args.shift:
        fractions = shifted_fractions(original[ref.SEQ][epoch], shift)
        try:
            ref.cfg.milky_way_birth_radial_fractions = deepcopy(original)
            ref.cfg.milky_way_birth_radial_fractions[ref.SEQ][epoch] = fractions
            mw.prepare_birth_sampler(enable_evolving_background=True, seed=79152701)
            rows, meta = sample(base, mw, seed, epoch, info)
        finally:
            ref.cfg.milky_way_birth_radial_fractions = original
        label = f'{args.epoch}-{args.epoch+2}_{shift:g}'
        print(f'{label}: target fractions {fractions}; {meta}', flush=True)
        end, solved = baseline_end.copy(), baseline_solved & ~eligible
        extend_endpoints(rows, end, solved, eligible & (matched(rows, old) | matched(rows, young)), label=label)
        np.savez_compressed(out/f'shift_{label}.npz', rows=rows, end=end, solved=solved,
                            metadata=json.dumps(dict(epoch=epoch, shift=shift, fractions=fractions, **meta)))


def archived_control(reference, out):
    """Isolate the 9–11 Gyr part of the earlier two-cohort outward-shift run."""
    with np.load(reference/'tail.npz') as s:
        tail, info, seed = s['disk'], json.loads(str(s['info'])), int(s['seed'])
        if str(s['kind']) != 'tail':
            raise ValueError('Expected the archived outer-tail sample')
    with np.load(reference/'tail_full.npz') as s:
        np.testing.assert_array_equal(s['rows'], tail)
        if str(s['force']) != 'full':
            raise ValueError('Edited and reference trajectories must use the same potential')
        tail_end, tail_solved = s['endpoints'], s['mask']
    tail_sel = (tail[:, 0] >= 9) & (tail[:, 0] < 11)
    f = shifted_fractions(ref.cfg.milky_way_birth_radial_fractions[ref.SEQ][(9., 11.)], ref.SHIFT)
    r = np.cumsum(info['9']['ring'])[[0, 1, 3, 4, 5, 6, 8]]
    np.testing.assert_allclose(r, np.cumsum(f), atol=info['9']['cdf_error']+1.e-10)
    sources = {'9-11_0.06_archived': out/'baseline.npz'}
    both = out/'shift_7-9_0.06.npz'
    if both.is_file():
        sources['7-9_and_9-11_0.06'] = both
    for label, source in sources.items():
        with np.load(source) as s:
            rows, end, solved = s['rows'], s['end'], s['solved']
            if 'seed' in s:
                np.testing.assert_equal(int(s['seed']), seed)
        dest = (rows[:, 0] >= 9) & (rows[:, 0] < 11)
        np.testing.assert_array_equal(rows[dest][:, [0, 1, 2, 10]], tail[tail_sel][:, [0, 1, 2, 10]])
        for y in (9, 10):
            np.testing.assert_allclose(rows[rows[:, 0] == y, 4].sum(), tail[tail[:, 0] == y, 4].sum())
        rows[dest], end[dest], solved[dest] = tail[tail_sel], tail_end[tail_sel], tail_solved[tail_sel]
        meta = dict(epoch=[9, 11], shift=ref.SHIFT, fractions=f, calibrated_fractions=np.diff(np.r_[0., r]).tolist(),
                    cdf_error=info['9']['cdf_error'], rho=info['9']['rho'], archived=True,
                    also_shifted_7_9=source == both)
        np.savez_compressed(out/f'shift_{label}.npz', rows=rows, end=end, solved=solved, metadata=json.dumps(meta))


def annuli(end, solved):
    return (solved & (abs(end[:, 3]) < ref.HEIGHT_LIMIT))[:, None] & (
        (ref.RADII[:-1] <= end[:, 0, None]) & (end[:, 0, None] < ref.RADII[1:]))


def bootstrap(rows, seed, size):
    counts = np.ones((size+1, len(rows)))
    rng = np.random.default_rng(seed+100)
    for y, j in np.unique(rows[:, :2], axis=0):
        sel = (rows[:, 0] == y) & (rows[:, 1] == j)
        n = int(sel.sum())
        counts[1:, sel] = rng.multinomial(n, np.full(n, 1./n), size=size)
    return counts


def report(args):
    out = args.output
    cells = ref.load_imig(args.imig)
    cells = cells[cells['ALPHA_M'] == 'HIGH']
    old, young = cells_in(cells, OLD), cells_in(cells, YOUNGER)
    amplitude, _ = density_weights(cells)
    cap = inner_disk_mass_factors(cells) != 1.
    integral = np.array([spatial_integrals(cells, amplitude, cap, r0, r1, ref.HEIGHT_LIMIT, 401)[0]
                         for r0, r1 in zip(ref.RADII[:-1], ref.RADII[1:], strict=True)]).T
    obs = {}
    chem_mid = (cells['MIN_M_H']+cells['MAX_M_H'])/2.
    old_norm = integral[age_and_chemistry_cells(cells, OLD, False)].sum()
    for label in ('old', 'gap', '10–12.59', 'younger'):
        sel = age_and_chemistry_cells(cells, AGES[label], False)
        observed = integral[sel].sum(axis=0)
        norm = old_norm if label != 'younger' else observed.sum()
        obs[label] = dict(fraction_of_aperture=(observed/norm).tolist(),
                          within_group=(observed/observed.sum()).tolist(),
                          solar_mean_mh_bin_centers=float(np.average(chem_mid[sel], weights=integral[sel, 2])))
    np.testing.assert_allclose(obs['old']['fraction_of_aperture'][2], .1604103554, atol=.00005)
    with np.load(out/'baseline.npz') as s:
        reference_rows, seed, info = s['rows'], int(s['seed']), json.loads(str(s['info']))
    info = [info[str(y)] for y in ref.AGE]
    q = np.zeros(len(info))
    q[-1] = .5*info[-1]['mass']
    counts = bootstrap(reference_rows, seed, 3000)
    rr = np.geomspace(.001, 100., 6000)
    circular_lz = rr*vcirc(MWPotential2014, rr/ref.RO_KPC, use_physical=False)*ref.VO_KMS
    reports, base = {}, {}
    reference_solar = {}
    for path in (out/'baseline.npz', *sorted(out.glob('shift_*.npz'))):
        with np.load(path) as s:
            rows, end, solved = s['rows'], s['end'], s['solved']
            r = dict(metadata=json.loads(str(s['metadata']))) if 'metadata' in s else {}
        np.testing.assert_array_equal(rows[:, :3], reference_rows[:, :3])
        now = annuli(end, solved)
        weights = rows[:, 4]*(1.-ref.transfer(rows, info, q))
        age = rows[:, 2]
        old_sel, young_sel = matched(rows, old), matched(rows, young)
        np.testing.assert_array_equal((old_sel | young_sel) & ~solved, np.zeros(len(rows), bool))
        denom = counts@(weights*old_sel*now.any(axis=1))
        lz = end[:, 0]*end[:, 2]
        rg = np.interp(lz, circular_lz, rr)
        for label, (a, b) in AGES.items():
            sel = ((young_sel if label == 'younger' else old_sel) & (age >= a) & (age < b))
            w = weights*sel
            mass = counts@(w[:, None]*now)
            inner, solar, outer = mass[:, 0], mass[:, 2], mass[:, 3:].sum(axis=1)
            total = mass.sum(axis=1)
            # Avoid ratios on bootstrap draws with an empty small sub-age sample.
            within = np.divide(solar, total, out=np.full_like(solar, np.nan), where=total>0.)
            aperture = within if label == 'younger' else solar/denom
            bands = np.column_stack((inner, solar, outer, aperture, within))
            sol = now[:, 2] & sel
            ws = w[sol]
            def mean(values):
                return float(np.average(values[sol], weights=ws)) if ws.size else None

            def sigma(values):
                mu = mean(values)
                return None if mu is None else float(np.sqrt(mean((values-mu)**2)))

            r[label] = dict(mass=mass[0].tolist(), aperture_mass=float(total[0]),
                            within_group=(mass[0]/total[0]).tolist(),
                            solar_share=float(aperture[0]), solar_neff=float(ws.sum()**2/(ws@ws)) if ws.size else 0.,
                            sigma_R=sigma(end[:, 1]), sigma_z=sigma(end[:, 4]), mean_mh=mean(rows[:, 3]),
                            mean_birth_R=mean(rows[:, 5]), mean_Lz=mean(lz), mean_Rg=mean(rg),
                            fraction_Rg_below_7=mean(rg<7.))
            if label in obs:
                r[label]['radial_total_variation'] = float(.5*np.abs(
                    mass[0]/total[0]-obs[label]['within_group']).sum())
            if path.stem == 'baseline':
                base[label] = bands
                reference_solar[label] = w*now[:, 2]
            else:
                deltas = bands-base[label]
                # Change cohort/annulus weights on the original orbits. This
                # diagnostic holds chemistry and phase space fixed within each
                # stratum, unlike the fully resampled model above.
                ratio = rows[:, 4]/reference_rows[:, 4]
                r[label]['fixed_orbit_solar_mass_change'] = float(reference_solar[label]@(ratio-1.))
                r[label]['paired_change'] = dict(quantities=['mass_3_5', 'mass_7_9', 'mass_9_13',
                     'solar_share', 'solar_share_within_group'], delta=deltas[0].tolist(),
                     ci95=np.nanpercentile(deltas[1:], [2.5, 97.5], axis=0).T.tolist())
        reports[path.stem] = r
    (out/'report.json').write_text(json.dumps(dict(seed=seed, radii=ref.RADII.tolist(),
                                                   observed=obs, runs=reports), indent=2, allow_nan=False)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path)
    p.add_argument('imig', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--epoch', choices=[7, 9], default=7, type=int)
    p.add_argument('--shift', nargs='+', type=float, default=[.03, .06])
    p.add_argument('--report-only', action='store_true')
    p.add_argument('--use-archived-tail', action='store_true', help='Reuse the 9–11 Gyr subset of tail_full.npz')
    args = p.parse_args()
    if not args.report_only:
        run(args)
    if args.use_archived_tail:
        archived_control(args.reference, args.output)
    report(args)


if __name__ == '__main__':
    main()
