"""Paired growth-anchor and birth-s_R diagnostic using the production Agama qDF."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtr, ndtri

import Disk_Old_Alpha_Radial_Diagnostics as ref
from Disk_Velocity_Potential_Replay import MILD, STRONG, pieces, replay
from popkin.galaxies.MW.birth_sampling import _disk_key

GROWTH = {'moderate': MILD, 'wagg': STRONG}
TUNED_YEARS = np.arange(7, 11)
HIGH = 'high_alpha_disk'
LOW = 'low_alpha_disk'
QDF_SEED = 79152701


def files(out, growth, sr, population, seed):
    return out / f'{population}_{growth}_{sr}_{seed}.npz'


def draw(mw, population, seed, template, *, replace=None):
    """Draw paired age, radius percentile, abundance normal score, and azimuth."""
    prepared = mw._birth_sampler
    rows, weights, checks = [], [], []
    for c in mw._birth_cohorts:
        y = int(c.window.tau_min)
        if c.window.origin != population or not c.window.unrestricted_formed_mass:
            continue
        t = None if template is None else template[template[:, 0] == y]
        if (template is None and y not in range(2, 8)) or (t is not None and not len(t)):
            continue
        disk = prepared.disks[_disk_key(c.code, c.epoch_id)]
        radial = prepared.donor_profile if population == HIGH and y >= 11 else disk.radial_profile
        q = radial.cdf(ref.CUTS)
        rho = c.marginal.rho
        mass = c.window.unrestricted_formed_mass / 1.e9
        annual = []
        for j, frac in enumerate(np.diff(q)):
            tj = None if t is None else t[t[:, 1] == j]
            n = (2 * ref.N[j] if frac > 1.e-12 else 0) if tj is None else len(tj)
            if bool(n) != bool(frac > 1.e-12):
                raise ValueError(f'Changed radial support at {population} age {y}, stratum {j}: {frac}, n={n}')
            if not n:
                continue
            if tj is not None and replace is not None and y not in replace:
                annual.append(tj.copy())
                continue
            rng = np.random.default_rng(np.random.SeedSequence([seed, y, j]))
            u = rng.random(n)
            age, phi = y + rng.random(n), rng.uniform(-np.pi, np.pi, n)
            if tj is not None:
                np.testing.assert_array_equal(age, tj[:, 2])
                np.testing.assert_array_equal(phi, tj[:, 10])
            u_r = q[j] + frac*u
            r = radial.ppf(u_r)
            m = c.marginal.ppf(ndtr(rho*ndtri(u_r) + np.sqrt(1.-rho**2)*rng.standard_normal(n)))
            z, vr, vt, vz = disk.phase_space.sample(r, rng=rng).T
            annual.append(np.column_stack((np.full(n, y), np.full(n, j), age, m,
                                           np.full(n, mass*frac/n), r, vr, vt, z, vz, phi)))
        a = np.concatenate(annual)
        w = a[:, 4].copy()
        if population == HIGH and y == 12:
            w *= 1. - prepared.transfer.take[prepared.transfer.ring(a[:, 5])]
        np.testing.assert_allclose(a[:, 4].sum(), mass, rtol=0, atol=1.e-9)
        np.testing.assert_allclose(w.sum(), mass*(1. - (prepared.transfer.eta if population == HIGH and y == 12 else 0.)),
                                   rtol=0, atol=1.e-9)
        rows.append(a)
        weights.append(w)
        checks.append([y, rho, disk.diagnostics['max_cdf_error']])
    rows, weight = np.concatenate(rows), np.concatenate(weights)
    if template is not None:
        order = np.lexsort((template[:, 2], template[:, 1], template[:, 0]))
        undo = np.argsort(order)
        sort = np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))[undo]
        rows, weight = rows[sort], weight[sort]
        np.testing.assert_array_equal(rows[:, [0, 1, 2, 10]], template[:, [0, 1, 2, 10]])
    return rows, weight, np.asarray(checks)


def integrate(a):
    population = HIGH if a.population == 'high' else LOW
    target = (None if a.sr == 36 else
              {HIGH: {(7., 9.): {'sr': a.sr}, (9., 11.): {'sr': a.sr}}})
    if population == LOW and target:
        raise ValueError('Only the high-alpha radial dispersion is varied')
    a.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    edges, pots = pieces(True, True, True, GROWTH[a.growth], None)[2:]
    mw = None
    for seed in a.seeds:
        dest = files(a.output, a.growth, a.sr, a.population, seed)
        if dest.exists():
            continue
        stage = dest.with_name(f'{dest.stem}_tuned.npz')
        parent = files(a.output, a.growth, 36, a.population, seed)
        if target and stage.exists():
            if not parent.exists():
                continue
            with np.load(parent) as f, np.load(stage) as p:
                rows, end, solved, weight = (f[k] for k in ('rows', 'end', 'solved', 'weight'))
                change = np.isin(rows[:, 0], TUNED_YEARS)
                np.testing.assert_array_equal(rows[change][:, [0, 1, 2, 10]], p['rows'][:, [0, 1, 2, 10]])
                rows[change], end[change], weight[change] = (p[k] for k in ('rows', 'end', 'weight'))
                checks = p['checks']
            np.savez_compressed(dest, rows=rows, end=end, solved=solved, weight=weight, checks=checks)
            continue
        if population == HIGH:
            with np.load(a.baseline/f'model_{seed}.npz') as archive:
                template = archive['rows']
                if a.growth == 'moderate' and a.sr == 36:
                    rows, weight = template, archive['weight']
                    end, solved = archive['end'], archive['solved']
                    checks = np.empty((0, 3))
                    source = True
                else:
                    source = False
        else:
            template, source = None, False
        if not source:
            replace = None if target is None else TUNED_YEARS
            # The cached moderate control supplies unchanged birth windows for
            # moderate variants. Strong variants use their own strong control.
            stage_only = target is not None and not parent.exists()
            if target is not None and not stage_only:
                with np.load(parent) as f:
                    template, end, solved = f['rows'], f['end'], f['solved']
                solved[np.isin(template[:, 0], replace)] = False
            else:
                end, solved = None, None
            if mw is None:
                mw = ref.MilkyWay()
                mw.prepare_birth_sampler(enable_evolving_background=True, evolving_background_parameters=GROWTH[a.growth],
                                         qdf_parameters=target, seed=QDF_SEED)
            if stage_only:
                template = template[np.isin(template[:, 0], replace)]
                dest = stage
            rows, weight, checks = draw(mw, population, seed, template, replace=replace)
            if end is None:
                end, solved = np.zeros((len(rows), 6)), np.zeros(len(rows), bool)
        need = np.flatnonzero(~solved)
        print(a.population, a.growth, a.sr, seed, len(need), '/', len(rows),
              f'orbits after {perf_counter()-start:.1f}s', flush=True)
        for i in range(0, len(need), 384):
            idx = need[i:i+384]
            end[idx] = replay(rows[idx, 5:]/ref.UNITS, rows[idx, 2], edges, pots)
            solved[idx] = True
            print(a.growth, a.sr, seed, i+len(idx), f'{perf_counter()-start:.1f}s', flush=True)
        np.savez_compressed(dest, rows=rows, end=end, solved=solved, weight=weight, checks=checks)


def report(a):
    import json

    from galpy.potential import MWPotential2014, vcirc
    import Disk_Imig_Gaia_Kinematics as gaia
    from Disk_Imig_Chemical_Calibration import density_weights, spatial_integrals, inner_disk_mass_factors
    from Disk_Imig_Global_Calibration import age_and_chemistry_cells, chemical_cell_indices, mark
    from Disk_High_Alpha_Ring_Response import observations

    def load(population, growth, sr):
        archives = [files(a.output, growth, sr, population, seed) for seed in a.seeds]
        if not all(p.exists() for p in archives):
            return None
        parts = []
        for p in archives:
            with np.load(p) as f:
                if not np.all(f['solved']):
                    raise ValueError(f'Incomplete orbits in {p}')
                parts.append(tuple(f[k] for k in ('rows', 'end', 'weight', 'checks')))
        return parts

    table = ref.load_imig(a.imig)
    amp, _ = density_weights(table)
    caps = inner_disk_mass_factors(table) != 1.
    cells, shapes = observations(a.imig)
    annular_fit = np.array([spatial_integrals(table, amp, caps, lo, hi, 5., 401)
                            for lo, hi in gaia.RINGS])
    age_selections = {'old': ('HIGH', (7.94, 12.59)), 'low_2.51–5.01': ('LOW', (2.51, 5.01)),
                      'low_5.01–7.94': ('LOW', (5.01, 7.94)), 'high_3.16–7.94': ('HIGH', (3.16, 7.94))}
    tables = {}
    fits = {}
    for label, (pop, ages) in age_selections.items():
        cut = age_and_chemistry_cells(table, ages, False) & (table['ALPHA_M'] == pop)
        tables[label] = table[cut]
        m, zm = annular_fit[:, :, cut].sum(axis=2).T
        fits[label] = dict(radial=(m/m.sum()).tolist(), mean_abs_z=float(zm[2]/m[2]))
    for label, v in shapes.items():
        for dex in (0., .15):
            fits[f'{label}_{dex:g}'] = dict(radial=v[:5].tolist(), solar_near_plane=float(v[-1]))

    ring = (7., 9.)
    circ_r = np.array(ring)
    circ_lz = circ_r*vcirc(MWPotential2014, circ_r/ref.RO_KPC, use_physical=False)*ref.VO_KMS
    models = {f'{g}{s}': f for g in GROWTH for s in (28, 36, 44)
              if (f := load('high', g, s)) is not None}
    low = {g: f for g in GROWTH if (f := load('low', g, 36)) is not None}

    def probabilities(x, label):
        if label in tables:
            c = tables[label]
            ages = np.column_stack((c['MIN_AGE'], c['MAX_AGE']))
            chemistry = chemical_cell_indices(c)
            m = np.searchsorted(ref.CHEM_EDGES, x[:, 3])
            return np.sum(mark(x[:, 2], ages, 0.) * (m[:, None] == chemistry), axis=1)
        age, dex = label.split('_')
        return gaia.model_selection(x, cells, gaia.AGE_LABELS[age], float(dex))

    def parts_for_sample(samples):
        x, e, w = (np.concatenate([s[j] for s in samples]) for j in range(3))
        return x, e, w / len(samples)

    def masses(x, e, w, label):
        w = w * probabilities(x, label)
        spatial = np.column_stack([gaia.in_ring(e, ring) for ring in gaia.RINGS])
        m = w @ spatial
        near_plane = spatial[:, 2] & (abs(e[:, 3]) < .5)
        k = gaia.set_stats(e, w*spatial[:, 2], circ_lz)
        lz_change = (e[:, 0]*e[:, 2] - x[:, 5]*x[:, 7]) / ref.VO_KMS
        assert m.sum() > 0 and w.sum() > 0
        radial = m/m.sum()
        d = dict(radial=radial.tolist(), total_variation=float(.5*abs(radial-fits[label]['radial']).sum()),
                 solar_near_plane=float(w[near_plane].sum()/m.sum()), in_3_13_mass=float(m.sum()),
                 solar_formed_weight=float(m[2]), selected_formed_weight=float(w.sum()),
                 inner3_fraction=float(w[(e[:, 0]<3.) & (abs(e[:, 3])<5.)].sum()/w.sum()),
                 delta_Lz_rms_equivalent_kpc=float(np.sqrt(np.average(lz_change**2, weights=w))),
                 kinematics=k)
        return d, spatial*w[:, None]

    def grouped_resamples(parts):
        rng = np.random.default_rng(239643)
        resamples = []
        for x, *_ in parts:
            scales = np.zeros((a.bootstrap, len(x)))
            _, inv = np.unique(x[:, :2], return_inverse=True, axis=0)
            for j in np.unique(inv):
                idx = np.flatnonzero(inv == j)
                scales[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1./len(idx)), size=a.bootstrap)
            resamples.append(scales)
        return np.concatenate(resamples, axis=1)

    labels = ['old', 'high_3.16–7.94'] + [f'{k}_{d:g}' for k in gaia.AGE_LABELS for d in (0., .15)]
    out, sims = {}, {}
    baseline = models['moderate36']
    factors = grouped_resamples(baseline)
    for name, parts in models.items():
        for sample, nominal in zip(parts, baseline, strict=True):
            np.testing.assert_array_equal(sample[0][:, [0, 1, 2, 10]], nominal[0][:, [0, 1, 2, 10]])
            np.testing.assert_allclose(sample[2].sum(), nominal[2].sum(), atol=1.e-8, rtol=0.)
        x, e, w = parts_for_sample(parts)
        x0 = parts_for_sample(baseline)[0]
        use = np.isin(x[:, 0], TUNED_YEARS)
        solar_birth = use & (x[:, 5] >= 7.) & (x[:, 5] < 9.)
        out[name] = dict(n=len(x), checks=[s[3].tolist() for s in parts],
                         birth_kinematics=gaia.set_stats(x[:, 5:], w*solar_birth, circ_lz),
                         med_abs_birth_r_difference=float(np.median(abs(x[use, 5]-x0[use, 5]))),
                         med_abs_mh_difference=float(np.median(abs(x[use, 3]-x0[use, 3]))), diagnostics={})
        for label in labels:
            d, contributions = masses(x, e, w, label)
            d['by_seed'] = {str(seed): masses(*s[:3], label)[0]
                            for seed, s in zip(a.seeds, parts, strict=True)}
            out[name]['diagnostics'][label] = d
            b = factors @ contributions
            bs = b[:, 2].copy()
            z_moment = factors @ (contributions[:, 2]*abs(e[:, 3]))
            b /= b.sum(axis=1, keepdims=True)
            d['solar_mean_abs_z_mc95'] = np.percentile(z_moment/bs, [2.5, 97.5]).tolist()
            sims[name, label] = b
    for name in models:
        for label in labels:
            b = sims[name, label]
            d = out[name]['diagnostics'][label]
            d['solar_mc95'] = np.percentile(b[:, 2], [2.5, 97.5]).tolist()
            for control in ['moderate36', 'wagg36']:
                if name == control or (control, label) not in sims:
                    continue
                c = sims[control, label]
                bb = fits[label]['radial']
                d[f'versus_{control}'] = dict(
                    solar_change_mc95=np.percentile(b[:, 2]-c[:, 2], [2.5, 97.5]).tolist(),
                    tv_change_mc95=np.percentile(.5*(abs(b-bb).sum(axis=1)-abs(c-bb).sum(axis=1)),
                                                 [2.5, 97.5]).tolist())
    for name, parts in low.items():
        x, e, w = parts_for_sample(parts)
        if 'moderate' in low:
            for s, n in zip(parts, low['moderate'], strict=True):
                np.testing.assert_array_equal(s[0][:, [0, 1, 2, 10]], n[0][:, [0, 1, 2, 10]])
        out[f'low_{name}'] = dict(n=len(x), diagnostics={})
        factors_low = grouped_resamples(parts)
        for label in ('low_2.51–5.01', 'low_5.01–7.94'):
            d, contributions = masses(x, e, w, label)
            local = contributions[:, 2]
            height = (factors_low @ (local*abs(e[:, 3]))) / (factors_low @ local)
            d['solar_mean_abs_z_mc95'] = np.percentile(height, [2.5, 97.5]).tolist()
            d['by_seed'] = {str(seed): masses(*s[:3], label)[0]
                            for seed, s in zip(a.seeds, parts, strict=True)}
            out[f'low_{name}']['diagnostics'][label] = d
    velocity = {}
    if a.sample is not None and a.catalog is not None:
        stars, values, *_ = gaia.read_matches(a.sample, a.catalog)
        obs = gaia.observation(stars, values)
        ages = gaia.AGE_LABELS['target']
        ow = (gaia.observation_selection(stars, cells, ages) & gaia.in_ring(obs, ring)).astype(float)
        oc = gaia.matched_cells(obs, stars['M_H'], ring)
        for dex in (0., .15):
            sets = {}
            eligible = (np.bincount(oc, weights=ow, minlength=8)>=8.)
            for name, parts in models.items():
                x, e, w = parts_for_sample(parts)
                mw = w * gaia.model_selection(x, cells, ages, dex) * gaia.in_ring(e, ring)
                mc = gaia.matched_cells(e, x[:, 3], ring)
                _, _, keep, *_ = gaia.apply_matching(ow, mw, oc, mc)
                eligible &= np.isin(np.arange(8), keep)
                sets[name] = (x, e, mw, mc)
            obs_w = ow * eligible[oc]
            velocity[str(dex)] = dict(cells=np.flatnonzero(eligible).tolist(), coverage=float(obs_w.sum()/ow.sum()),
                                      observation=gaia.set_stats(obs, obs_w, circ_lz), models={})
            for name, (x, e, w, mc) in sets.items():
                _, mw, *_ = gaia.apply_matching(obs_w, w, oc, mc)
                stats = gaia.set_stats(e, mw, circ_lz)
                slices = np.cumsum([len(s[0]) for s in models[name]])[:-1]
                if obs_w.sum() and mw.sum():
                    stats['intervals'] = gaia.bootstrap(
                        obs, obs_w, tuple(np.split(y, slices) for y in (e, w, x[:, :2])),
                        oc, np.split(mc, slices), np.flatnonzero(eligible), circ_lz, draws=a.bootstrap)
                velocity[str(dex)]['models'][name] = stats
    result = dict(seeds=a.seeds, bootstrap=a.bootstrap, growth=GROWTH, fits=fits, models=out, velocity=velocity)
    dest = a.output / 'report.json'
    dest.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(dest)
    for name, d in out.items():
        print(name, d['n'])
        for label in ('old', 'target_0', 'target_0.15', 'high_3.16–7.94', 'low_2.51–5.01', 'low_5.01–7.94'):
            if label not in d['diagnostics']:
                continue
            stats = d['diagnostics'][label]
            print(f'  {label:17} solar={stats["radial"][2]*100:5.1f}%  '
                  f'TV={stats["total_variation"]*100:5.1f}pp  <|z|>={stats["kinematics"]["abs_z"]:.3f} kpc  '
                  f'sigma_R={stats["kinematics"]["sigma_vR"]:5.1f} km/s')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--population', choices=('high', 'low'), default='high')
    p.add_argument('--growth', choices=GROWTH)
    p.add_argument('--imig', type=Path, help='Summarize completed runs against this Imig density FITS file')
    p.add_argument('--sample', type=Path, help='Imig APOGEE sample (optional kinematic comparison)')
    p.add_argument('--catalog', type=Path, help='Directory of local APOGEE DR17 crossmatch partitions')
    p.add_argument('--bootstrap', type=int, default=600)
    p.add_argument('--sr', type=int, default=36)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.imig is not None:
        report(a)
    elif a.growth is not None and (a.population == 'low' or a.baseline is not None):
        integrate(a)
    else:
        p.error('Specify --imig to report or --growth and --baseline to integrate')


if __name__ == '__main__':
    main()
