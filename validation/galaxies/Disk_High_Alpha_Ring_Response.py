"""Screen old high-alpha birth-ring changes, then replay with production birth DFs.

Use the model_*.npz from Disk_Imig_Gaia_Kinematics.py (ordered: screen,
holdout). Response matrices reweight fixed tracks and are only diagnostics.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from galpy.potential import MWPotential2014, vcirc
from scipy.optimize import linprog

import Disk_Imig_Gaia_Kinematics as gaia
import Disk_Old_Alpha_Birth_Shift as shift
import Disk_Old_Alpha_Radial_Diagnostics as ref

EPOCHS = ((7., 9.), (9., 11.))
DEX = (0., .15)
SHARE_ALLOWANCE = .005
EDGES = np.array(ref.cfg.milky_way_birth_radius_edges_kpc)
TARGET = ('target', .15)
NAMES = ('3-5', '5-7', '7-9', '9-11', '11-13', '7-9_low_z')
# Only redistribute between supported birth annuli below 10 kpc. The two
# strata split at 5 kpc are grouped together as a 4–6 kpc birth annulus.
ANNULI = np.searchsorted(EDGES, ref.CUTS[:-1], side='right')-1


def observations(imig):
    cells = ref.load_imig(imig)
    cells = cells[(cells['ALPHA_M']=='HIGH') & (cells['MIN_M_H']>=gaia.MIN_MH-1.e-6)]
    amp, _ = shift.density_weights(cells)
    cap = shift.inner_disk_mass_factors(cells) != 1.
    shape = {}
    for name, ages in gaia.AGE_LABELS.items():
        lo, hi = 10.**(np.array(ages)-9.)
        sel = (cells['MIN_AGE']>=lo-.006) & (cells['MAX_AGE']<=hi+.006)
        values = [shift.spatial_integrals(cells[sel], amp[sel], cap[sel], *r, 5., 401)[0].sum()
                  for r in gaia.RINGS]
        values.append(shift.spatial_integrals(cells[sel], amp[sel], cap[sel], 7., 9., .5, 401)[0].sum())
        shape[name] = np.array(values)/sum(values[:5])
    return cells, shape


def default_fractions():
    f = np.array([ref.cfg.milky_way_birth_radial_fractions[ref.SEQ][ep] for ep in EPOCHS])
    return f/f.sum(axis=1, keepdims=True)


def masks(end, solved):
    rings = [solved & gaia.in_ring(end, r) for r in gaia.RINGS]
    return np.array([*rings, rings[2] & (abs(end[:, 3])<.5)])


def birth_groups(rows):
    return np.array([[(lo<=rows[:, 0]) & (rows[:, 0]<hi) & (ANNULI[rows[:, 1].astype(int)]==j)
                      for j in range(len(EDGES)-1)] for lo, hi in EPOCHS])


def selections(model, cells):
    rows, end, mass, solved, _ = model
    return {(name, dex): mass*gaia.model_selection(rows, cells, ages, dex)
            for name, ages in gaia.AGE_LABELS.items() for dex in DEX}


def response(model, cells, fractions):
    rows, end, mass, solved, _ = model
    region = masks(end, solved)
    groups = birth_groups(rows)
    # The fitted qDF realizes the input fractions only approximately. Use
    # the actual library fraction when measuring its response per unit mass.
    group_mass = groups @ mass
    fraction = group_mass/group_mass.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(fraction, fractions, atol=.015, rtol=0.)
    if np.any((fractions[:, :5]>0.) & (fraction[:, :5]==0.)):
        raise ValueError('Missing supported birth annulus in orbit library')
    out = {}
    for key, w in selections(model, cells).items():
        if np.any((w>0.) & ~solved):
            raise ValueError('Missing selected reference orbit')
        radial_mass = region @ w
        binned = (groups*w) @ region.T
        rate = np.divide(binned, fraction[..., None], out=np.zeros_like(binned), where=fraction[..., None]>0.)
        out[key] = (radial_mass, rate)
    return out, fraction


def plan(response, observed, fractions, budget, objective, guarded, *,
         optimize_share=False, allowance=SHARE_ALLOWANCE):
    """Optimize the response of a fixed orbit library per unit mass moved."""
    flows = [(e, j, k) for e, f in enumerate(fractions) for j in range(5) for k in range(5)
             if j != k and min(f[j], f[k])>0.]

    def changes(rate):
        return np.array([rate[e, k]-rate[e, j] for e, j, k in flows]).T

    a, b = [], []
    for e, f in enumerate(fractions):
        a.append([int(ee==e) for ee, _, _ in flows]); b.append(budget)
        for j in range(5):
            a.append([int((ee, jj)==(e, j)) for ee, jj, _ in flows]); b.append(.5*f[j])
    if guarded:
        # Hold the other four rings, and all rings in the adjacent age bins,
        # within their original error + 0.5 percentage points. Include both
        # forms of the age comparison. Share bounds linearize exactly because
        # the aperture mass stays positive. Also prevent fixing the share by
        # reducing the absolute solar-ring formed mass.
        for key, (mass, rate) in response.items():
            v = changes(rate)
            total, dv = mass[:5].sum(), v[:5].sum(axis=0)
            target = observed[key[0]]
            original = mass/total
            for j in range(5):
                if key[0]=='target' and j==2:
                    a.append(-v[j]); b.append(0.)
                    continue
                pad = abs(original[j]-target[j])+allowance
                lo, hi = max(0., target[j]-pad), min(1., target[j]+pad)
                a.extend((v[j]-hi*dv, lo*dv-v[j])); b.extend((hi*total-mass[j], mass[j]-lo*total))
    base, rate = response[TARGET]
    v = changes(rate)
    gain, aperture = v[objective], v[:5].sum(axis=0)
    ratio = base[objective]/base[:5].sum() if optimize_share else 0.
    for _ in range(20):
        result = linprog(ratio*aperture-gain, A_ub=a, b_ub=b, bounds=(0., None), method='highs')
        if not result.success:
            raise RuntimeError(result.message)
        if not optimize_share:
            break
        # Fractional objective: maximize the numerator minus ratio times the
        # denominator, then update the ratio until the residual vanishes.
        new = (base[objective]+gain @ result.x)/(base[:5].sum()+aperture @ result.x)
        if abs(new-ratio)<1.e-10:
            break
        ratio = new
    else:
        raise RuntimeError('Share optimization did not converge')
    delta = np.zeros_like(fractions)
    for (e, j, k), f in zip(flows, result.x, strict=True):
        delta[e, j] -= f
        delta[e, k] += f
    return delta


def predicted(response, delta):
    results = {}
    for (name, dex), (mass, rate) in response.items():
        change = np.einsum('ij,ijk->k', delta, rate)
        parent = mass[:5].sum()
        results[f'{name}_{dex:g}'] = dict(base_mass=mass.tolist(), delta_mass=change.tolist(),
            base_share=(mass/parent).tolist(), share=((mass+change)/(mass+change)[:5].sum()).tolist())
    return results


def screen(args):
    cells, observed = observations(args.imig)
    fractions = default_fractions()
    models = gaia.load_models(args.models)
    if len({m[-1] for m in models}) != len(models):
        raise ValueError('Repeated seed in model library')
    data = {m[-1]: response(m, cells, fractions) for m in models}
    matrices = {k:v[0] for k,v in data.items()}
    train = matrices[models[0][-1]]
    candidates = {}
    for budget in (.03, .06, .12):
        for obj, guarded, share in ((5, False, False), (5, True, False), (2, True, False),
                                    (5, True, True), (2, True, True)):
            group = 'joint_share' if share else ('joint' if guarded else 'free')
            name = f'{NAMES[obj]}_{group}_{budget:g}'
            delta = plan(train, observed, fractions, budget, obj, guarded,
                         optimize_share=share, allowance=args.allowance)
            candidates[name] = dict(delta=delta.tolist(),
                seeds={k: predicted(r, delta) for k, r in matrices.items()})
    return dict(edges=EDGES.tolist(), regions=NAMES, allowance=args.allowance,
                observed={k:v.tolist() for k,v in observed.items()},
                training_seed=models[0][-1], input_fractions=fractions.tolist(),
                realized_birth_fractions={k:v[1].tolist() for k,v in data.items()},
                response={k:{f'{age}_{dex:g}':dict(mass=m.tolist(), rate=r.tolist())
                             for (age,dex),(m,r) in mat.items()} for k,mat in matrices.items()},
                candidates=candidates)


def replay_candidate(args, result):
    cells, _ = observations(args.imig)
    fractions = np.array(result['input_fractions'])+result['candidates'][args.replay]['delta']
    np.testing.assert_allclose(fractions.sum(axis=1), 1.)
    if np.any(fractions<0.):
        raise ValueError('Negative input birth mass fraction')
    original = ref.cfg.milky_way_birth_radial_fractions
    try:
        ref.cfg.milky_way_birth_radial_fractions = deepcopy(original)
        for ep, f in zip(EPOCHS, fractions, strict=True):
            ref.cfg.milky_way_birth_radial_fractions[ref.SEQ][ep] = tuple(f)
        mw = ref.setup('nominal')
        for base, end, mass, solved, key in gaia.load_models(args.models):
            path = args.output.parent/f'{args.replay}_{key}.npz'
            if path.exists():
                raise FileExistsError(path)
            rows, metadata = base.copy(), {}
            formed = {str(y): {'mass': float(base[base[:, 0]==y, 4].sum())}
                      for y in range(7, 11)}
            for ep in EPOCHS:
                rows, meta = shift.sample(rows, mw, int(key), ep, formed)
                metadata[f'{ep[0]:g}-{ep[1]:g}'] = meta
            print(key, metadata, flush=True)
            changed = (rows[:, 0]>=7.) & (rows[:, 0]<11.)
            np.testing.assert_array_equal(rows[~changed], base[~changed])
            end[changed] = 0.
            solved[changed] = False
            mass[changed] = rows[changed, 4]
            selected = np.any([gaia.model_selection(rows, cells, ages, .15)>0.
                               for ages in gaia.AGE_LABELS.values()], axis=0)
            shift.extend_endpoints(rows, end, solved, selected & changed, label=key)
            np.savez_compressed(path, rows=rows, end=end, weight=mass, solved=solved, seed=int(key),
                                metadata=json.dumps(metadata), input_fractions=fractions)
    finally:
        ref.cfg.milky_way_birth_radial_fractions = original


def replay_summary(args):
    cells, observed = observations(args.imig)
    models = gaia.load_models(args.models)
    paths = [args.output.parent/f'{args.compare}_{m[-1]}.npz' for m in models]
    revised = gaia.load_models(paths)
    draws = [shift.bootstrap(rows, int(seed), 1600) for rows, _, _, _, seed in models]
    for old, new in zip(models, revised, strict=True):
        np.testing.assert_array_equal(old[0][:, :3], new[0][:, :3])
        np.testing.assert_array_equal(old[0][:, 10], new[0][:, 10])
        if old[-1] != new[-1]:
            raise ValueError('Paired seed mismatch')
    fit = {}
    mass_draws = {key:[] for key in selections(models[0], cells)}
    for ensemble in (models, revised):
        members = [selections(m, cells) for m in ensemble]
        for key in mass_draws:
            result = []
            for (_, end, _, solved, _), w, d in zip(ensemble, members, draws, strict=True):
                if np.any((w[key]>0.) & ~solved):
                    raise ValueError('Missing selected orbit during replay comparison')
                result.append(d @ (masks(end, solved)*w[key]).T)
            mass_draws[key].append(result)
    for (age, dex), (base, alt) in mass_draws.items():
        comparison = {}
        for k, b, a in zip([m[-1] for m in models]+['pooled'],
                           [*base, np.mean(base, axis=0)], [*alt, np.mean(alt, axis=0)], strict=True):
            bs, ats = b/b[:, :5].sum(axis=1, keepdims=True), a/a[:, :5].sum(axis=1, keepdims=True)
            comparison[k] = dict(base_mass=b[0].tolist(), candidate_mass=a[0].tolist(),
                base_share=bs[0].tolist(), candidate_share=ats[0].tolist(),
                delta_mass_ci=np.percentile((a-b)[1:], [2.5, 97.5], axis=0).tolist(),
                delta_share_ci=np.percentile((ats-bs)[1:], [2.5, 97.5], axis=0).tolist())
        fit[f'{age}_{dex:g}'] = comparison
    report = dict(candidate=args.compare, regions=NAMES, observed={k:v.tolist() for k,v in observed.items()},
                  density=fit, calibration={})
    for m, path in zip(revised, paths, strict=True):
        with np.load(path) as d:
            report['calibration'][m[-1]] = json.loads(str(d['metadata']))
    if args.sample and args.catalog:
        report['kinematics'] = kinematics(args, cells, models, revised)
    output(args.output.parent/f'{args.compare}_comparison.json', report)


def kinematics(args, cells, models, revised):
    stars, values, _, _, _ = gaia.read_matches(args.sample, args.catalog)
    obs = gaia.observation(stars, values)
    gl = np.array([7., 9.])
    lz = gl*vcirc(MWPotential2014, gl/ref.RO_KPC, use_physical=False)*ref.VO_KMS
    target = gaia.AGE_LABELS['target']
    obsel = gaia.observation_selection(stars, cells, target)
    report = {}
    for dex in DEX:
        results = report[f'{dex:g}'] = {}
        for ring in gaia.RINGS[1:4]:
            ow = (obsel & gaia.in_ring(obs, ring)).astype(float)
            oc = gaia.matched_cells(obs, stars['M_H'], ring)
            mixtures = []
            for ensemble in (models, revised):
                end = np.concatenate([m[1] for m in ensemble])
                mh = np.concatenate([m[0][:, 3] for m in ensemble])
                w = np.concatenate([mass*gaia.model_selection(rows, cells, target, dex)*solved
                                    for rows, _, mass, solved, _ in ensemble])/len(ensemble)
                mc = gaia.matched_cells(end, mh, ring)
                w *= gaia.in_ring(end, ring)
                _, _, used, no, nm, _ = gaia.apply_matching(ow, w, oc, mc)
                mixtures.append((end, w, mc, used, no, nm))
            common = np.intersect1d(mixtures[0][3], mixtures[1][3])
            entry = dict(obs_coverage=float(ow[np.isin(oc, common)].sum()/ow.sum()))
            entry['obs'] = gaia.set_stats(obs, ow*np.isin(oc, common), lz)
            for key, (end, w, mc, _, no, nm) in zip(('base', 'candidate'), mixtures, strict=True):
                f = np.divide(no, nm, out=np.zeros_like(no), where=np.isin(np.arange(len(no)), common))
                entry[key] = gaia.set_stats(end, w*f[mc], lz)
                w_near = w*(abs(end[:, 3])<.5)
                # Joint mass bins with no geometry standardization.
                entry[f'{key}_low_z_mass_by_Rg'] = [float(w_near[end[:, 0]*end[:, 2]<lz[0]].sum()),
                    float(w_near[(end[:, 0]*end[:, 2]>=lz[0]) & (end[:, 0]*end[:, 2]<lz[1])].sum()),
                    float(w_near[end[:, 0]*end[:, 2]>=lz[1]].sum())]
            results[f'{ring[0]:g}-{ring[1]:g}'] = entry
    return report


def output(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('imig', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('models', type=Path, nargs='+')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--replay', metavar='CANDIDATE')
    mode.add_argument('--compare', metavar='CANDIDATE')
    parser.add_argument('--allowance', type=float, default=SHARE_ALLOWANCE,
                        help='Allowed increase in absolute share error for the screen (default 0.005)')
    parser.add_argument('--sample', type=Path)
    parser.add_argument('--catalog', type=Path)
    args = parser.parse_args()
    if not 0. <= args.allowance < 1.:
        parser.error('--allowance must be a fraction in [0, 1)')
    if (args.sample is None) != (args.catalog is None):
        parser.error('--sample and --catalog must be given together')
    if args.replay:
        replay_candidate(args, json.loads(args.output.read_text()))
    elif args.compare:
        replay_summary(args)
    else:
        output(args.output, screen(args))


if __name__ == '__main__':
    main()
