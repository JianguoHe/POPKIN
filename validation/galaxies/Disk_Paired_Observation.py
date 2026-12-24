"""Compare observation-matched cells and shared tracers in two disk replays."""

import argparse
import json
from pathlib import Path

import numpy as np
from astropy.io import fits

from Disk_Stratified_Kinematics import FE_EDGES, OFFSETS
from Disk_Velocity_Calibration import (
    HEIGHT_AGES, HEIGHT_LIMIT, HEIGHT_RADII, SOLAR_Z, VELOCITY_DATA,
    age_probability, imig_height_moments, load_imig,
)


def neff(weights):
    squared = weights @ weights
    return float(weights.sum()**2 / squared) if squared else 0.


def measure(weights, values, *, dispersion):
    """Return moments using the last weight axis for tracers."""
    total = weights.sum(axis=-1)[..., None]
    first = (weights @ values) / total
    if dispersion:
        return np.sqrt(np.maximum((weights @ (values**2))/total - first**2, 0.))
    return first


def read_pair(inputs):
    rows, ids, groups = [], [], []
    for path in inputs:
        with np.load(path) as data:
            if not bool(data['complete']):
                raise ValueError(f'Incomplete replay: {path}')
            rows.append(data['rows'])
            ids.append(data['row_id'])
            groups.append(data['strata'])
    np.testing.assert_array_equal(ids[0], ids[1])
    np.testing.assert_array_equal(groups[0], groups[1])
    np.testing.assert_array_equal(rows[0][:, [0, 1, 2, 3, 4, 9]], rows[1][:, [0, 1, 2, 3, 4, 9]])
    if (len(ids[0]) != len(groups[0]) or len(ids[0]) != len(rows[0])
            or len(ids[0]) != len(np.unique(ids[0])) or len(np.unique(rows[0][:, 0])) != 1
            or any(not np.isfinite(data[:, :16]).all() for data in rows)
            or np.any(rows[0][:, 3] <= 0)):
        raise ValueError('Expected complete, positively weighted tracers from one sequence')
    return rows, groups[0]


def bootstrap_factors(mass, strata, size, *, seed=89391):
    """Reweight paired tracers while keeping each birth stratum's mass fixed."""
    rng = np.random.default_rng(seed)
    _, groups = np.unique(strata, return_inverse=True)
    totals = np.bincount(groups, weights=mass)
    factors = rng.exponential(size=(size, len(mass)))
    for row in factors:
        row *= (totals / np.bincount(groups, weights=row*mass))[groups]
    return factors


def compare(weights, values, ages, factors, minimum, *, dispersion, age_window=None):
    eff = [neff(w) for w in weights]
    if min(eff) < minimum:
        return None
    totals = [float(w.sum()) for w in weights]
    common = np.minimum(*weights)
    common_eff = neff(common)
    stats = dict(n_eff=eff, formed_mass=totals,
                 true_age=[float(np.average(ages, weights=w)) for w in weights],
                 common_n_eff=common_eff,
                 common_fractions=[float(common.sum()/mass) for mass in totals])
    if age_window is not None:
        mask = (ages >= age_window[0]) & (ages < age_window[1])
        stats['true_age_in_bin'] = [float(w[mask].sum()/mass) for w, mass in zip(weights, totals)]

    def moments(pair_weights):
        result, samples = [], []
        for w, v in zip(pair_weights, values):
            select = w > 0.
            w, v = w[select], v[select]
            result.append(measure(w, v, dispersion=dispersion))
            if len(factors):
                samples.append(measure(factors[:, select] * w, v, dispersion=dispersion))
        changes = result[1] - result[0]
        interval = np.percentile(samples[1]-samples[0], [16, 84], axis=0).tolist() if samples else None
        return dict(values=np.asarray(result).tolist(), delta=changes.tolist(), mc_68=interval)

    stats['own'] = moments(weights)
    stats['common'] = moments((common, common)) if common_eff >= minimum else None
    return stats


def velocity(rows, strata, sample, scatter, offsets, width, minimum, factors):
    points = np.asarray(json.loads(VELOCITY_DATA.read_text())['rows'])
    code = int(rows[0][0, 0])
    seq = ('LOW', 'HIGH')[code]
    age, zb, mass = rows[0][:, 1:4].T
    fe = np.log10(zb / SOLAR_Z) - offsets[code]
    r = [data[:, 10] for data in rows]
    z = [np.abs(data[:, 13]) for data in rows]
    spatial = [(ri >= 7.5) & (ri < 8.5) & (zi < 2.) for ri, zi in zip(r, z)]
    velocities = [data[:, [11, 14]] for data in rows]
    obs_seq = np.char.upper(np.char.strip(sample['ALPHA_BIN'].astype(str)))
    obs_z = np.abs(sample['GALACTIC_Z'])
    obs_age, obs_fe = sample['AGE'], sample['M_H'] - offsets[code]
    out = []
    fe_edges = FE_EDGES[FE_EDGES >= -.5]  # Mackereth fit -0.5 <= [Fe/H] < 0.5.
    for center in np.unique(points[points[:, 0] == code, 1]):
        obs_v = points[(points[:, 0] == code) & (points[:, 1] == center), 3:]
        if len(obs_v) < 2:
            continue
        lo, hi = center-.75, center+.75
        ages = age_probability(age, lo, hi, scatter)
        obs_base = (obs_seq == seq) & (obs_age >= lo) & (obs_age < hi) & np.isfinite(obs_z)
        cells, support = [], []
        for f0, f1 in zip(fe_edges[:-1], fe_edges[1:]):
            obs_mask = obs_base & (obs_fe >= f0) & (obs_fe < f1)
            if obs_mask.sum() <= 200:
                continue
            median = float(np.median(obs_z[obs_mask]))
            chemistry = (fe >= f0) & (fe < f1)
            base = mass * ages * chemistry
            weights = [base * mask * np.exp(-.5*((zi-median)/width)**2) for zi, mask in zip(z, spatial)]
            contributions = []
            for mask, w in zip(spatial, weights):
                score = np.bincount(strata, weights=w**2)
                leading = np.argsort(score)[-3:][::-1]
                contributions.append(dict(
                    n_geometric=int(np.count_nonzero(chemistry & mask)), n_eff=neff(w),
                    max_weight_fraction=float(w.max()/w.sum()) if w.sum() else None,
                    leading_squared_weight_strata=[[int(k), float(score[k]/score.sum())] for k in leading if score[k] > 0.],
                ))
            support.append(dict(fe_h=[f0, f1], n_obs=int(obs_mask.sum()), n_birth=int(chemistry.sum()),
                                n_birth_in_true_age_bin=int(np.count_nonzero(chemistry & (age >= lo) & (age < hi))),
                                endpoints=contributions))
            cell = compare(weights, velocities, age, factors, minimum, dispersion=True, age_window=(lo, hi))
            if cell is not None:
                cells.append(dict(fe_h=[f0, f1], median_height=median, n_obs=int(obs_mask.sum()), **cell))
        obs = np.percentile(obs_v[:, ::-1], [16, 50, 84], axis=0)
        medians = np.median([c['own']['values'] for c in cells], axis=0).tolist() if len(cells) >= 2 else None
        pooled = compare([mass * ages * mask for mask in spatial], velocities, age, factors,
                         minimum, dispersion=True, age_window=(lo, hi))
        out.append(dict(ages=[lo, hi], obs_percentiles=obs.tolist(), n_obs_cells=len(obs_v),
                        own_medians=medians, pooled=pooled, cells=cells, candidate_support=support))
    return out


def height(rows, density, scatter, minimum):
    seq = ('LOW', 'HIGH')[int(rows[0][0, 0])]
    age, zb, mass = rows[0][:, 1:4].T
    mh = np.log10(zb / SOLAR_Z)
    z = [np.abs(data[:, 13]) for data in rows]
    valid = [(data[:, 10] >= HEIGHT_RADII[0]) & (data[:, 10] < HEIGHT_RADII[1]) & (zi < HEIGHT_LIMIT)
             for data, zi in zip(rows, z)]
    values = [np.column_stack((zi, zi > 1.)) for zi in z]
    out = []
    for lo, hi in zip(HEIGHT_AGES[:-1], HEIGHT_AGES[1:]):
        obs = density[(density['ALPHA_M'] == seq) & (density['AGE'] >= lo) & (density['AGE'] < hi)]
        moments = imig_height_moments(obs)
        if moments is None:
            continue
        total = moments.sum(axis=0)
        joint_moments, model_moments = np.zeros(3), np.zeros((2, 2))
        for cell, moment in zip(obs, moments):
            base = (mass * age_probability(age, cell['MIN_AGE'], cell['MAX_AGE'], scatter)
                    * (mh >= cell['MIN_M_H']) * (mh < cell['MAX_M_H']))
            weights = [base * mask for mask in valid]
            if min(neff(w) for w in weights) < minimum:
                continue
            joint_moments += moment
            model_moments += moment[0] * np.asarray([measure(w, v, dispersion=False)
                                                      for w, v in zip(weights, values)])
        weight = joint_moments[0]
        out.append(dict(ages=[lo, hi], coverage=float(weight/total[0]),
                        observed_full=(total[1:]/total[0]).tolist(),
                        observed_matched=(joint_moments[1:]/weight).tolist() if weight else None,
                        models=(model_moments/weight).tolist() if weight else None))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', nargs=2, type=Path, metavar='REPLAY')
    p.add_argument('--sample', required=True, type=Path)
    p.add_argument('--imig', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--min-neff', type=float, default=15.)
    p.add_argument('--age-scatter', type=float, default=.15)
    p.add_argument('--height-width', type=float, default=.25)
    p.add_argument('--fe-offset', nargs=2, type=float, default=OFFSETS)
    p.add_argument('--bootstrap', type=int, default=256)
    args = p.parse_args()
    if (not np.all(np.isfinite([args.min_neff, args.age_scatter, args.height_width, *args.fe_offset]))
            or args.min_neff < 2 or args.age_scatter < 0 or args.height_width <= 0 or args.bootstrap < 0):
        p.error('Invalid sample threshold, age scatter, height width, offsets or bootstrap count')
    rows, strata = read_pair(args.inputs)
    factors = bootstrap_factors(rows[0][:, 3], strata, args.bootstrap)
    sample, density = fits.getdata(args.sample, 1), load_imig(args.imig)
    result = dict(models=[p.stem for p in args.inputs], tracers=len(strata), min_neff=args.min_neff,
                  age_scatter=args.age_scatter, height_width=args.height_width, fe_offset=args.fe_offset,
                  bootstrap=args.bootstrap, height=height(rows, density, args.age_scatter, args.min_neff),
                  velocity=velocity(rows, strata, sample, args.age_scatter, args.fe_offset,
                                    args.height_width, args.min_neff, factors))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
