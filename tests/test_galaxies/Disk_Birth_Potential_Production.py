"""Compare fresh POPKIN births and kick-free orbits to matched Imig profiles.

Runs the production birth sampler over the full default metallicity range.
Select original qDFs, the warmer low-alpha series, or the current source defaults (both warmer sequences).
These are realized tracer catalogues; rare windows can have few solar tracers.
"""

import argparse
import json
import pickle
from pathlib import Path
from time import perf_counter

import numpy as np

from Disk_Birth_Chemistry import inner_disk_mass_factors
from Disk_Birth_Potential_Comparison import kinematics
from Disk_Imig_Chemical_Calibration import CHECK_AGES, density_weights, make_comparison, spatial_integrals
from Disk_Imig_Global_Calibration import CHEM_EDGES, RADII, encode
from Disk_Velocity_Calibration import HEIGHT_LIMIT, RO_KPC, SOLAR_Z, VO_KMS, load_imig, overrides
from Disk_Velocity_Potential_Replay import pieces, replay
from popkin.galaxies.MW.galaxy import MilkyWay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=('original', 'warm_low', 'warm_both'))
    p.add_argument('imig', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--size', type=int, default=3072)
    a = p.parse_args()
    start = perf_counter()
    gal = MilkyWay()
    qdf = None if a.model == 'warm_both' else overrides(1., 0., 1.)
    if a.model == 'warm_low':
        qdf.pop('low_alpha_disk')  # Use the current low-alpha default.
    gal.prepare_birth_sampler(enable_evolving_background=True, qdf_parameters=qdf, seed=79152701)
    prepare_s = perf_counter() - start
    births, wins = gal.sample_population_births(a.size, rng=4959812)
    repeat, _ = pickle.loads(pickle.dumps(gal)).sample_population_births(a.size, rng=4959812)
    np.testing.assert_array_equal(repeat, births)
    window_id = births['window']
    tau_lo = np.array([w.tau_min for w in wins])[window_id]
    tau_hi = np.array([w.tau_max for w in wins])[window_id]
    ages = np.random.default_rng(2123449).uniform(tau_lo, tau_hi)
    locations = np.array([w.origin for w in wins])[window_id]
    phase = np.column_stack([births[x] for x in ('ini_rho', 'ini_vR', 'ini_vT', 'ini_z', 'ini_vz', 'ini_phi')])
    np.testing.assert_array_less(gal.Z[0], births['Z'])
    np.testing.assert_array_less(births['Z'], gal.Z[1])
    if not np.isfinite(phase).all():
        raise RuntimeError('Nonfinite birth phase space')
    phase /= [RO_KPC, VO_KMS, VO_KMS, RO_KPC, VO_KMS, 1.]
    _, _, edges, pots = pieces(True, True, True, None, None)
    integ = perf_counter()
    ends = replay(phase, ages, edges, pots)
    print(a.model, f'prepare {prepare_s:.2f}s, integrate {perf_counter() - integ:.2f}s', flush=True)
    counts = np.bincount(window_id, minlength=len(wins))
    weights = np.array([w.formed_mass for w in wins])[window_id] / counts[window_id]
    rows = np.column_stack([window_id, ages, births['Z'], weights, phase, ends])
    chem = np.eye(len(CHEM_EDGES)+1)[np.searchsorted(CHEM_EDGES,np.log10(births['Z'] / SOLAR_Z))]
    data = load_imig(a.imig)
    amplitude, _ = density_weights(data)
    cap = inner_disk_mass_factors(data) != 1.
    fm, fh = map(np.array, zip(*(spatial_integrals(data, amplitude, cap, lo, hi, HEIGHT_LIMIT, 401)
                                for lo, hi in zip(RADII[:-1], RADII[1:], strict=True)), strict=True))
    masses = {name: sum(w.formed_mass for w in wins if w.origin == name) for name in np.unique(locations)}
    report = dict(prepare_s=prepare_s, n=len(births), mass=masses,
                  max_cdf=max(d.diagnostics['max_cdf_error'] for d in gal._birth_sampler.disks.values()))
    for alpha in ('LOW', 'HIGH'):
        mask = data['ALPHA_M'] == alpha
        pick = locations == f'{alpha.lower()}_alpha_disk'
        variant = {a.model: (rows[pick], window_id[pick], chem[pick])}
        report[alpha] = dict(
            comparison=make_comparison(data[mask], fm[:, mask], fh[:, mask], variant, alpha),
            kinematics={f'{lo:g}–{hi:g}': kinematics(rows[pick], (lo, hi)) for lo, hi in CHECK_AGES[alpha]},
        )
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(json.dumps(report, default=encode, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
