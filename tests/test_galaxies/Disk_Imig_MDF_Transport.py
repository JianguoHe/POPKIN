"""Separate birth chemistry from radial transport in the Imig MDF comparison.

Replay the same historical-qDF tracers, keeping the global MDF, birth coupling,
and formed-mass weights fixed. The published density fits are compared in the
same present-day age, radius, height, and abundance intervals as Figure 9(f).
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtri

from Disk_Birth_Chemistry import inner_disk_mass_factors
from Disk_Candidate_Calibration import match_slope
from Disk_Imig_Chemical_Calibration import density_weights, qdf_profile, spatial_integrals
from Disk_Imig_Global_Calibration import (
    CHEM_EDGES, RADII, age_and_chemistry_cells, chemical_cell_indices, encode, mark, normalize, species,
)
from Disk_Imig_MDF_Sensitivity import chemistry_probabilities
from Disk_Velocity_Calibration import HEIGHT_LIMIT, ORBIT_UNITS, RO_KPC, VO_KMS, load_imig, overrides
from Disk_Velocity_Potential_Replay import pieces, replay
from popkin.config import controls_default as controls
from popkin.galaxies.MW.birth_chemistry import metallicity_marginal
from popkin.galaxies.MW.birth_sampling import _disk_parameters


AGES = (2.51, 5.01)
RINGS = np.r_[0., RADII, np.inf]
CENTERS = np.r_[CHEM_EDGES[0]-.05, (CHEM_EDGES[:-1]+CHEM_EDGES[1:])/2., CHEM_EDGES[-1]+.05]
RICH = CENTERS >= .2
COARSE_MDF = np.column_stack((CENTERS < 0., (CENTERS >= 0.) & ~RICH, RICH))


def reference(imig):
    data = load_imig(imig)
    amplitude, _ = density_weights(data)
    cap = inner_disk_mass_factors(data) != 1.
    low = data['ALPHA_M'] == 'LOW'
    cells = data[low]
    fits = [spatial_integrals(cells, amplitude[low], cap[low], a, b, HEIGHT_LIMIT, 401)
            for a, b in zip(RADII[:-1], RADII[1:], strict=True)]
    md, mh = map(np.array, zip(*fits, strict=True))
    keep = age_and_chemistry_cells(cells, AGES, False)
    found = species(cells, keep, md, mh)
    # For the budget only: the density model is extrapolated in both the
    # inner and outer complements. The MDF comparison still uses 3–13 kpc.
    matrix = np.array([
        spatial_integrals(cells[keep], amplitude[low][keep], cap[low][keep], a, b, HEIGHT_LIMIT, 3001)[0]
        for a, b in ((0., 3.), (3., 13.), (13., 30.))
    ])
    rich = RICH[chemical_cell_indices(cells[keep])]
    found['extended_budget'] = dict(radial=normalize(matrix.sum(axis=1)),
                                    rich_fraction_by_ring=matrix[:, rich].sum(axis=1)/matrix.sum(axis=1),
                                    global_rich_fraction=matrix[:, rich].sum()/matrix.sum())
    return cells[keep], found


def birth_chemistry(rows, cells, settings):
    import agama

    chemistry = np.zeros((len(rows), len(CENTERS)))
    active_count = 0
    for key, seq, epoch, pars in _disk_parameters(overrides(**settings['qdf'])):
        if seq != 'low_alpha_disk':
            continue
        active = (rows[:, 1] >= epoch[0]) & (rows[:, 1] < epoch[1])
        if not active.any():
            continue
        radial = qdf_profile(agama, key, seq, epoch, pars, historic=True, seed=settings['df_seed'])
        r = rows[active, 4]*RO_KPC
        rank = ndtri(np.clip(radial.cdf(r), np.finfo(float).eps, 1.-np.finfo(float).eps))
        global_mdf = metallicity_marginal(seq, np.mean(epoch))
        gradient = controls.milky_way_birth_metallicity_gradients[seq][epoch]
        conditional, _ = match_slope(global_mdf, radial, gradient)
        chemistry[active] = chemistry_probabilities(conditional, rank)
        active_count += active.sum()
    if active_count != len(rows):
        raise ValueError('Tracer ages extend beyond the chemistry windows')
    time = mark(rows[:, 1], np.column_stack((cells['MIN_AGE'], cells['MAX_AGE'])), 0.)
    support = time @ np.eye(len(CENTERS))[chemical_cell_indices(cells)]
    return chemistry*support


def summarize(rows, mass, ends, obs):
    birth = rows[:, 4:10]*ORBIT_UNITS
    init_ring = np.searchsorted(RINGS, birth[:, 0], side='right')-1
    end_ring = np.searchsorted(RINGS, ends[:, 0], side='right')-1
    selected = np.abs(ends[:, 3]) < HEIGHT_LIMIT
    membership = selected[:, None] & (end_ring[:, None] == np.arange(len(RINGS)-1))
    birth_membership = (init_ring[:, None] == np.arange(len(RINGS)-1)).astype(float)
    hist = membership.T @ mass
    mdf = normalize(hist)[1:-1]
    radial = normalize(hist[1:-1].sum(axis=1))
    transport = (birth_membership.T @ (membership*mass.sum(axis=1)[:, None])).T
    rich_transport = (birth_membership.T @ (membership*mass[:, RICH].sum(axis=1)[:, None])).T
    # Express delta Lz in kpc using a fixed speed. This removes apparent guiding
    # radius evolution simply because the circular-speed curve itself changes.
    delta_lz = (ends[:, 0]*ends[:, 2] - birth[:, 0]*birth[:, 2])/VO_KMS
    current_solar = membership[:, 3]
    solar_mass = mass[current_solar].sum(axis=1)
    total_mass = mass.sum()
    capture = hist[1:-1].sum() / total_mass
    inner = hist[0].sum() / total_mass
    outer = hist[-1].sum() / total_mass
    rich_global = mass[:, RICH].sum() / total_mass
    rich_target = obs['radial'] @ obs['mdf'][:, RICH].sum(axis=1)
    rich_required_elsewhere = rich_global - capture*rich_target
    budget = dict(
        radial_mass_fraction=[inner, capture, outer],
        out_of_height_selection=float(1. - (inner + capture + outer)),
        rich_global=rich_global,
        rich_in_aperture=hist[1:-1, :][:, RICH].sum()/hist[1:-1].sum(),
        rich_needed_outside_aperture=rich_required_elsewhere/(1.-capture),
        # Allow every inner or vertically unselected tracer to be rich to
        # bound the amount of rich mass that would have to be in the outer disk.
        min_outer_rich_fraction=max(0., (rich_required_elsewhere - (1.-capture-outer))/outer),
    )
    return dict(
        budget=budget, mdf=mdf, coarse_mdf=mdf @ COARSE_MDF, mean_mh=mdf @ CENTERS,
        radial=radial, radial_tv=.5*np.abs(radial-obs['radial']).sum(),
        mdf_tv=.5*np.abs(mdf-obs['mdf']).sum(axis=1),
        birth_source_fraction=normalize(transport),
        rich_birth_source_fraction=normalize(rich_transport),
        rich_fraction_from_each_birth_source=np.divide(rich_transport, transport,
            where=transport > 0., out=np.zeros_like(transport)),
        rich_mass_share_by_final_ring=normalize(hist[1:-1, :][:, RICH].sum(axis=1)),
        rms_delta_lz_over_vo_solar=np.sqrt(np.average(delta_lz[current_solar]**2, weights=solar_mass)),
        solar_effective_tracers=solar_mass.sum()**2/(solar_mass @ solar_mass),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--imig', type=Path, required=True)
    ap.add_argument('--replay', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--cached-only', action='store_true', help='Analyze only birth and stored full-orbit endpoints')
    args = ap.parse_args()
    cells, obs = reference(args.imig)
    settings = json.loads((args.replay/'settings_low.json').read_text())
    with np.load(args.replay/'low_nominal.npz') as saved:
        rows = saved['rows']
    rows = rows[(rows[:, 1] >= AGES[0]) & (rows[:, 1] < AGES[1])]
    mass = birth_chemistry(rows, cells, settings)*rows[:, 3, None]
    # The tabulated metallicity support spans this age group in the replay.
    np.testing.assert_allclose(mass.sum(axis=1), rows[:, 3], rtol=1e-12, atol=1e-7)

    result = dict(ages_gyr=AGES, radial_edges_kpc=RADII, n=len(rows),
                  observation=dict(obs, coarse_mdf=obs['mdf'] @ COARSE_MDF,
                      rich_mass_share_by_final_ring=normalize(obs['annulus_mass']*obs['mdf'][:, RICH].sum(axis=1))),
                  models={})
    track = dict(birth=rows[:, 4:10]*ORBIT_UNITS, full=rows[:, 10:16])
    config = settings['force_model']
    if config['spiral'] != json.loads(json.dumps(controls.milky_way_spiral_parameters)):
        raise ValueError('Replaying this catalogue requires matching spiral settings')
    variants = () if args.cached_only else (('growth', False, False), ('bar', True, False), ('spiral', False, True))
    for model, bar, spiral in variants:
        t = perf_counter()
        _, _, boundaries, potentials = pieces(True, bar, spiral, config['evolving'], config['bar'])
        track[model] = replay(rows[:, 4:10], rows[:, 1], boundaries, potentials)
        print(f'{model} replay: {perf_counter()-t:.1f} s', flush=True)
    for name, end in track.items():
        r = summarize(rows, mass, end, obs)
        result['models'][name] = r
        print(name, 'TV', np.round(r['mdf_tv'], 3), 'mean', np.round(r['mean_mh'], 3),
              'radial share', np.round(r['radial'], 3), 'dlz/vc solar', r['rms_delta_lz_over_vo_solar'], flush=True)
    args.output.write_text(json.dumps(result, default=encode, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
