"""Sample weighted disk tracers by true age, chemistry and birth radius."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from Disk_Velocity_Calibration import RO_KPC, SOLAR_Z, overrides
from popkin.galaxies.MW.birth_chemistry import YoungDiskMetallicity
from popkin.galaxies.MW.birth_sampling import _DONOR_KEY, _disk_key
from popkin.galaxies.MW.galaxy import MilkyWay

FE_EDGES = np.arange(-6, 6) / 10.
OFFSETS = (.03, .16)
RADIAL_EDGES = np.array([0., 2.5, 4.5, 6., 7., 9., 11., 15., 25.001])
# Nonzero allocation also at radii with low chance of entering the solar annulus.
RADIAL_ALLOCATION = np.array([.08, .15, .18, .19, .28, .25, .13, .07])


def parent_coordinates(cohort, prepared, bounds, count, rng):
    marginal = cohort.marginal
    if isinstance(marginal, YoungDiskMetallicity):
        return marginal.sample_births(count, rng, *bounds)
    Z = marginal.sample_metallicity(count, rng, *bounds)
    quantile = marginal.sample_conditional_quantile(np.log10(Z / SOLAR_Z), rng, count)
    key = _disk_key(cohort.code, cohort.epoch_id)
    profile = prepared.donor_profile if key == _DONOR_KEY else prepared.disks[key].radial_profile
    return Z, profile.ppf(quantile)


def stratified_births(galaxy, code, *, n, pool, seed, age_range=None):
    """Return weighted parent draws, retaining the correct disk mass at donor ages."""
    rows, strata, catalog = [], [], []
    zlo, zhi = galaxy.Z
    domain = np.log10([zlo/SOLAR_Z, zhi/SOLAR_Z])
    m_edges = np.r_[domain[0], FE_EDGES + OFFSETS[code], domain[1]]
    m_edges = np.unique(np.clip(m_edges, *domain))
    prepared = galaxy._birth_sampler
    for cohort in galaxy._birth_cohorts:
        if cohort.code != code:
            continue
        win = cohort.window
        age0 = int(win.tau_min)
        if age_range is not None and not age_range[0] <= age0 < age_range[1]:
            continue
        # True-age tails still enter the apparent-age comparison with positive support.
        age_factor = (1. if 5 <= age0 < 10 else .36) if code else (1. if age0 < 6 else .25)
        rng = np.random.default_rng(np.random.SeedSequence([seed, code, age0]))
        transfer = prepared.transfer if len(cohort.output_windows) == 2 else None
        edges = np.union1d(RADIAL_EDGES, transfer.edges) if transfer is not None else RADIAL_EDGES
        midpoints = (edges[:-1] + edges[1:]) / 2.
        original_band = np.searchsorted(RADIAL_EDGES, midpoints, side='right') - 1
        radial_allocation = RADIAL_ALLOCATION[original_band] * np.diff(edges) / np.diff(RADIAL_EDGES)[original_band]
        accepted_mass = 0.
        for j, (lo, hi) in enumerate(zip(m_edges[:-1], m_edges[1:])):
            fraction = float(cohort.marginal.probability_between(lo, hi))
            if fraction <= 0.:
                continue
            mass = win.unrestricted_formed_mass * fraction
            bounds = SOLAR_Z * 10.**np.array([lo, hi])
            Z, R = parent_coordinates(cohort, prepared, bounds, pool, rng)
            ring = np.searchsorted(edges, R, side='right') - 1
            if np.any((ring < 0) | (ring >= len(radial_allocation))):
                raise RuntimeError('Birth radius outside stratification support')
            tail_factor = .6 if j in (0, len(m_edges)-2) else 1.
            for k, radial_factor in enumerate(radial_allocation):
                ix = np.flatnonzero(ring == k)
                if not len(ix):
                    continue
                draws = min(len(ix), max(2, round(n*age_factor*radial_factor*tail_factor)))
                chosen = rng.choice(ix, draws, replace=False)
                w = np.full(draws, mass*(len(ix)/pool)/draws)
                if transfer is not None:
                    # The assignment probability is constant inside this subannulus.
                    w *= 1. - transfer.take[transfer.ring(midpoints[k])]
                age = rng.uniform(win.tau_min, win.tau_max, draws)
                phi = rng.uniform(-np.pi, np.pi, draws)
                data = np.full((draws, 22), np.nan)
                data[:, [0, 1, 2, 3, 4, 9]] = np.column_stack(
                    (np.full(draws, code), age, Z[chosen], w, R[chosen]/RO_KPC, phi))
                keep = w > 0.
                if not keep.any():
                    continue
                ident = len(catalog)
                rows.append(data[keep])
                strata.append(np.full(keep.sum(), ident, dtype=int))
                catalog.append(dict(age=age0, m_h=[lo, hi], r=edges[k:k+2].tolist(),
                                    proposals=len(ix), retained=int(keep.sum()), mass=float(w.sum())))
                accepted_mass += w.sum()
        target = sum(w.formed_mass for w in cohort.output_windows if w.origin != 'bulge')
        print(f'{age0:2d} Gyr: formed mass {accepted_mass:.7g} / {target:.7g} Msun', flush=True)
        if not np.isclose(accepted_mass, target, rtol=.02, atol=1.e-7):
            raise RuntimeError(f'Unbalanced birth mass at {age0} Gyr: {accepted_mass:g} vs {target:g}')
    return np.concatenate(rows), np.concatenate(strata), catalog


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--alpha', required=True, choices=('low', 'high'))
    p.add_argument('--n', type=int, default=230, help='Density of the allocation per age and chemistry cell')
    p.add_argument('--pool', type=int, help='Parent draws per chemistry cell (default: low 4000, high 16000)')
    p.add_argument('--seed', type=int, default=716221)
    p.add_argument('--cdf-seed', type=int, help='Keep the radial calibration fixed across independent draws')
    p.add_argument('--age-range', nargs=2, type=int, metavar=('MIN', 'MAX'),
                   help='Restrict to these complete one-Gyr true birth windows')
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    pool = (16000 if a.alpha == 'high' else 4000) if a.pool is None else a.pool
    cdf_seed = a.seed if a.cdf_seed is None else a.cdf_seed
    if min(a.n, pool, a.seed, cdf_seed) < 1 or pool < a.n:
        p.error('Use positive sample counts and seed, with pool >= n')
    if a.age_range is not None and not (3 if a.alpha == 'high' else 0) <= a.age_range[0] < a.age_range[1] <= 13:
        p.error('Select an increasing integer age interval inside the modeled sequence')
    t = perf_counter()
    galaxy = MilkyWay()
    # Calibrate the radial CDF once, and then keep (R, metallicity) fixed across DF comparisons.
    galaxy.prepare_birth_sampler(qdf_parameters=overrides(2.9, -.10, 1.75), seed=cdf_seed)
    rows, index, catalog = stratified_births(galaxy, int(a.alpha == 'high'), n=a.n, pool=pool, seed=a.seed,
                                            age_range=a.age_range)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    settings = dict(alpha=a.alpha, n=a.n, pool=pool, seed=a.seed, cdf_seed=cdf_seed, age_range=a.age_range, Z=galaxy.Z)
    np.savez_compressed(a.output, rows=rows, strata=index, strata_metadata=json.dumps(catalog),
                        strata_settings=json.dumps(settings), complete=True)
    print(a.alpha, len(rows), len(catalog), f'{perf_counter()-t:.1f}s', flush=True)


if __name__ == '__main__':
    main()
