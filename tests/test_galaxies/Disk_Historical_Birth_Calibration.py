"""Compare qDFs sampled at birth with a present-potential qDF on identical (age, Z, R)."""

import argparse
from functools import cached_property
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from galpy.potential import evaluateRforces, evaluatezforces

from Disk_Velocity_Calibration import ORBIT_UNITS, RO_KPC, TIME_UNIT_GYR, VO_KMS, overrides
from Disk_Velocity_Potential_Replay import MILD, match_rotation, pieces, replay
from popkin.config import controls_default as controls
from popkin.galaxies.MW.agama_sampling import (
    _DiskPhaseSpaceSampler, _DiskPotential, _derived_seed,
    _fit_guiding_radius_weights, _qdf_distribution_function,
)
from popkin.galaxies.MW.birth_radial import DiskBirthRadialProfile
from popkin.galaxies.MW.birth_sampling import _DISK_R_MIN, _disk_parameters
from popkin.galaxies.MW.potential import _background_parameters


class Snapshot:
    """A frozen axisymmetric background in both Agama and galpy."""

    ro, vo = RO_KPC, VO_KMS

    def __init__(self, age, parameters=MILD):
        self.age = age
        self.parameters = tuple(sorted(_background_parameters(parameters).items()))

    @cached_property
    def model(self):
        return _DiskPotential(self.ro, self.vo, (self.age, self.parameters)).model

    def check_forces(self, background):
        potential, length, speed, _ = self.model
        radius, height = np.meshgrid(np.geomspace(.5, 25., 23), (.1, .4, 1.))
        r, z = radius.ravel(), height.ravel()
        coords = np.column_stack((r, np.zeros_like(r), z)) / length
        scale = self.vo**2 / self.ro * length / speed**2
        opts = dict(t=-self.age / TIME_UNIT_GYR, use_physical=False)
        reference = np.column_stack([f(background, r/self.ro, z/self.ro, **opts)
                                     for f in (evaluateRforces, evaluatezforces)]) * scale
        force = potential.force(coords)[:, [0, 2]]
        error = float(np.max(np.abs(force/reference - 1.)))
        if not np.isfinite(error) or error > .01:
            raise RuntimeError(f'Agama snapshot mismatch at {self.age:g} Gyr: {error:.3g}')
        return error


def run(args):
    import agama

    models = ('snapshot', 'present', 'present_scaled')
    if any(m not in models for m in args.birth):
        raise ValueError(f'Unknown birth model, expected one of {models}')
    if not (0 < args.sr and 0 < args.sz and 0 < args.high_factor):
        raise ValueError('Dispersion multipliers must be positive')
    if any(args.output.with_name(args.output.stem + '_' + name + '.npz').resolve() == args.input.resolve()
           for name in args.birth):
        raise ValueError('Choose a separate output from the input catalogue')
    with np.load(args.input) as npz:
        catalog = npz['rows']
        parent_mask = catalog[:, 0] == (args.alpha == 'high')
        row_id = np.flatnonzero(parent_mask)
        metadata = {key: npz[key] for key in ('strata', 'strata_metadata', 'strata_settings') if key in npz}
    if 'strata' in metadata:
        metadata['strata'] = metadata['strata'][parent_mask]
    rows = catalog[parent_mask].copy()
    if not len(rows):
        raise ValueError('No input tracers for the requested alpha sequence')
    sequence = args.alpha + '_alpha_disk'
    qdf = overrides(args.sz, args.old_slope, args.high_factor)
    selected = [(key, epoch, p) for key, seq, epoch, p in _disk_parameters(qdf) if seq == sequence]
    ref, bg, edges, pots = pieces(True, True, True, MILD, None)
    outputs = {name: rows.copy() for name in args.birth}
    covered = np.zeros(len(rows), dtype=bool)
    snapshots = {}
    diagnostics = []
    start = perf_counter()
    for key, epoch, params in selected:
        select = (rows[:, 1] >= epoch[0]) & (rows[:, 1] < epoch[1])
        if not select.any():
            continue
        if np.any(select & covered):
            raise RuntimeError('Overlapping qDF age windows')
        covered |= select
        if args.alpha == 'low' and epoch[0] > 0.:
            params['sr'] *= args.sr
        fractions = controls.milky_way_birth_radial_fractions[sequence][epoch]
        target = DiskBirthRadialProfile(controls.milky_way_birth_radius_edges_kpc, fractions, params['hr'],
                                        r_min=_DISK_R_MIN, r_max=25.)
        radius = rows[select, 4] * RO_KPC
        age = rows[select, 1]
        for use_snapshot in sorted(set(name == 'snapshot' for name in outputs)):
            snap_age = float(np.mean(epoch)) if use_snapshot else 0.
            if snap_age not in snapshots:
                snapshots[snap_age] = Snapshot(snap_age)
            backend = snapshots[snap_age]
            force_error = backend.check_forces(bg)
            potential, length, speed, _ = backend.model
            df = _qdf_distribution_function(agama, potential, length, speed, RO_KPC, params)
            weight, _, stats = _fit_guiding_radius_weights(
                agama, potential, df, length, target, _derived_seed(args.seed, 100_000 + key*10_000),
                sequence=sequence,
            )
            sampler = _DiskPhaseSpaceSampler(backend, df, params, target.support, 10., weight,
                                             _derived_seed(args.seed, key*10_000))
            phase_seed = args.seed if args.phase_seed is None else args.phase_seed
            phase = sampler.sample(radius, rng=np.random.default_rng(phase_seed + 997*(key+1)))
            initial = rows[select, 4:10].copy()
            initial[:, [3, 1, 2, 4]] = phase / ORBIT_UNITS[[3, 1, 2, 4]]
            diagnostics.append(dict(epoch=epoch, snapshot_age=snap_age, force_error=force_error,
                                    cdf_error=stats['max_cdf_error'], fit_n_eff=stats['effective_sample_size'],
                                    sr=params['sr'], sz=params['sz']))
            for name, dest in outputs.items():
                if (name == 'snapshot') != use_snapshot:
                    continue
                state = initial if name != 'present_scaled' else match_rotation(initial, age, ref, bg, method='scale')[0]
                dest[select, 4:10] = state
                if not args.birth_only:
                    dest[select, 10:16] = replay(state, age, edges, pots)
                else:
                    dest[select, 10:16] = np.nan
            print(sequence, epoch, snap_age, select.sum(), f"CDF error {stats['max_cdf_error']:.3f}",
                  f'{perf_counter()-start:.0f} s', flush=True)
    if not np.all(covered):
        raise RuntimeError('Some input ages have no matching qDF')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, data in outputs.items():
        np.testing.assert_array_equal(data[:, :5], rows[:, :5])
        np.testing.assert_array_equal(data[:, 9], rows[:, 9])
        data[:, 16:] = np.nan  # the original static endpoint used a different qDF draw
        settings = dict(input=str(args.input), alpha=args.alpha, sr=args.sr, sz=args.sz,
                        old_slope=args.old_slope, high_factor=args.high_factor, seed=args.seed,
                        phase_seed=args.phase_seed)
        np.savez_compressed(args.output.with_name(args.output.stem + '_' + name + '.npz'), rows=data,
                            complete=not args.birth_only, phase_complete=True, primary_model=name, settings=json.dumps(settings),
                            snapshot_diagnostics=json.dumps(diagnostics), row_id=row_id, **metadata)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='Output name stem, before model suffix')
    parser.add_argument('--alpha', required=True, choices=('low', 'high'))
    parser.add_argument('--birth', nargs='+', choices=('snapshot', 'present', 'present_scaled'), default=['snapshot'])
    parser.add_argument('--sr', type=float, default=1.)
    parser.add_argument('--sz', type=float, default=2.6)
    parser.add_argument('--old-slope', type=float, default=-.10)
    parser.add_argument('--high-factor', type=float, default=1.75)
    parser.add_argument('--seed', type=int, default=29291122, help='Seed for the qDF calibration')
    parser.add_argument('--phase-seed', type=int, help='Independent seed for conditional phase-space draws')
    parser.add_argument('--birth-only', action='store_true', help='Save the initial phase space without integration')
    run(parser.parse_args())
