"""Replay identical disk births with controlled changes to the orbit model."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from galpy.orbit import Orbit
from galpy.potential import (
    MWPotential2014, MiyamotoNagaiPotential, TimeDependentAmplitudeWrapperPotential,
    evaluateRforces,
)
from galpy.util._load_extension_libs import load_libgalpy
from numba.extending import register_jitable

from Disk_Velocity_Calibration import ORBIT_UNITS, RO_KPC, TIME_UNIT_GYR, VO_KMS
from popkin.config.controls_default import (
    milky_way_bar_parameters, milky_way_evolving_background_parameters,
)
from popkin.galaxies.MW.potential import galactic_orbit_potentials


# Interventions, not fitted Galactic histories. All have the same axisymmetric
# force today. The mild history raises only the early disk and halo amplitudes.
MILD = dict(disk_initial_mass_fraction=.45, halo_initial_amplitude_fraction=.65)
STRONG = dict(disk_initial_mass_fraction=.20, halo_initial_amplitude_fraction=.40)
LATE = dict(growth_gyr=(6., 5.), thickening_gyr=(5., 4.))
MODELS = {
    "growth": (True, False, False, STRONG, None),
    "growth_bar": (True, True, False, STRONG, None),
    "growth_spiral": (True, False, True, STRONG, None),
    "full": (True, True, True, STRONG, None),
    "mild_growth": (True, False, False, MILD, None),
    "mild_full": (True, True, True, MILD, None),
    "full_relative_bar": (True, True, True, STRONG, None, True),
    "mild_relative_bar": (True, True, True, MILD, None, True),
    "weak_bar": (True, True, True, STRONG, {"force_ratio": .10}),
    "late_bar": (True, True, True, STRONG, LATE),
    "static_bar_spiral": (False, True, True, None, None),
}


def match_rotation(initial, age, reference, background, *, method="shift"):
    """Adjust vT to the local circular speed while keeping all other coordinates."""
    shifted = initial.copy()
    r = initial[:, 0]
    vc_now = np.sqrt(-r * evaluateRforces(reference, r, 0., use_physical=False))
    force_then = np.array([evaluateRforces(background, radius, 0., t=t, use_physical=False)
                           for radius, t in zip(r, -age / TIME_UNIT_GYR)])
    vc_then = np.sqrt(-r * force_then)
    ratio = vc_then / vc_now
    if method == "shift":
        shifted[:, 2] += vc_then - vc_now
    elif method == "scale":
        shifted[:, 2] *= ratio  # sign-preserving sensitivity check
    else:
        raise ValueError(f"Unknown rotation adjustment: {method}")
    return shifted, ratio


# Use one midplane reference inside the bar, independent of the tracer sample.
BAR_REFERENCE_KPC = 4.0


@register_jitable
def _smooth_growth(t, start, end):
    if t <= start:
        return 0.
    if t >= end:
        return 1.
    x = 2. * (t - start) / (end - start) - 1.
    return .5 + x * (15. + x*x * (-10. + 3. * x*x)) / 16.


def relative_bar_gain(bg_parameters):
    """Return the exact background force ratio at the fixed midplane anchor."""
    p = {**milky_way_evolving_background_parameters, **(bg_parameters or {})}
    bulge, disk, halo = MWPotential2014
    compact = MiyamotoNagaiPotential(amp=disk._amp, a=p['compact_disk_scale_kpc'] / RO_KPC,
                                    b=disk._b)
    r = BAR_REFERENCE_KPC / RO_KPC
    b, d, c, h = [float(evaluateRforces(pot, r, 0., use_physical=False))
                  for pot in (bulge, disk, compact, halo)]
    today = b + d + h
    start = -p['growth_start_gyr'] / TIME_UNIT_GYR
    split = -p['halo_break_gyr'] / TIME_UNIT_GYR
    d0, h0, h1 = (float(p[k]) for k in ('disk_initial_mass_fraction',
                  'halo_initial_amplitude_fraction', 'halo_break_amplitude_fraction'))

    def gain(t):
        # Scalar closure: galpy can compile this to a native callback via Numba.
        if t >= 0.:
            return 1.
        s = _smooth_growth(t, start, 0.)
        disk_force = (d0 + (1. - d0) * s) * (c + (d - c) * s)
        halo_force = h * (h0 + (h1 - h0) * _smooth_growth(t, start, split)
                          + (1. - h1) * _smooth_growth(t, split, 0.))
        return (b + disk_force + halo_force) / today

    return gain


def pieces(evolving, bar, spiral, bg_parameters, bar_parameters, relative_bar=False):
    # Avoid evaluating the bar quadrature in the parts of the clock where its
    # amplitude is identically zero. No force term or angular phase changes.
    options = dict(enable_evolving_background=evolving, evolving_background_parameters=bg_parameters,
                   enable_spiral=spiral)
    reference, base = galactic_orbit_potentials(**options)
    _, background = galactic_orbit_potentials(enable_evolving_background=evolving,
                                             evolving_background_parameters=bg_parameters)
    if not bar:
        return reference, background, (), (base,)
    _, bar_pot = galactic_orbit_potentials(enable_bar=True, bar_parameters=bar_parameters)
    thin, thick = list(bar_pot)[len(reference):]
    params = {**milky_way_bar_parameters, **(bar_parameters or {})}
    times = tuple(-tau / TIME_UNIT_GYR for tau in (params['growth_gyr'][0], *params['thickening_gyr']))
    both = thin + thick
    if relative_bar and evolving:
        gain = relative_bar_gain(bg_parameters)
        thin, both, thick = (TimeDependentAmplitudeWrapperPotential(A=gain, pot=pot)
                             for pot in (thin, both, thick))
    return reference, background, times, (base, base + thin, base + both, base + thick)


def replay(initial, ages, boundaries, potentials, *, rtol=1e-7, atol=1e-9):
    if not load_libgalpy()[1] or not all(pot.hasC for pot in potentials):
        raise RuntimeError('galpy C extension and C-compatible potentials are required')
    start = -ages / TIME_UNIT_GYR
    state = initial.copy()
    for lo, hi, pot in zip((-np.inf, *boundaries), (*boundaries, 0.), potentials):
        indices = np.flatnonzero(start < hi)
        for i in range(0, len(indices), 1024):
            idx = indices[i:i+1024]
            times = np.column_stack((np.maximum(start[idx], lo), np.full(len(idx), hi)))
            orbit = Orbit(state[idx], ro=RO_KPC, vo=VO_KMS)
            orbit.integrate(times, pot, method='dop853_c', rtol=rtol, atol=atol, progressbar=False)
            state[idx] = orbit.getOrbit()[:, -1, :]
    if not np.all(np.isfinite(state)):
        raise RuntimeError('Nonfinite orbit endpoints')
    return state * ORBIT_UNITS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sample', type=Path)
    p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--output', type=Path, required=True)
    rot = p.add_mutually_exclusive_group()
    rot.add_argument('--match-rotation', action='store_const', dest='rotation', const='shift',
                     help='Add the local birth-minus-present circular speed')
    rot.add_argument('--scale-rotation', action='store_const', dest='rotation', const='scale',
                     help='Multiply by the birth-to-present circular-speed ratio')
    p.add_argument('--alpha', choices=['low', 'high'])
    p.add_argument('--rtol', type=float, default=1e-7)
    p.add_argument('--atol', type=float, default=1e-9)
    a = p.parse_args()
    if a.output.resolve() == a.sample.resolve():
        p.error('Use different input and output files')
    if any(not np.isfinite(value) or not 0. < value < 1. for value in (a.rtol, a.atol)):
        p.error('Integration tolerances must be finite and between zero and one')
    t = perf_counter()
    with np.load(a.sample) as f:
        saved = {key: f[key] for key in f.files}
    raw = saved['rows']
    if "original_vT" in saved:
        p.error("Use original birth samples to avoid applying the shift twice")
    if a.alpha is not None:
        raw = raw[raw[:, 0] == (a.alpha == 'high')]
    if not len(raw):
        p.error("No tracers selected")
    rows = raw.copy()
    reference, bg, boundaries, pots = pieces(*MODELS[a.model])
    initial, age = rows[:, 4:10], rows[:, 1]
    if a.rotation:
        candidate, vc_ratio = match_rotation(initial, age, reference, bg, method=a.rotation)
        saved['vc_birth_over_today'] = vc_ratio
        saved['original_vT'] = initial[:, 2].copy()
        rows[:, 4:10] = candidate
        initial = candidate
    rows[:, 10:16] = replay(initial, age, boundaries, pots, rtol=a.rtol, atol=a.atol)
    suffix = {None: '', 'shift': '_matched', 'scale': '_scaled'}[a.rotation]
    saved.update(rows=rows, primary_model=a.model + suffix)
    saved['replay_settings'] = json.dumps(dict(
        model=a.model, alpha=a.alpha, rotation=a.rotation, rtol=a.rtol, atol=a.atol,
        relative_bar_anchor_kpc=BAR_REFERENCE_KPC if len(MODELS[a.model]) > 5 else None,
    ))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('wb') as f:
        np.savez_compressed(f, **saved)
    print(a.model, a.rotation, len(rows), f'{perf_counter()-t:.1f} s', flush=True)


if __name__ == '__main__':
    main()
