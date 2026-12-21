"""Milky Way orbit potentials and the present-day velocity reference."""

from collections.abc import Mapping
from functools import lru_cache, reduce
from operator import add
from numbers import Integral, Real

import numpy as np
from galpy.potential import (
    DehnenSmoothWrapperPotential, GaussianAmplitudeWrapperPotential, KeplerPotential,
    MWPotential2014, MiyamotoNagaiPotential, SoftenedNeedleBarPotential, SpiralArmsPotential,
    evaluateRforces, evaluatephitorques,
)
from galpy.util import conversion
from galpy.util._load_extension_libs import load_libgalpy

from popkin.config import controls_default


RO_KPC = 8.0
VO_KMS = 220.0
TIME_UNIT_GYR = conversion.time_in_Gyr(VO_KMS, RO_KPC)


def _parameters(defaults, overrides):
    if overrides is None:
        return defaults.copy()
    if not isinstance(overrides, Mapping) or set(overrides) - defaults.keys():
        raise ValueError(f"Expected a dictionary with keys from {tuple(defaults)}")
    return {**defaults, **overrides}


def _positive(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and np.isfinite(value) and value > 0


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and np.isfinite(value)


def _time_window(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 2 or not all(map(_finite, value))
            or not 0 <= value[1] < value[0] <= controls_default.MILKY_WAY_AGE):
        raise ValueError("Bar windows must be (older, younger) lookback times in Gyr")
    return tuple(value)


@lru_cache(maxsize=2)
def _axisymmetric_orbit_reference(enable_smbh):
    if enable_smbh:
        return MWPotential2014 + KeplerPotential(amp=4e6 / conversion.mass_in_msol(VO_KMS, RO_KPC))
    return MWPotential2014


def _smooth(potential, window, *, decay=False, amp=1.0):
    older, younger = window
    return DehnenSmoothWrapperPotential(pot=potential, tform=-older / TIME_UNIT_GYR,
                                       tsteady=(older - younger) / TIME_UNIT_GYR, decay=decay, amp=amp)


@lru_cache(maxsize=8)
def _background_components(compact_disk_scale_kpc):
    bulge, disk, halo = MWPotential2014
    compact = MiyamotoNagaiPotential(amp=disk._amp, a=compact_disk_scale_kpc / RO_KPC, b=disk._b)
    return bulge, disk, halo, compact


@lru_cache(maxsize=8)
def _evolving_background(growth_start_gyr, halo_break_gyr, disk_initial_mass_fraction,
                         halo_initial_amplitude_fraction, halo_break_amplitude_fraction,
                         compact_disk_scale_kpc):
    bulge, disk, halo, compact = _background_components(compact_disk_scale_kpc)
    window = (growth_start_gyr, 0.)
    # Transfer mass between two fixed, equally normalized profiles while
    # growing their combined mass. Keep the present-day bulge and halo shape.
    disk_shape = _smooth(compact, window, decay=True) + _smooth(disk, window)
    disk_growth = (disk_initial_mass_fraction * disk_shape
                   + _smooth(disk_shape, window, amp=1. - disk_initial_mass_fraction))
    early_halo = (halo_initial_amplitude_fraction * halo
                  + _smooth(halo, (growth_start_gyr, halo_break_gyr),
                            amp=halo_break_amplitude_fraction - halo_initial_amplitude_fraction))
    halo_growth = early_halo + _smooth(halo, (halo_break_gyr, 0.), amp=1. - halo_break_amplitude_fraction)
    return bulge + disk_growth + halo_growth


def _background_parameters(overrides):
    p = _parameters(controls_default.milky_way_evolving_background_parameters, overrides)
    start, halo_break = p["growth_start_gyr"], p["halo_break_gyr"]
    if not (_positive(halo_break) and _positive(start) and halo_break < start <= controls_default.MILKY_WAY_AGE):
        raise ValueError("Background growth requires 0 < halo_break_gyr < growth_start_gyr <= Galactic age")
    disk_fraction = p["disk_initial_mass_fraction"]
    halo_initial = p["halo_initial_amplitude_fraction"]
    halo_at_break = p["halo_break_amplitude_fraction"]
    if not (_finite(disk_fraction) and 0. <= disk_fraction <= 1.):
        raise ValueError("disk_initial_mass_fraction must be between 0 and 1")
    if not (_finite(halo_initial) and _finite(halo_at_break) and 0. <= halo_initial <= halo_at_break <= 1.):
        raise ValueError("Halo amplitude fractions must satisfy 0 <= initial <= break <= 1")
    compact_scale = p["compact_disk_scale_kpc"]
    if not _positive(compact_scale):
        raise ValueError("compact_disk_scale_kpc must be positive and finite")
    return {name: float(value) for name, value in p.items()}


def _background_for_integration(overrides):
    return _evolving_background(**_background_parameters(overrides))


def _growth_fraction(tau, older, younger):
    """The Dehnen wrapper's quintic ramp, expressed in lookback time."""
    x = np.clip((older - tau) / (older - younger), 0., 1.)
    return x**3 * (10. - 15. * x + 6. * x*x)


def _background_at_age(tau, parameters):
    """Freeze the smooth axisymmetric background, omitting all perturbers.

    Parameters are the same resolved settings used by the orbit integrator.
    Return static components so Agama can construct an action finder.
    """
    if not _finite(tau) or not 0. <= tau <= controls_default.MILKY_WAY_AGE:
        raise ValueError("Birth-potential age must lie in the Galactic lookback interval")
    if tau == 0.:
        return MWPotential2014
    bulge, disk, halo, compact = _background_components(parameters["compact_disk_scale_kpc"])
    start, split = parameters["growth_start_gyr"], parameters["halo_break_gyr"]
    grown = _growth_fraction(tau, start, 0.)
    d0 = parameters["disk_initial_mass_fraction"]
    h0, hb = (parameters[key] for key in ("halo_initial_amplitude_fraction", "halo_break_amplitude_fraction"))
    d = d0 + (1. - d0) * grown
    h = h0 + (hb - h0) * _growth_fraction(tau, start, split) + (1. - hb) * _growth_fraction(tau, split, 0.)
    parts = [float(factor) * part for part, factor in
             ((compact, d * (1. - grown)), (disk, d * grown), (halo, h)) if factor > 0.]
    return reduce(add, parts, bulge)


def _bar_without_average(half_length, radial_softening, vertical_softening, angle, omega, amp):
    bar = SoftenedNeedleBarPotential(amp=amp, a=half_length, b=radial_softening,
                                   c=vertical_softening, pa=angle, omegab=omega)
    # Approximate the azimuthal integral by a periodic trapezoidal rule.
    # All terms are analytic C forces, including outside the disk domain.
    # Refine for especially narrow user-specified bars at their end radius.
    aspect = half_length / (radial_softening + vertical_softening)
    nodes = max(24, int(np.ceil(3.2 * aspect)))
    if nodes > 128:
        raise ValueError("Bar is too narrow for its azimuthal average; increase its softening lengths")
    for offset in np.arange(nodes) * (np.pi / nodes):
        bar = bar + SoftenedNeedleBarPotential(amp=-amp / nodes, a=half_length, b=radial_softening,
                                               c=vertical_softening, pa=angle + offset, omegab=omega)
    return bar


@lru_cache(maxsize=8)
def _bar(half_length, angle_deg, pattern_speed, radial_softening, thin_softening,
         thick_softening, q, growth, thickening):
    a, b, c_thin, c_thick = np.array([half_length, radial_softening, thin_softening, thick_softening]) / RO_KPC
    angle, omega = np.deg2rad(angle_deg), pattern_speed * RO_KPC / VO_KMS
    unit_bar = SoftenedNeedleBarPotential(a=a, b=b, c=c_thin, pa=angle, omegab=omega)
    R, phi = np.meshgrid(np.linspace(.2, 4., 161) / RO_KPC, angle + np.linspace(0., np.pi, 97))
    force_ratio = np.abs(evaluatephitorques(unit_bar, R, np.zeros_like(R), phi=phi, t=np.zeros_like(R), use_physical=False)
                         / (R * evaluateRforces(MWPotential2014, R, 0., use_physical=False)))
    amplitude = q / np.max(force_ratio)
    thin = _bar_without_average(a, b, c_thin, angle, omega, amplitude)
    if c_thin == c_thick:
        return _smooth(thin, growth)
    thick = _bar_without_average(a, b, c_thick, angle, omega, amplitude)
    # Growth completes before thickening starts. Later the two shapes
    # exchange amplitude, with the same mass parameter for both profiles.
    return _smooth(_smooth(thin, thickening, decay=True), growth) + _smooth(thick, thickening)


@lru_cache(maxsize=8)
def _spiral(arms, pitch, radial_scale, vertical_scale, width, episodes, q):
    total = None
    R = 1.  # force normalization and phase reference at 8 kpc
    bg_force = abs(evaluateRforces(MWPotential2014, R, 0., use_physical=False))
    for tau, speed, phase in episodes:
        t = -tau / TIME_UNIT_GYR
        omega = speed * RO_KPC / VO_KMS
        arm = SpiralArmsPotential(N=arms, alpha=np.deg2rad(pitch), r_ref=R, phi_ref=phase,
                                  Rs=radial_scale / RO_KPC, H=vertical_scale / RO_KPC, omega=omega)
        # The default single harmonic has its maximum torque a quarter of
        # an arm period away from the crest at its reference radius.
        phi = phase + omega * t + np.pi / (2 * arms)
        torque = abs(evaluatephitorques(arm, R, 0., phi=phi, t=t, use_physical=False))
        pulse = GaussianAmplitudeWrapperPotential(pot=arm, amp=q * R * bg_force / torque,
                                                   to=t, sigma=width / TIME_UNIT_GYR)
        total = pulse if total is None else total + pulse
    return total


def galactic_orbit_potentials(*, enable_smbh=False, enable_bar=False, enable_spiral=False,
                              enable_evolving_background=False, bar_parameters=None, spiral_parameters=None,
                              evolving_background_parameters=None):
    """Return (velocity reference, integration potential) in galpy units.

    The velocity reference is present-day MWPotential2014 plus the optional
    static SMBH. Background evolution, the bar, and spirals affect only the
    integration potential. Integrate them with t=0 today and negative times in
    the past, in units of TIME_UNIT_GYR. The disk birth sampler can freeze
    this same axisymmetric background; it never includes the perturbers.
    """
    velocity_reference = _axisymmetric_orbit_reference(enable_smbh)
    orbit_potential = velocity_reference
    time_dependent = enable_evolving_background or enable_bar or enable_spiral
    if time_dependent and not load_libgalpy()[1]:
        raise RuntimeError("Time-dependent Galactic orbit integration requires galpy's C extension")
    if enable_evolving_background:
        orbit_potential = _background_for_integration(evolving_background_parameters)
        if enable_smbh:
            orbit_potential = orbit_potential + velocity_reference[-1]
    if enable_bar:
        p = _parameters(controls_default.milky_way_bar_parameters, bar_parameters)
        positive = [p[key] for key in ("half_length_kpc", "pattern_speed_kms_kpc", "radial_softening_kpc",
                                      "thin_softening_kpc", "thick_softening_kpc", "force_ratio")]
        if not all(map(_positive, positive)) or not _finite(p["angle_deg"]):
            raise ValueError("Bar lengths, speed and force ratio must be positive; angle must be finite")
        growth, thickening = (_time_window(p[key]) for key in ("growth_gyr", "thickening_gyr"))
        if thickening[0] > growth[1]:
            raise ValueError("Bar thickening must start after its growth finishes")
        a, omega, b, c1, c2, q = positive
        orbit_potential = orbit_potential + _bar(a, p["angle_deg"], omega, b, c1, c2, q, growth, thickening)
    if enable_spiral:
        p = _parameters(controls_default.milky_way_spiral_parameters, spiral_parameters)
        arms, pitch = p["arms"], p["pitch_angle_deg"]
        scales = [p[key] for key in ("radial_scale_kpc", "vertical_scale_kpc", "width_gyr", "force_ratio")]
        if (not isinstance(arms, Integral) or isinstance(arms, (bool, np.bool_)) or arms < 1
                or not _positive(pitch) or pitch >= 90 or not all(map(_positive, scales))):
            raise ValueError("Spiral arms, pitch (0–90 deg), scales, width and force ratio must be positive")
        episodes = p["episodes"]
        if (not isinstance(episodes, (tuple, list)) or not episodes
                or any(not isinstance(e, (tuple, list)) or len(e) != 3 or not all(map(_finite, e))
                       or not 0 <= e[0] <= controls_default.MILKY_WAY_AGE or e[1] <= 0 for e in episodes)):
            raise ValueError("Each spiral episode must give (peak lookback in Gyr, positive speed, phase in radians)")
        rs, h, width, q = scales
        orbit_potential = orbit_potential + _spiral(arms, pitch, rs, h, width, tuple(tuple(e) for e in episodes), q)
    if time_dependent and not orbit_potential.hasC:
        raise RuntimeError("This galpy build cannot integrate the requested perturbations in C")
    return velocity_reference, orbit_potential
