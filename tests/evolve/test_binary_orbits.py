"""Bound orbits, synchronization and the eccentric mass-transfer surface."""

import numpy as np
import pytest

from popkin.constants import day_per_year, period_to_sep
from popkin.stars import BinaryStar, SingleStar
from popkin.stars._parameters import ecsn_core_mass_threshold


def _star(mass, stage=1):
    return SingleStar(stage, 0.02, mass, max_evolution_steps=8)


@pytest.mark.parametrize("ecc", [0., 0.2, 0.85])
def test_kepler_round_trip_and_zero_torque(ecc):
    binary = BinaryStar(_star(3.), _star(1.), period=12., ecc=ecc, max_evolution_steps=8)
    sep, j = binary.sep, binary.jorb
    assert sep == pytest.approx(period_to_sep * (4. * (12. / day_per_year)**2)**(1 / 3), rel=1.e-13)
    other = BinaryStar(_star(1.), _star(3.), sep=sep, ecc=ecc, max_evolution_steps=8)
    assert other.period * day_per_year == pytest.approx(12., rel=1.e-13)
    assert other.jorb == pytest.approx(j, rel=1.e-13)
    assert other.star1.R_rl == pytest.approx(binary.star2.R_rl)
    binary.dt = 1.e5
    binary.update()
    assert binary.jorb == j and binary.ecc == ecc
    assert binary.sep == pytest.approx(sep, rel=1.e-13)
    assert binary.period * day_per_year == pytest.approx(12., rel=1.e-13)
    assert binary.omega * binary.period == pytest.approx(2. * np.pi)


@pytest.mark.parametrize("ecc, period, sep", [
    (-0.1, 1., 0.), (1., 1., 0.), (np.nan, 1., 0.),
    (0., np.inf, 0.), (0., 0., 0.), (0., 1., 1.),
])
def test_invalid_bound_orbit_is_rejected(ecc, period, sep):
    with pytest.raises(ValueError):
        BinaryStar(_star(1.), _star(2.), ecc=ecc, period=period, sep=sep, max_evolution_steps=8)


def test_compact_inspiral_accumulates_steps_below_clock_resolution():
    binary = BinaryStar(_star(1.4, 13), _star(1.4, 13), sep=1., max_evolution_steps=8)
    initial = 1.e9
    binary.time = initial
    binary.dt = np.spacing(initial) / 8.
    for _ in range(16):
        binary.update_time()
    assert binary.time == initial + 2. * np.spacing(initial)
    assert binary.star1.time == binary.star2.time == binary.time
    assert binary.dt == np.spacing(initial) / 8.
    binary.dt = 1.e9
    binary.update_time()
    assert binary.time == 2.e9 and binary._clock_residual == 0.


@pytest.mark.parametrize("ecc", [0., 0.25, 0.85])
def test_gw_shrinkage_is_consistent_with_peters(ecc):
    binary = BinaryStar(_star(1.4, 13), _star(0.6, 11), sep=1., ecc=ecc, max_evolution_steps=8)
    binary.GW_radiation()
    # Differentiate J proportional to sqrt(a*(1-e^2)) at fixed masses.
    da_over_a = 2. * (binary.jdot_gr / binary.jorb + ecc * binary.edot_gr / (1. - ecc**2))
    factor = 8.315e-10 * 1.4 * 0.6 * 2.
    expected = -2. * factor * (1. + 73. / 24. * ecc**2 + 37. / 96. * ecc**4) / (1. - ecc**2)**3.5
    assert da_over_a == pytest.approx(expected, rel=1.e-12, abs=0.)
    if ecc > 0.:
        assert binary.edot_gr < 0.
    else:
        assert binary.edot_gr == 0.


@pytest.mark.parametrize("edot", [-1.e-4, 1.e-4])
def test_eccentricity_is_limited_even_when_total_torque_vanishes(edot):
    binary = BinaryStar(_star(1.), _star(0.8), period=1.e6, ecc=0.8, max_evolution_steps=8)
    binary.edot_wind = edot
    binary.dt = 1.e6
    binary._limit_orbital_change()
    assert binary.jdot == 0.
    assert binary.dt == pytest.approx(40.)
    binary.update()
    assert binary.ecc == pytest.approx(0.8 + 40. * edot)
    assert binary.jorb == pytest.approx(binary._set_jorb())


def test_contact_prediction_tracks_the_evolving_periastron():
    primary, secondary = _star(1.), _star(0.8)
    binary = BinaryStar(primary, secondary, ecc=0.1, sep=10., max_evolution_steps=8)
    primary.R_mt = 0.72 * primary.R_rl
    binary.save()
    binary.update_step()
    binary.time = 10.
    # At fixed R/a the filling factor at periastron grows from 0.8 to 0.96.
    binary.ecc = 0.25
    primary.dt = secondary.dt = 100.
    binary._propose_binary_step()
    assert binary.dt == pytest.approx(2.5)
    assert binary.data[0]["R1_div_RL1"] == pytest.approx(0.72)
    binary.ecc = 0.05
    binary._propose_binary_step()
    assert binary.dt == 100.


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("filling", [0.99, 1., 1.0001, 1.025, 1.05])
def test_eccentric_transfer_has_the_correct_sign_and_contact_limit(reverse, filling):
    wd, ns = _star(0.2, 10), _star(1.3, 13)
    a, b = (ns, wd) if reverse else (wd, ns)
    binary = BinaryStar(a, b, ecc=0.2, sep=1., max_evolution_steps=8)
    a.update()
    b.update()
    wd.R_mt = filling * (wd.R_rl * (1. - binary.ecc))
    assert wd.R_mt < wd.R_rl
    binary.check_overfill()
    if filling < 1.:
        assert binary.state == "detached"
        assert wd.mdot_mt == ns.mdot_mt == 0.
        return
    assert binary.state == "semidetached"
    expected = 3.e-6 * np.log(filling)**3 * wd.mass**2 * 1.e3 * wd.mass / wd.R
    assert wd.mdot_mt == pytest.approx(-expected, rel=1.e-10, abs=0.)
    assert 0. <= ns.mdot_mt <= -wd.mdot_mt
    escaped = wd.mdot_mt + ns.mdot_mt
    specific_j = binary.omega * binary.sep**2 * np.sqrt(1. - binary.ecc**2) * (wd.mass / binary.totalmass)**2
    assert binary.jdot_mt + wd.jdot_mt + ns.jdot_mt == pytest.approx(escaped * specific_j, rel=1.e-10, abs=0.)


def test_convective_torque_uses_core_and_envelope_inertia_once():
    star, companion = _star(1.), _star(0.75)
    binary = BinaryStar(star, companion, sep=10., max_evolution_steps=8)
    star.type, star.R, star.L, star.spin = 3, 3., 10., 0.
    star.M_core, star.R_core = 0.4, 0.2
    star.M_conv_env, star.R_conv_env = 0.5, 2.
    binary.tide_effect()
    tc = star.convective_turnover_time()
    f = min(1., (binary.period / (2. * tc))**2)
    expected = 3. * 2. / 21. * f / tc * star.M_conv_env * star.R**2
    expected *= (companion.mass / star.mass)**2 * (star.R / binary.sep)**6 * binary.omega
    assert star.jdot_tide == pytest.approx(expected, rel=1.e-12)
    assert binary.jdot_tide == pytest.approx(-star.jdot_tide - companion.jdot_tide)


@pytest.mark.parametrize("ecc, initial, equilibrium", [
    (0., 0.4, 1.), (0.1, 1.6, 1.1537019),
    # The signed torque has two attracting zeros separated by an unstable one.
    (0.54, 0.5, 1.3605431), (0.54, 1.5, 1.3605431),
    (0.54, 1.61, 1.7308732), (0.54, 2.4, 1.7308732),
    (0.57, 1., 1.8290222),
])
def test_radiative_tide_stops_at_first_accessible_equilibrium(ecc, initial, equilibrium):
    star, companion = _star(5.), _star(3.)
    binary = BinaryStar(star, companion, period=30., ecc=ecc, max_evolution_steps=8)
    star.spin = initial * binary.omega
    binary.dt = 1.e30
    _, raw, _ = binary.apply_radiative_tide_sciarini(star, companion, False)
    _, torque, spin_dot = binary.apply_radiative_tide_sciarini(star, companion, True)
    final = (star.spin + spin_dot * binary.dt) / binary.omega
    assert final == pytest.approx(equilibrium, abs=1.e-7)
    assert abs(binary._radiative_torque_factor(final)) < 1.e-8
    assert 0. < torque / raw <= 1.
    assert torque == pytest.approx(spin_dot * star.moment_of_inertia(), rel=1.e-12, abs=0.)


def test_eccentric_post_aic_donor_stays_in_contact():
    limits = dict(index=8324, max_evolution_time_myr=6000., max_evolution_steps=20000)
    z = 0.019124753240980726
    primary = SingleStar(1, z, 9.257050616570917, **limits)
    secondary = SingleStar(1, z, 4.230681629687624, **limits)
    binary = BinaryStar(primary, secondary, period=6.689126884576987, ecc=0., **limits)
    binary.evolve()
    rows = binary.data
    assert rows["time"][-1] == 6000.
    assert (primary.type, secondary.type) == (13, 11)
    collapse, = np.flatnonzero(primary.data["event"] == b"AIC")
    previous = primary.data[collapse - 1]
    elapsed = (rows["time"][collapse] - previous["time"]) * 1.e6
    assert previous["type"] == 12 and previous["mdot_mt"] > 0.
    assert previous["mass"] + previous["mdot"] * elapsed == pytest.approx(ecsn_core_mass_threshold, abs=1.e-12)
    after = rows[collapse + 1:]
    assert np.count_nonzero(after["event"] == b"RLOF begin") == 1
    assert np.count_nonzero(after["event"] == b"RLOF end") == 0
    assert np.all(np.diff(after["time"]) > 0.)
    assert np.all(after["R2_div_RL2"] >= 1. - after["ecc"])
    assert (after["R2_div_RL2"] < 1.).any()
    assert np.all(secondary.data["mdot_mt"][collapse + 1:] <= 0.)
