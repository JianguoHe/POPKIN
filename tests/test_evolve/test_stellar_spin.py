"""Spin, envelope structure and torque limits in single and binary evolution."""

import numpy as np
import pytest

from popkin.constants import R_sun, period_to_sep, sec_per_year
from popkin.runtime.jit import jit_enabled
from popkin.stars import BinaryStar, SingleStar
from popkin.stars import single_star as physics

requires_python = pytest.mark.skipif(jit_enabled, reason="JIT binds the braking law at compilation")


def _star(mass=1., stage=1, z=0.02):
    return SingleStar(stage, z, mass, max_evolution_steps=8)


@pytest.mark.parametrize("mass, z", [(0.1, 0.02), (0.2, 0.0001), (0.25, 0.03), (0.35, 0.02)])
def test_fully_convective_zams_even_above_extrapolated_giant_radius(mass, z):
    star = _star(mass, z=z)
    assert star.M_conv_env == pytest.approx(star.mass)
    assert star.R_conv_env == pytest.approx(star.R)
    star.jdot_mb = -1.
    star.magnetic_braking()
    assert star.jdot_mb == 0.


def test_solar_zams_envelope_and_initial_spin():
    star = _star()
    x = 0.1 / 0.55
    assert star.M_conv_env == pytest.approx(0.18 * x + 0.82 * x**5)
    assert star.R_conv_env / star.R == pytest.approx(0.4 * x**0.25 + 0.6 * x**10)
    assert star.k2 == pytest.approx(0.09)
    assert star.spin == pytest.approx(45.35 * (330. / 16.) / star.R)
    assert star.jspin == pytest.approx(0.09 * star.R**2 * star.spin)


@pytest.mark.parametrize("fraction, expected", [
    (-0.1, 0.), (0., 0.), (0.5, 0.5), (1., 1.), (1.01, 1.),
])
def test_saved_spin_ratio_uses_the_physical_surface(fraction, expected):
    star = _star()
    star.R_rl = 0.5 * star.R
    star.update()
    assert star.R == star.R_rl < star.R_mt
    critical = 2. * np.pi * np.sqrt(star.mass * (period_to_sep / star.R)**3)
    star.spin = fraction * critical
    star.save()
    row = star.data[0]
    assert row["R"] == star.R_mt
    assert row["spin"] == star.spin
    assert row["spin_ratio"] == pytest.approx(expected)


def test_destroyed_star_has_zero_spin_ratio_in_event_and_following_rows():
    star = SingleStar(1, 0.0001, 150., max_evolution_time_myr=10.)
    star.evolve()
    data = star.data
    assert np.count_nonzero(data["event"] == b"PISN") == 1
    destroyed = data["type"] == 15
    assert destroyed.sum() >= 2
    assert (data["spin_ratio"][destroyed] == 0.).all()
    assert np.all((data["spin_ratio"] >= 0.) & (data["spin_ratio"] <= 1.))


def test_giant_branch_base_and_degenerate_interpolation_interval():
    star = _star()
    star.age = star.tscls[1]
    star.StellarProp()
    assert star.type == 3
    assert star.k2 == pytest.approx(0.147)
    assert star.M_conv_env == pytest.approx(0.5 * (star.mass - star.M_core))
    assert star.R_conv_env == pytest.approx(0.65 * (star.R - star.R_core))
    star.lums[4] = star.lums[3]
    star.StellarProp_convective_envelope()
    assert star.M_conv_env == pytest.approx(star.mass - star.M_core)
    assert star.R_conv_env == pytest.approx(star.R - star.R_core)


@pytest.mark.parametrize("fraction", [0., 0.5, 0.99999])
def test_helium_ms_has_radiative_surface_and_its_own_inertia(fraction):
    star = _star(3., 7)
    star.age = fraction * star.t_ms
    star.StellarProp()
    assert star.type == 7 and star.R >= star.rg
    assert star.k2 == pytest.approx(0.08 - 0.03 * fraction)
    assert star.M_conv_env == star.R_conv_env == star.convective_turnover_time() == 0.
    star.magnetic_braking()
    assert star.jdot_mb == 0.


def test_helium_giant_can_recover_a_convective_layer():
    star = _star(1., 7)
    star.age = star.t_ms + 0.99 * (star.tn - star.t_ms)
    star.StellarProp()
    assert star.type == 9
    assert 0. < star.M_conv_env <= star.mass - star.M_core
    assert 0. < star.R_conv_env <= star.R - star.R_core
    assert star.convective_turnover_time() > 0.


@pytest.mark.parametrize("stage, mass", [(1, 1.25), (1, 3.), (11, 0.7), (13, 1.4), (14, 5.)])
def test_braking_resets_when_inactive(stage, mass):
    star = _star(mass, stage)
    star.jdot_mb = -1.
    star.magnetic_braking()
    assert star.jdot_mb == 0.
    if stage >= 10:
        assert star.M_conv_env == star.R_conv_env == 0.
        assert star.moment_of_inertia() == pytest.approx(0.21 * mass * star.R**2, rel=1.e-12, abs=0.)


def test_spin_tracks_structural_changes_at_constant_angular_momentum():
    star = _star()
    initial = star.jspin
    star.age = star.tscls[1]
    star.update()
    inertia = star.k2 * (star.mass - star.M_core) * star.R**2 + 0.21 * star.M_core * star.R_core**2
    assert star.jspin == initial
    assert star.spin == pytest.approx(initial / inertia)
    star.jdot = 2. * inertia * star.critical_spin()
    star.dt = 1.
    star._update_spin()
    assert star.spin == pytest.approx(star.critical_spin())
    assert star.jspin == pytest.approx(inertia * star.critical_spin())


@requires_python
@pytest.mark.parametrize("model", ["rappaport1983", "hurley2002", "van2019"])
def test_braking_rates_and_roche_limited_turnover_time(monkeypatch, model):
    monkeypatch.setattr(physics, "magnetic_braking_prescription", model)
    monkeypatch.setattr(physics, "magnetic_braking_radius_exponent", 3.)
    star = _star()
    star.R, star.R_core, star.R_conv_env = 2., 0.5, 3.
    star.M_conv_env, star.L, star.spin = 0.4, 3., 500.
    star.dt = 1.e10
    turnover = 0.4311 * (0.4 * 1.5 * (2. - 0.75) / 9.)**(1 / 3)
    assert star.convective_turnover_time() == pytest.approx(turnover)
    rappaport = -3.8e-30 * R_sun**2 * 2.**3 * 500.**3 / sec_per_year
    expected = {
        "rappaport1983": rappaport,
        "hurley2002": -5.83e-16 * 0.4 * 1000.**3,
        "van2019": rappaport * (turnover * sec_per_year / 2.8e6)**2,
    }
    star.magnetic_braking()
    assert star.jdot_mb == pytest.approx(expected[model], rel=1.e-12, abs=0.)
    assert star.dt == 1.e10
    star.M_conv_env = 0.
    star.magnetic_braking()
    assert star.jdot_mb == 0.


@pytest.mark.parametrize("mass", [0.4, 0.6, 0.8, 1., 1.1])
def test_first_step_limits_magnetic_spin_loss(mass):
    star = _star(mass)
    star.evolve(False)
    assert -star.jdot_mb * star.dt / star.jspin == pytest.approx(0.03)


def test_braking_does_not_override_a_shorter_mass_step():
    star = _star()
    star.jdot_mb = -star.jspin
    star.jdot_tide = -star.jdot_mb
    star.timestep()
    assert star.dt == pytest.approx(0.03)
    star.mdot_wind_loss = -1.
    star.timestep()
    assert star.dt == pytest.approx(0.01)


@pytest.mark.parametrize("delta, expected", [(0., 1.), (np.pi, 1.), (4. * np.pi, 0.25), (-8. * np.pi, 0.0625)])
def test_convective_tide_scales_as_squared_period_ratio(delta, expected):
    assert BinaryStar._convective_tide_efficiency(delta, 0.5) == pytest.approx(expected)


def test_tidal_torque_is_exchanged_once_and_cannot_reverse_sign():
    a, b = _star(), _star(0.8)
    binary = BinaryStar(a, b, period=1., max_evolution_steps=8)
    binary.dt = 1.e8
    binary._limit_orbital_change()
    assert binary.jdot_tide == pytest.approx(-a.jdot_tide - b.jdot_tide, rel=1.e-12, abs=0.)
    assert abs(binary.jdot) * binary.dt <= 0.002 * binary.jorb * (1. + 1.e-12)
    for star in (a, b):
        assert 0. < star.jdot_tide * binary.dt <= (binary.omega - star.spin) * star.moment_of_inertia() * (1. + 1.e-12)
    assert binary._limit_tidal_spin(a, 1., 0.5 * a.spin) == 0.
    assert binary._limit_tidal_spin(a, -1., 2. * a.spin) == 0.
    assert binary._limit_tidal_spin(a, 1.e12, 2. * a.critical_spin()) * binary.dt == pytest.approx(
        a.critical_spin() - a.spin)


def test_exact_contact_and_zero_net_transfer_keep_a_finite_step():
    a, b = _star(), _star(0.8)
    binary = BinaryStar(a, b, period=1., max_evolution_steps=8)
    a.R_mt = a.R_rl
    binary.RLOF(0)
    assert binary.state == "semidetached"
    assert a.mdot_mt == b.mdot_mt == 0.
    a.mdot_mt, a.mdot_wind = 1.e-6, -1.e-6
    assert binary._transfer_step(a, 1.e6) == 1.e6


def test_critical_accretor_cannot_have_negative_retention():
    donor, accretor = _star(), _star(0.8)
    binary = BinaryStar(donor, accretor, period=1., max_evolution_steps=8)
    donor.R_mt = 1.01 * donor.R_rl
    accretor.spin = np.nextafter(accretor.critical_spin(), np.inf)
    binary.RLOF(0)
    assert donor.mdot_mt < 0.
    assert accretor.mdot_mt == 0.


def test_no_tidal_torque_from_an_absent_convective_layer():
    donor, companion = _star(), _star(0.8)
    binary = BinaryStar(donor, companion, period=1., max_evolution_steps=8)
    donor.M_conv_env = donor.R_conv_env = 0.
    donor.jdot_tide = 1.
    binary.tide_effect()
    assert donor.jdot_tide == 0.
    assert binary.jdot_tide == -companion.jdot_tide


def test_synchronized_binary_resolves_braking_within_the_step_budget():
    # Limiting the unsynchronized torque first exhausted 20,000 steps.
    z = 0.027532862983439276
    a = SingleStar(1, z, 3.873152023943075, index=105940)
    b = SingleStar(1, z, 0.9367763412331463, index=105940)
    binary = BinaryStar(a, b, period=196.84481682744848, index=105940,
                        max_evolution_time_myr=10000., max_evolution_steps=20000)
    binary.evolve()
    assert binary.data["time"][-1] == 10000.
    dt = np.diff(binary.data["time"]) * 1.e6
    for component in (a, b):
        rows = component.data[:-1]
        active = rows["jdot_mb"] < 0.
        assert active.any()
        loss = -rows["jdot_mb"][active] * dt[active] / rows["jspin"][active]
        assert loss.max() <= 0.03 + 1.e-10
