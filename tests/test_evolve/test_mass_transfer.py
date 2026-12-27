"""Stability, retained mass, torques and events in stable Roche-lobe overflow."""

import numpy as np
import pytest

from popkin.constants import period_to_sep
from popkin.runtime.jit import jit_enabled
from popkin.stars import BinaryStar, SingleStar
from popkin.stars import binary_star as physics
from popkin.stars import single_star as stellar
from popkin.stars.mt_stability import stable_ms_transfer

requires_python = pytest.mark.skipif(jit_enabled, reason="JIT fixes the physics settings at compilation")


def _star(mass, stage=1, z=0.02):
    return SingleStar(stage, z, mass, max_evolution_steps=8)


@pytest.mark.parametrize("model, stage, mass, q, period, stable", [
    ("rotation dependent", 1, 12., 1.5, 0.1, True),
    ("rotation dependent", 2, 12., 1.51, 0.1, False),
    ("rotation dependent", 4, 18., 6., 1000., True),
    ("rotation dependent", 2, 18., 6.01, 1000., False),
    ("half accretion", 1, 20., 1., 0.1, False),
    ("half accretion", 1, 25., 2., 20., True),
    ("half accretion", 2, 10., 2., 20., True),
    ("half accretion", 2, 11., 2., 20., False),
    ("half accretion", 2, 45., 2.6, 20., False),
    ("half accretion", 2, 46., 2.6, 20., True),
    ("half accretion", 2, 48., 3., 20., False),
    ("thermal equilibrium", 1, 25., 1.7, 20., False),
    ("thermal equilibrium", 1, 26., 1.7, 20., True),
    ("thermal equilibrium", 2, 10., 1.6, 20., True),
    ("thermal equilibrium", 2, 11., 1.6, 20., False),
])
def test_stability_uses_initial_mass_ratio(model, stage, mass, q, period, stable):
    assert stable_ms_transfer(stage, mass, mass / q, period, 0.9, model) == stable


def test_evolved_rotation_fallback_uses_current_ratio():
    for q in (3., 3.01):
        assert stable_ms_transfer(4, 11., 1., 100., q, "rotation dependent") == (q <= 3.)


@pytest.mark.parametrize("reverse", [True, False])
def test_stability_uses_initial_period_and_donor_order(reverse):
    donor, other = _star(10.), _star(5.)
    a, b = (other, donor) if reverse else (donor, other)
    binary = BinaryStar(a, b, period=0.2, max_evolution_steps=8)
    binary.save()
    binary.update_step()
    donor.mass, other.mass = 5., 10.
    binary.period = 1.  # years
    binary.cal_radius_rochelobe()
    assert not binary._stable_transfer(int(reverse), donor, other, 1.1)


@requires_python
@pytest.mark.parametrize("model, fraction", [
    ("rotation dependent", 0.7), ("half accretion", 0.5), ("thermal equilibrium", 0.2),
])
def test_accretion_efficiency(monkeypatch, model, fraction):
    monkeypatch.setattr(physics, "mass_accretion_model", model)
    donor, other = _star(2.), _star(1.)
    binary = BinaryStar(donor, other, sep=12., max_evolution_steps=8)
    other.spin = 0.3 * other.critical_spin()
    other.tau_kh = 1.e8
    for stage in (0, 1, 2, 4):
        other.type = stage
        assert binary._stellar_accretion_rate(donor, other, 1.e-6) == pytest.approx(fraction * 1.e-6)


def test_giant_and_helium_accretors():
    donor, other = _star(2.), _star(1.)
    binary = BinaryStar(donor, other, sep=12., max_evolution_steps=8)
    for stage in (3, 5, 6, 7, 8, 9):
        other.type = stage
        assert binary._stellar_accretion_rate(donor, other, 1.e-6) == 1.e-6
    donor.type = 7
    other.tau_kh = 1.e8
    assert binary._stellar_accretion_rate(donor, other, 1.e-6) == pytest.approx(2.e-7)
    other.tau_kh = 0.
    assert binary._stellar_accretion_rate(donor, other, 1.e-6) == 0.


@pytest.mark.parametrize("mass", [0.2, 0.38, 0.4])
def test_invalid_burning_band_cannot_turn_accretion_into_loss(mass):
    donor, wd = _star(2.), _star(mass, 10)
    binary = BinaryStar(donor, wd, sep=10., max_evolution_steps=8)
    donor.R_mt = 2. * donor.R_rl
    binary.RLOF(0)
    stable, critical = binary._wd_burning_limits(mass)
    assert critical <= stable < -donor.mdot_mt
    assert 0. < wd.mdot_mt <= -donor.mdot_mt
    assert wd.mdot_mt == pytest.approx(-donor.mdot_mt * physics.wd_nova_retention_fraction, abs=0.)


def test_wd_burning_interval_includes_both_endpoints():
    wd = _star(1., 11)
    binary = BinaryStar(_star(2.), wd, sep=10., max_evolution_steps=8)
    low, high = binary._wd_burning_limits(wd.mass)
    assert (low, high) == pytest.approx((2.5491e-7, 4.725e-7), rel=1.e-14)
    for rate in (low, high):
        assert binary._wd_hydrogen_accretion(wd, rate) == (rate, False, False)
    rate = np.nextafter(low, 0.)
    assert binary._wd_hydrogen_accretion(wd, rate) == (physics.wd_nova_retention_fraction * rate, False, False)


@requires_python
@pytest.mark.parametrize("model, wind, envelope", [("CE-wind", True, False), ("OTW", False, False), ("CE", False, True)])
def test_wd_supercritical_models(monkeypatch, model, wind, envelope):
    monkeypatch.setattr(physics, "wd_supercritical_accretion_model", model)
    wd = _star(1., 11)
    binary = BinaryStar(_star(2.), wd, sep=10., max_evolution_steps=8)
    _, high = binary._wd_burning_limits(wd.mass)
    rate = np.nextafter(high, np.inf)
    assert binary._wd_hydrogen_accretion(wd, rate) == (rate if envelope else high, wind, envelope)
    low_mass = _star(0.3, 10)
    retained = rate if envelope else physics.wd_nova_retention_fraction * rate
    assert binary._wd_hydrogen_accretion(low_mass, rate) == (retained, False, envelope)


@pytest.mark.parametrize("reverse, ecc", [(False, 0.), (True, 0.3)])
@pytest.mark.parametrize("sep, wind, retained", [(5., False, 1.), (5., False, 0.3), (100., True, 0.2)])
def test_orbital_and_spin_torques_balance_escaping_stream(reverse, ecc, sep, wind, retained):
    donor, accretor = _star(2.), _star(1.)
    a, b = (accretor, donor) if reverse else (donor, accretor)
    binary = BinaryStar(a, b, sep=sep, ecc=ecc, max_evolution_steps=8)
    donor.mdot_mt, accretor.mdot_mt = -1.e-6, 1.e-6 * retained
    binary._transfer_angular_momentum(donor, accretor, wind)
    orbital = binary.omega * sep**2
    specific_j = orbital * (1.21 if wind else (2. / 3.)**2 * np.sqrt(1. - ecc**2))
    lost = (donor.mdot_mt + accretor.mdot_mt) * specific_j
    assert binary.jdot_mt + donor.jdot_mt + accretor.jdot_mt == pytest.approx(lost, rel=1.e-12, abs=1.e-15)
    radius = accretor.R if sep == 100. else 1.7 * 0.0425 * sep * 0.75**0.25
    assert accretor.jdot_mt == pytest.approx(accretor.mdot_mt * 2 * np.pi * np.sqrt(radius * period_to_sep**3))
    assert donor.jdot_mt == pytest.approx(donor.mdot_mt * donor.R**2 * donor.spin)


def test_first_transfer_step_limits_net_mass_and_remaining_envelope():
    donor, other = _star(1.), _star(0.9)
    binary = BinaryStar(donor, other, sep=10., max_evolution_steps=8)
    donor.dt = other.dt = 1.e5
    binary.state, binary.dt = "semidetached", 1.e6
    donor.mdot_mt, donor.mdot_wind = -2.e-5, 1.e-5
    binary._propose_binary_step()
    assert binary.dt == pytest.approx(500.)
    donor.type, donor.M_core = 3, 0.998
    binary.dt = 1.e6
    binary._propose_binary_step()
    assert binary.dt == pytest.approx(20.)


@pytest.mark.parametrize("mass, stage", [(4., "bgb"), (15., "HeI")])
@pytest.mark.parametrize("z", [0.001, 0.02])
def test_hg_step_stops_on_last_track_containing_the_core(mass, stage, z):
    donor = _star(mass, z=z)
    binary = BinaryStar(donor, _star(3., z=z), sep=30., max_evolution_steps=8)
    donor.age = (donor.tscls[1] + donor.t_ms) / 2.
    donor.update()
    assert donor.type == 2
    boundary = 0.999 * mass
    core = donor.mc_bgb(boundary, stage)
    donor.M_core = core
    binary.dt = 10.
    loss = 0.0002 * mass
    binary._limit_hg_stripping(donor, loss)
    assert binary.dt == pytest.approx(5., rel=1.e-8)
    donor.mdot_mt, donor.dt = -loss, binary.dt
    donor.update()
    assert donor.mass0 == donor.mass == pytest.approx(boundary)
    assert donor.M_core >= core
    donor.mass -= 0.01
    binary.dt = 1.e6
    binary._limit_hg_stripping(donor, loss)
    assert binary.dt == 1.e6


def test_double_wd_super_eddington_step_resolves_both_loss_and_inspiral():
    wd, donor = _star(1.1, 12), _star(0.6, 11)
    binary = BinaryStar(wd, donor, sep=0.1, max_evolution_steps=8)
    binary.dt = 1000.
    donor.mdot_mt, wd.mdot_mt = -1.e-4, 1.e-5
    binary._limit_transfer_events()
    assert binary.dt == pytest.approx(7.5)
    binary.jdot_gr = -1.e-4 * binary.jorb
    binary._limit_transfer_events()
    assert binary.dt == pytest.approx(5.)
    wd.mdot_mt = 5.e-5
    binary.dt = 1000.
    binary._limit_transfer_events()
    assert binary.dt == pytest.approx(20.)


@pytest.mark.parametrize("stage, limit, event", [
    (11, stellar.chandrasekhar_mass, "Ia"), (12, stellar.ecsn_core_mass_threshold, "AIC"),
])
@pytest.mark.parametrize("rate", [0., 2.e-6])
def test_wind_and_stream_land_on_wd_threshold(stage, limit, event, rate):
    wd = _star(limit - 1.e-5, stage)
    wd.mdot_wind_acc, wd.mdot_mt = 1.e-6, rate
    wd.timestep()
    assert wd.dt == pytest.approx(1.e-5 / (1.e-6 + rate))
    wd.update()
    assert wd.event == event
    assert wd.mass_pre_sn == limit


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("stage, initial, limit", [(10, 0.6, 0.7), (11, 1., 1.15)])
def test_helium_ignition_on_last_transfer_step(reverse, stage, initial, limit):
    donor, wd = _star(1., 7), _star(initial, stage)
    a, b = (wd, donor) if reverse else (donor, wd)
    binary = BinaryStar(a, b, sep=100., max_evolution_steps=8)
    wd.mass = limit - 1.e-7
    donor.mdot_mt, wd.mdot_mt = -2.e-6, 1.e-6
    binary.state, binary.dt = "semidetached", 1.
    binary._limit_transfer_events()
    assert binary.dt == pytest.approx(0.1)
    binary.save()
    binary.update_time()
    binary.update_step()
    # No subsequent overflow. The completed interval had a helium donor.
    donor.type = 11
    binary.evolve()
    assert wd.data[1]["event"] == b"Ia"
    assert binary.data[1]["event"] == b"disrupt"
    assert binary.data[1]["time"] == pytest.approx(1.e-7, rel=1.e-9)


@pytest.mark.parametrize("stage, rate", [(1, 1.e-6), (11, 1.e-6), (7, 0.)])
def test_no_helium_ignition_without_retained_helium_transfer(stage, rate):
    donor, wd = _star(1., stage), _star(0.7, 10)
    binary = BinaryStar(donor, wd, sep=100., max_evolution_steps=8)
    donor.mdot_mt, wd.mdot_mt = -2.e-6, rate
    binary.save()
    binary.update_step()
    binary._check_helium_ignition()
    assert wd.event == "None"


@pytest.mark.parametrize("stage, reverse", [(7, False), (8, True), (10, False), (11, True)])
def test_envelope_seed_balances_mass_rates_and_clock_at_ce_entry(stage, reverse):
    donor = _star(3.)
    accretor = _star(0.3 if stage == 10 else 1., 7 if stage == 8 else stage)
    a, b = (accretor, donor) if reverse else (donor, accretor)
    binary = BinaryStar(a, b, period=30000., max_evolution_steps=8)
    if stage == 8:
        accretor.age = accretor.t_ms * 1.01
        accretor.update()
        assert accretor.type in (8, 9)
    donor.mdot_mt, accretor.mdot_mt = -1.e-4, 1.e-4
    donor.mdot_wind_loss = -1.e-6
    binary._form_accretor_envelope(int(reverse))
    assert binary.data[1]["event"] == b"CE"
    dt = binary.data[1]["time"] * 1.e6
    assert dt == pytest.approx(10.)
    for star in (donor, accretor):
        start, end = star.data[:2]
        assert end["mass"] - start["mass"] == pytest.approx(start["mdot"] * dt)
        assert start["mdot_mt"] == start["mdot"]
        assert end["mdot_mt"] == 0.
    assert binary.data[1]["jorb"] == binary.data[0]["jorb"]


def test_envelope_seed_cannot_transfer_mass_beyond_end_of_run():
    donor, wd = _star(3.), _star(1., 11)
    binary = BinaryStar(donor, wd, sep=10., max_evolution_time_myr=1.e-6, max_evolution_steps=8)
    donor.mdot_mt, wd.mdot_mt = -1.e-4, 1.e-4
    assert not binary._form_accretor_envelope(0)
    assert binary.time == binary.dt == 0.
    assert (donor.mass, wd.mass, wd.type) == (3., 1., 11)


def test_immediate_contact_cannot_create_mass_during_merger():
    # System 117005. At the second CE the inferred remaining binding energy
    # exceeds its initial value, outside the domain of the mass-loss fit.
    z = 0.007847764015812239
    limits = dict(index=117005, max_evolution_time_myr=1500., max_evolution_steps=4000)
    a = SingleStar(1, z, 4.095452305822136, **limits)
    b = SingleStar(1, z, 2.1297857852521176, **limits)
    binary = BinaryStar(a, b, period=2.7276335128573015, **limits)
    binary.evolve()
    rows = binary.data
    merge, = np.flatnonzero(rows["event"] == b"merge")
    before, after = rows[merge - 1:merge + 1]
    assert before["event"] == b"CE"
    assert after["m1"] + after["m2"] <= before["m1"] + before["m2"]
    assert after["m1"] == after["mc1"] == 0.
    assert 0. < after["mc2"] <= after["m2"]


def test_ob_accretor_resolves_repeated_wind_jumps_within_default_budget():
    z = 0.029761886511320054
    limits = dict(index=565152, max_evolution_time_myr=9000., max_evolution_steps=20000)
    donor = SingleStar(1, z, 45.57829781012393, **limits)
    other = SingleStar(1, z, 45.007703297256114, **limits)
    binary = BinaryStar(donor, other, period=886.737413375759, **limits)
    binary.evolve()
    assert binary.data[-1]["time"] == 9000.
    ce, = binary.data[binary.data["event"] == b"CE"]
    # Reference with the original 0.1 yr crossing predictor and 49,249 rows.
    assert ce["m1"] == pytest.approx(33.5411, abs=0.005)
    assert ce["m2"] == pytest.approx(35.6862, abs=0.005)
