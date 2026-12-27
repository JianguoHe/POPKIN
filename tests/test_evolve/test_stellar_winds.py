"""Wind prescriptions, integration near the OB jumps and binary wind exchange."""

import numpy as np
import pytest

from popkin.constants import T_eff_sun, Z_sun
from popkin.runtime.jit import jit_enabled
from popkin.stars import BinaryStar, SingleStar
from popkin.stars import single_star as physics

requires_python = pytest.mark.skipif(jit_enabled, reason="JIT fixes the wind model at compilation")


def _star(mass=30., z=Z_sun, luminosity=1.e5):
    star = SingleStar(1, z, mass, max_evolution_steps=4)
    star.L = luminosity
    star.R = star.R_mt = 10.
    return star


def _history(star, last_temp, temp, dt=100.):
    """Save two states 10 yr apart at a nonzero track time."""
    star.time = 1.e6
    star.Teff = last_temp
    star.save()
    star.step = 1
    star.time += 10.
    star.Teff = temp
    star.dt = dt


def test_vink_2001_temperature_bounds_and_hot_metallicity_scaling():
    star = _star(z=0.004)
    for temperature, expected in [
        (12500., 0.), (20000., 1.04088131452e-7), (25000., 1.32158446895e-7),
        (40000., 3.70835196027e-8), (50000., 3.60613728105e-8), (50001., 0.),
    ]:
        star.Teff = temperature
        assert star.cal_mdot_OB_vink2001() == pytest.approx(expected, rel=1.e-10, abs=0.)
    star.Teff = 40000.
    assert star.cal_mdot_OB_vink_sander2021() == pytest.approx(7.40863242846e-8, rel=1.e-9, abs=0.)


def test_vink_sander_jumps_belong_to_the_cooler_branch():
    star = _star()
    t1, t2 = star._vink_jump_temperatures(star.L, star.mass, 0.)
    assert (t1, t2) == pytest.approx((11946.4786, 23190.229929))
    for boundary, expected in [(t1, 3.165859731e-6), (t2, 4.789608646e-7)]:
        star.Teff = boundary
        assert star.cal_mdot_OB_vink_sander2021() == pytest.approx(expected, rel=1.e-9, abs=0.)
        star.Teff = np.nextafter(boundary, np.inf)
        assert 0. < star.cal_mdot_OB_vink_sander2021() < expected / 5.


def test_low_metallicity_jump_below_8000_is_inactive():
    star = _star(z=0.0001)
    star.Teff = 7999.
    assert star.cal_mdot_OB_vink_sander2021() == 0.
    star.Teff = 8000.
    assert star.cal_mdot_OB_vink_sander2021() == pytest.approx(1.69767444159e-9, rel=1.e-9, abs=0.)
    _history(star, 6000., 6100.)
    star.limit_mass_radius_change()
    assert star.dt == 100.


def test_inverted_jumps_keep_the_cool_branch_until_t1():
    star = _star(luminosity=2.e6)
    t1, t2 = star._vink_jump_temperatures(star.L, star.mass, 0.)
    assert t1 > t2 + 1000.
    _history(star, t2 - 200., t2 - 100.)
    star.limit_mass_radius_change()
    assert star.dt == 100.
    star.Teff = t2 + 100.
    assert star.cal_mdot_OB_vink_sander2021() == star._vink_cool_rate(-5.99, 0.7, 0.)


@pytest.mark.parametrize("direction", [-1., 1.])
def test_moving_jump_at_constant_temperature(direction):
    star = _star()
    t2 = star._vink_jump_temperatures(star.L, star.mass, 0.)[1]
    _history(star, t2, t2)
    star.L += direction * 1.e4
    moved = star._vink_jump_temperatures(star.L, star.mass, 0.)[1] - t2
    star.data[0]["Teff"] = star.Teff = t2 + 3. * moved
    star.limit_mass_radius_change()
    # The moving boundary would reach the star in 20 yr.
    assert star.dt == pytest.approx(18.)


@pytest.mark.parametrize("last_temp, temp, expected", [
    (8300., 8200., 18.), (7700., 7800., 18.),  # Both directions.
    (8100., 8200., 100.), (8200., 8200., 100.),  # Receding or static.
    (8100., 8000., 0.1), (7900., 8000., 100.),  # 8000 K is on the hot side.
])
def test_8000_k_switch(last_temp, temp, expected):
    star = _star()
    _history(star, last_temp, temp)
    star.limit_mass_radius_change()
    assert star.dt == pytest.approx(expected)


@pytest.mark.parametrize("field, value", [
    ("time", 1.000010), ("time", 2.), ("type", 2), ("Teff", np.nan), ("mass", 0.), ("L", 0.),
])
def test_invalid_or_different_phase_history_is_ignored(field, value):
    star = _star()
    _history(star, 8300., 8200.)
    star.data[0][field] = value
    star.limit_mass_radius_change()
    assert star.dt == 100.


@pytest.mark.parametrize("last_temp, temp", [(8300., 8200.), (8100., 7900.), (7900., 8000.)])
def test_gross_wind_limit_before_and_after_crossing_despite_accretion(last_temp, temp):
    star = _star()
    _history(star, last_temp, temp)
    star.mdot_wind_loss, star.mdot_wind_acc, star.mdot_mt = -0.01, 0.004, 0.006
    star.limit_mass_radius_change()
    assert star.mdot == pytest.approx(0.)
    assert star.dt == pytest.approx(3.)


def test_wind_limit_cannot_raise_a_tighter_step_or_expose_the_core():
    star = _star()
    _history(star, 8100., 8000., dt=0.05)
    star.limit_mass_radius_change()
    assert star.dt == 0.05
    star.dt = 100.
    star.mdot_wind_loss = -1.
    star.M_core = star.mass - 0.005
    star.limit_mass_radius_change()
    assert star.dt == pytest.approx(0.005)
    star.step = 0
    star.M_core = 0.
    star.dt = 100.
    star.limit_mass_radius_change()
    assert star.dt == pytest.approx(0.3)


@pytest.mark.parametrize("z, active", [(0.001, False), (Z_sun, True)])
def test_vms_fallback_uses_the_ob_timestep(z, active):
    star = _star(100., z, 1.e6)
    t2 = star._vink_jump_temperatures(star.L, star.mass, np.log10(z / Z_sun))[1]
    _history(star, t2 + 300., t2 + 200.)
    star.limit_mass_radius_change()
    assert star.dt == pytest.approx(100. if active else 18.)
    star.cal_mdot_wind_merritt2026(0.)
    if active:
        assert -star.mdot_wind_loss == star.cal_mdot_VMS_Sabhahit2023()
        assert -star.mdot_wind_loss != star.cal_mdot_OB_vink_sander2021()
    else:
        assert -star.mdot_wind_loss == star.cal_mdot_OB_vink_sander2021()


def test_cool_massive_giant_uses_rsg_before_vms():
    star = _star(110., Z_sun, 1.e6)
    star.type, star.Teff = 2, 7000.
    star.cal_mdot_wind_merritt2026(0.)
    assert -star.mdot_wind_loss == star.cal_mdot_RSG_Decin2024() > 0.


def test_lbv_is_additive_for_hurley_and_merritt_but_replaces_belczynski_winds():
    star = _star(luminosity=1.e6)
    star.R, star.Teff = 101., 20000.
    lbv = 0.1 * 0.01 ** 3 * (1.e6 / 6.e5 - 1.)
    star.cal_mdot_wind_hurley2000(0.)
    assert -star.mdot_wind_loss == pytest.approx(star.cal_mdot_NJ() + lbv, rel=1.e-9, abs=0.)
    star.cal_mdot_wind_merritt2026(0.)
    assert -star.mdot_wind_loss == pytest.approx(star.cal_mdot_OB_vink_sander2021() + lbv, rel=1.e-9, abs=0.)
    star.cal_mdot_wind_belczynski2010(0.)
    assert -star.mdot_wind_loss == pytest.approx(1.5e-4)


@requires_python
def test_belczynski_uses_actual_temperature_for_previous_lbv_state(monkeypatch):
    monkeypatch.setattr(physics, "wind_model", "belczynski2010")
    star = _star(luminosity=1.e6)
    star.R_mt = 150.  # Fitted radius already above the limit, true radius still below.
    star.R = 98.
    _history(star, T_eff_sun * np.sqrt(1000. / 97.), T_eff_sun * np.sqrt(1000. / 98.))
    star.limit_mass_radius_change()
    assert star.dt == pytest.approx(18.)


@requires_python
@pytest.mark.parametrize("model, expected", [("hurley2000", 100.), ("belczynski2010", 18.)])
def test_fixed_vink_jump_only_limits_the_corresponding_model(monkeypatch, model, expected):
    monkeypatch.setattr(physics, "wind_model", model)
    star = _star()
    _history(star, 25300., 25200.)
    star.limit_mass_radius_change()
    assert star.dt == pytest.approx(expected)


def test_wr_luminosity_cutoff_and_high_temperature_correction():
    star = SingleStar(7, Z_sun, 10., max_evolution_steps=4)
    star.L = 10. ** 5.06
    with np.errstate(divide="raise", invalid="raise"):
        assert star.cal_mdot_WR_SanderVink2020() == 0.
        assert star.cal_mdot_WR_Merritt2026() == star.cal_mdot_WR_Vink2017() > 0.
    star.L, star.Teff = 10. ** 6.06, 2.e5
    expected = 10. ** -4.06 * (2.e5 / 1.41e5) ** -6.
    assert star.cal_mdot_WR_SanderVink2020() == pytest.approx(expected, rel=1.e-9, abs=0.)


def test_binary_wind_accretion_and_zero_wind_reset():
    primary, secondary = _star(), _star(20.)
    binary = BinaryStar(primary, secondary, ecc=0.2, sep=100., max_evolution_steps=4)
    primary.Teff = secondary.Teff = 30000.
    binary.stellar_wind()
    binary.refresh()
    for donor, accretor in [(primary, secondary), (secondary, primary)]:
        assert 0. < accretor.mdot_wind_acc <= -0.8 * donor.mdot_wind_loss
    assert binary.jdot_wind < 0. and binary.edot_wind < 0.
    assert primary.mdot + secondary.mdot < 0.
    secondary.type, secondary.R = 14, 0.
    binary.mdot_wind()
    assert secondary.mdot_wind_loss == primary.mdot_wind_acc == 0.
    assert secondary.mdot_wind_acc > 0.


def test_rapid_lbv_expansion_reaches_contact_before_winds_widen_the_orbit():
    # With the ordinary 10% radius target this HG donor can peak below
    # contact. Steps refined by factors of 4 through 32 give CE at 4.747–4.749 Myr.
    z = 0.007674663320201144
    primary = SingleStar(1, z, 46.93036138442271, max_evolution_steps=512)
    secondary = SingleStar(1, z, 4.767139727377996, max_evolution_steps=512)
    binary = BinaryStar(primary, secondary, period=557.3412399822954, index=570148,
                        max_evolution_time_myr=4.8, max_evolution_steps=512)
    binary.evolve()
    ce = binary.data[binary.data["event"] == b"CE"]
    assert len(ce) == 1 and ce[0]["type1"] == 2
    assert ce[0]["time"] == pytest.approx(4.748, abs=0.006)
    assert 1. <= ce[0]["R1_div_RL1"] < 1.002


def test_main_sequence_wind_jump_on_a_solar_metallicity_track():
    star = SingleStar(1, Z_sun, 70., max_evolution_time_myr=3.9, max_evolution_steps=512)
    star.evolve()
    ms = star.data[star.data["type"] == 1]
    gamma = 2.49e-5 * ms["L"] / ms["mass"]
    t2 = (61.2 + 2.59 * (-14.94 + 3.1857 * gamma)) * 1000.
    hot = ms["Teff"] > t2
    crossings = np.flatnonzero(hot[:-1] & ~hot[1:])
    assert crossings.size
    i = crossings[0]
    assert abs(ms["mdot_wind"][i + 1]) > 5. * abs(ms["mdot_wind"][i])
    assert np.all(-np.diff(ms["mass"][i:i + 3]) / ms["mass"][i:i + 2] <= 0.001 + 1.e-12)
    # A track with 24 times finer phase, mass and radius limits gives 48.42 M_sun.
    assert ms[-1]["mass"] == pytest.approx(48.42, rel=0.003)
