"""Bare helium fits, inherited CO cores, shell burning and final remnants."""

import numpy as np
import pytest

from popkin.stars import BinaryStar, SingleStar


def _he(mass):
    return SingleStar(7, 0.02, mass, max_evolution_steps=4)


@pytest.mark.parametrize("mass, lum, radius, lifetime", [
    (0.32, 1.50007428193859, 0.05676466132549, 1007.781838041678),
    (1., 247.09027003136, 0.20462130937099, 21.0759),
    (3., 7686.14246878488, 0.43850914415350, 2.2768191181721),
    (10., 138095.293684654, 0.93669911035130, 0.64545262378741),
])
def test_helium_zams_and_lifetime(mass, lum, radius, lifetime):
    star = _he(mass)
    np.testing.assert_allclose([star.L, star.R, star.t_ms], [lum, radius, lifetime], rtol=1.e-12)
    trial = _he(2.)
    np.testing.assert_allclose(
        [trial.l_he_zams(mass), trial.r_he_zams(mass), trial.t_he_ms(mass)],
        [lum, radius, lifetime], rtol=1.e-12,
    )
    assert trial.mass0 == trial.mass == 2.


@pytest.mark.parametrize("mass", [0.4, 1., 2., 5., 10.])
def test_he_ms_to_he_hg_fits_match(mass):
    star = _he(mass)
    star.age = np.nextafter(star.t_ms, 0.)
    star.StellarProp_He_star()
    assert star.type == 7 and star.M_core == star.M_co_core == 0.
    before = star.L, star.R
    star.age = star.t_ms
    star.StellarProp_He_star()
    assert star.type == 8
    assert 0. < star.M_co_core == star.M_core < star.mass
    np.testing.assert_allclose([star.L, star.R], before, rtol=1.e-11)


@pytest.mark.parametrize("fraction, expected", [(0.5, 8), (0.99, 9)])
def test_helium_giant_uses_smaller_radius(fraction, expected):
    star = _he(1.)
    star.age = star.t_ms + fraction * (star.tn - star.t_ms)
    star.StellarProp_He_star()
    r1 = star.r_he_hg(star.mass, star.L, star.r_he_zams(), star.lums[2])
    assert star.type == expected
    assert star.R == pytest.approx(min(r1, 0.08 * star.L**0.75))
    assert star.M_core == star.M_co_core
    assert star.L == pytest.approx(min(4.1e4 * star.M_core**3, 5.5e4 / 1.4 * star.M_core**5))


@pytest.mark.parametrize("mass, z", [(11.4, 0.001), (40., 0.02), (100., 0.02), (150., 0.03)])
def test_small_inherited_core_survives_track_refresh(mass, z):
    star = SingleStar(1, z, mass, max_evolution_steps=4)
    start = star.tscls[2] + star.tscls[3]
    star.age = start + 0.001 * (min(star.tscls[13], star.tscls[14]) - start)
    star.StellarProp_H_star()
    assert star.type == 5
    co, he = star.M_co_core, star.M_core
    assert co < star._mc_he_tms(he)
    star.mass = he
    star.StellarProp()
    assert star.type in (8, 9)
    assert star.age == pytest.approx(star.t_ms)
    assert star.mass0 == star.mass == he and star.mass_zams == mass
    assert star.M_core == star.M_co_core == pytest.approx(co, rel=1.e-11)
    star.StellarCal()
    star.StellarProp()
    assert star.M_core == star.M_co_core == pytest.approx(co, rel=1.e-11)
    assert star.tn > star.age
    star.age += 0.1 * (star.tn - star.age)
    star.StellarProp()
    assert co < star.M_co_core == star.M_core <= he


@pytest.mark.parametrize("mass", [0.32, 0.4, 0.5, 0.6, 0.68])
def test_shell_exhaustion_retains_unburned_helium(mass):
    star = _he(mass)
    star.type = 8
    star.age = np.nextafter(star.tn, 0.) - 1.e-6
    star.StellarProp()
    assert star.type == 8
    thin = star.L, star.R
    star.age = star.tn
    star.StellarProp()
    assert star.type == 11 and star.age == 0.
    assert star.mass == star.mass0 == star.M_core == mass
    assert star.M_co_core == pytest.approx(1.45 * mass - 0.31)
    np.testing.assert_allclose([star.L, star.R], thin, rtol=1.e-6)


@pytest.mark.parametrize("mass, fraction, event", [(1., 0.999999, "None"), (25., 0.75, "CCSN")])
def test_stripping_above_shell_limit_preserves_existing_co(mass, fraction, event):
    star = SingleStar(1, 0.02, mass, max_evolution_steps=4)
    start = star.tscls[2] + star.tscls[3]
    star.age = start + fraction * (min(star.tscls[13], star.tscls[14]) - start)
    star.StellarProp_H_star()
    co, he = star.M_co_core, star.M_core
    star.mass = he
    star.StellarProp()
    assert star.type in (8, 9)
    assert co > min(star._he_available_core(), star._co_core_limit(he))
    assert star.tn == pytest.approx(star.age, rel=1.e-12)
    star.StellarCal()
    star.StellarProp()
    assert star.M_co_core == pytest.approx(co, rel=1.e-11)
    assert star.event == event
    if event == "None":
        assert star.type == 11 and star.mass == he
    else:
        assert star.mass_pre_sn == he


@pytest.mark.parametrize("mass, expected, event", [
    (1., 11, "None"), (1.44, 15, "Ia"), (1.83, 13, "ECSN"),
    (2.25, 13, "CCSN"), (40., 14, "PPISN"), (70., 15, "PISN"),
])
def test_helium_endpoint_does_not_extrapolate_past_shell_pole(mass, expected, event):
    star = _he(mass)
    star.type = 8
    star.age = max(star.tscls[4], star.tscls[5]) + 1.
    with np.errstate(all="raise"):
        star.StellarProp()
    assert star.type == expected and star.event == event
    assert np.isfinite([star.mass, star.L, star.R]).all()
    if event != "None":
        assert star.mass_pre_sn == mass


@pytest.mark.parametrize("core", [0.25, 0.5, 0.8, 1., 1.25])
def test_helium_giant_merger_recovers_input_core(core):
    star = _he(2.)
    binary = BinaryStar(star, _he(1.), period=100., max_evolution_steps=4)
    star.type = 9
    star.M_core = core
    binary.set_new_star(0)
    star.StellarProp()
    assert star.type in (8, 9)
    assert star.M_core == star.M_co_core == pytest.approx(core, rel=1.e-11)
    assert star.mass == star.mass_zams == 2.
