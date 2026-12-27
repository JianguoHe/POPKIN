"""Core helium burning, blue loops and the transition to a stripped star."""

import numpy as np
import pytest

from popkin.stars import SingleStar


def _star(mass, z=0.02):
    return SingleStar(1, z, mass, max_evolution_steps=4)


def _at_fraction(star, tau):
    star.age = star.tscls[2] + tau * star.tscls[3]
    star.StellarProp_H_star()
    assert star.type == 4


@pytest.mark.parametrize("mass", [1., 3., 20.])
def test_trial_fits_use_the_requested_mass(mass):
    star = _star(5.)
    ref = _star(mass)
    for name in ("l_hei", "l_bagb", "blue_loop_fraction"):
        assert getattr(star, name)(int(mass)) == pytest.approx(getattr(ref, name)(), rel=1.e-13)
    assert star.mass0 == star.mass == 5.
    assert ref.t_he() == ref.tscls[3]


# Values from the SSE prescriptions in POPKIN before the CHeB refactor.
@pytest.mark.parametrize("mass, z, blue, lum, radius", [
    (1., 0.02, 1., 75.98008090749725, 13.29540930771153),
    (3., 0.02, 0.8015546573076093, 141.48098395856192, 16.917815041876164),
    (5., 0.0001, 1., 3947.187642897604, 11.565227022596961),
    (20., 0.02, 0.029578158352511246, 147790.73155310214, 972.0845181675791),
    (30., 0.02, 0., 344659.83321603393, 1489.9002691458452),
])
def test_cheb_midpoint(mass, z, blue, lum, radius):
    star = _star(mass, z)
    _at_fraction(star, 0.5)
    assert star.blue_loop_fraction() == pytest.approx(blue, rel=1.e-12)
    assert star.M_core == pytest.approx((star.GB[10] + star.GB[11]) / 2)
    np.testing.assert_allclose([star.L, star.R], [lum, radius], rtol=1.e-12)


@pytest.mark.parametrize("z", [0.0001, 0.002, 0.02, 0.03])
def test_ignition_just_above_helium_flash_boundary(z):
    m_hef = _star(1., z).zpars[2]
    low = _star(m_hef, z)
    _at_fraction(low, 0.)
    assert low.L == pytest.approx(low.lums[5])
    for mass in (np.nextafter(m_hef, np.inf), m_hef + 1.e-15, m_hef + 1.e-9):
        star = _star(float(mass), z)
        _at_fraction(star, 0.)
        assert star.L == star.lums[4]
        assert star.R == pytest.approx(star.r_gb(star.mass, star.L))
        assert star.t_he() == pytest.approx(low.t_he(), rel=1.e-7)
        assert star.l_bagb() == pytest.approx(low.l_bagb(), rel=1.e-7)


@pytest.mark.parametrize("mass, z", [(2., 0.02), (5., 0.02), (12., 0.03)])
def test_intermediate_mass_loop_starts_at_luminosity_minimum(mass, z):
    star = _star(mass, z)
    start = 1. - star.blue_loop_fraction()
    _at_fraction(star, start / 2)
    assert star.L == pytest.approx(star.lums[5] * (star.lums[4] / star.lums[5])**0.125)
    _at_fraction(star, start)
    assert star.L == pytest.approx(star.lums[5], rel=1.e-12)
    assert star.R == pytest.approx(star.r_gb(mass, star.L))


@pytest.mark.parametrize("mass, z", [(5., 0.0001), (20., 0.02), (30., 0.02)])
def test_hg_connects_to_helium_ignition_above_m_fgb(mass, z):
    star = _star(mass, z)
    assert mass > star.zpars[3]
    star.age = np.nextafter(star.tscls[2], 0.)
    star.StellarProp_H_star()
    assert star.type == 2
    end = star.L, star.R, star.M_core
    _at_fraction(star, 0.)
    np.testing.assert_allclose([star.L, star.R, star.M_core], end, rtol=1.e-10)


@pytest.mark.parametrize("mass", [20., 25., 30.])
def test_massive_star_loop_ends_on_agb_radius(mass):
    star = _star(mass)
    blue = star.blue_loop_fraction()
    _at_fraction(star, blue)
    assert star.R == star.rg == pytest.approx(star.r_agb(mass, star.L))
    assert star.M_core == pytest.approx(star.GB[10] + blue * (star.GB[11] - star.GB[10]))


@pytest.mark.parametrize("mass", [2., 25.])
def test_short_initial_phase_is_resolved(mass):
    star = _star(mass)
    blue = star.blue_loop_fraction()
    duration = (1. - blue if mass < star.zpars[3] else blue) * star.tscls[3]
    assert 0. < duration < 0.01 * star.tscls[3]
    _at_fraction(star, 0.)
    star.timestep()
    assert 0. < star.dt / 1.e6 <= duration / 10 + 1.e-14
    if mass == 2.:
        r_hei = star.R
        star.age += star.dt / 1.e6
        star.StellarProp_H_star()
        assert 0.9 < star.R / r_hei < 1.
    end = star.tscls[2] + duration
    star.age = end - duration / 20
    star.timestep()
    assert star.age + star.dt / 1.e6 == pytest.approx(end, rel=1.e-13)
    star.age = end
    star.timestep()
    assert star.dt / 1.e6 == pytest.approx(0.01 * star.tscls[3])


@pytest.mark.parametrize("mass, z", [(1., 0.02), (5., 0.02), (5., 0.0001), (30., 0.02)])
def test_long_or_absent_loop_keeps_ordinary_timestep(mass, z):
    star = _star(mass, z)
    _at_fraction(star, 0.)
    star.timestep()
    assert star.dt / 1.e6 == pytest.approx(0.01 * star.tscls[3])


@pytest.mark.parametrize("mass, tau", [(1., 0.3), (3., 0.1), (5., 0.8), (20., 0.01), (30., 0.6)])
def test_stripping_keeps_fraction_of_full_he_lifetime(mass, tau):
    star = _star(mass)
    _at_fraction(star, tau)
    core = star.M_core
    star.mass = core + 1.e-7
    star.StellarProp()
    thin = star.L, star.R
    star.mass = core
    star.StellarProp()
    assert star.type == 7 and star.M_core == 0.
    assert star.mass0 == star.mass == core
    assert star.mass_zams == mass
    assert star.age / star.t_ms == pytest.approx(tau)
    np.testing.assert_allclose([star.L, star.R], thin, rtol=1.e-9)


def test_subthreshold_helium_star_has_wd_properties_immediately():
    star = _star(2.)
    _at_fraction(star, 0.375)
    star.mass = star.zpars[10] - 1.e-8
    star.StellarProp()
    assert star.type == 10 and star.M_core == star.mass
    assert star.age == pytest.approx(0.375 * star.t_he_ms(star.mass))
    assert star.R == pytest.approx(star.white_dwarf_radius(star.mass))
    state = star.age, star.L, star.R, star.M_core
    star.StellarProp()
    assert (star.age, star.L, star.R, star.M_core) == state
