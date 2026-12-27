"""Main-sequence lifetimes, radii, hook corrections and stage boundaries."""

import numpy as np
import pytest

from popkin.stars import SingleStar


def _star(z, mass):
    return SingleStar(1, z, mass, max_evolution_steps=2)


# Independent evaluation of Hurley et al. (2000), eqs. 4, 7, 8 and 9/9a,
# summing powers of log10(Z/0.02) directly from the Fortran SSE zdata.h tables.
@pytest.mark.parametrize("z, mass, t_bgb, mu, l_tms, r_tms", [
    (0.0001, 0.1, 2198417.77690172, 0.5, 0.00326115047859295, 0.82267938500602),
    (0.0001, 100., 3.499351921914, 0.999532170574346, 3053003.36566289, 22.5781624359783),
    (0.0009, 1.05, 5294.51744314021, 0.864968198116232, 8.41000505332049, 2.74896131160851),
    (0.001, 1.3, 2695.4682570197, 0.953359408629597, 16.8044509186065, 2.48575934917502),
    (0.004, 1., 7677.91933942363, 0.831395061647438, 4.36030998562734, 2.12544096457879),
    (0.02, 1., 11582.2423640395, 0.8050186, 2.1196996636081, 1.62397764181726),
    (0.02, 1.45, 3125.45798439113, 0.968473777669847, 9.11452847350497, 2.52451574453765),
    (0.02, 5., 104.444302403955, 0.995900732511179, 1508.86383840737, 6.14133283056344),
    (0.03, 50., 4.02814711703744, 0.998889872318633, 860036.670594363, 53.9948411217754),
])
def test_main_sequence_endpoints(z, mass, t_bgb, mu, l_tms, r_tms):
    star = _star(z, mass)
    np.testing.assert_allclose(
        [star.t_bgb(), star.t_hook_ratio(), star.l_tms(), star.r_tms()],
        [t_bgb, mu, l_tms, r_tms], rtol=1e-13,
    )
    assert star.tscls[1] == star.t_bgb()
    assert star.lums[2] == star.l_tms()
    assert 0 < star.t_ms < star.tscls[1]


def test_fits_use_effective_mass_and_leave_state_unchanged():
    star = _star(0.02, 1.)
    star.mass0, star.mass = 2., 0.8
    for fit in (star.t_bgb, star.t_hook_ratio, star.l_tms, star.r_tms, star.dt_bgb_dm, star.dt_bgb_dz):
        assert fit() == fit(2.)
        assert fit(50) == fit(50.)
    assert (star.mass_zams, star.mass0, star.mass) == (1., 2., 0.8)


@pytest.mark.parametrize("z, floor", [
    (0.0001, 0.99), (0.001, 0.9799999998699194), (0.002, 0.9709691),
    (0.004, 0.9619382001300805), (0.01, 0.95), (0.03, 0.95),
])
def test_lifetime_uses_hurley_metallicity_floor_or_hook(z, floor):
    low, high = _star(z, 0.8), _star(z, 10.)
    assert low.zpars[8] == pytest.approx(floor, rel=1e-13)
    assert low.t_hook_ratio() < floor < high.t_hook_ratio()
    assert low.t_ms == pytest.approx(floor * low.t_bgb(), rel=1e-13)
    assert high.t_ms == high.t_hook == high.t_hook_ratio() * high.t_bgb()


def test_hook_can_end_while_the_star_is_still_on_the_main_sequence():
    star = _star(0.02, 1.2)
    assert star.l_hook() != 0. and star.r_hook() != 0.
    assert star.t_hook < star.t_ms
    for age in (star.t_hook, (star.t_hook + star.t_ms) / 2):
        star.age = age
        star.StellarProp()
        assert star.type == 1
    star.age = star.t_ms
    star.StellarProp()
    assert star.type == 2


@pytest.mark.parametrize("mass", [1.2, 5., 20.])
def test_steps_land_on_hook_boundaries_and_resolve_the_turn(mass):
    star = _star(0.02, mass)
    end = star.t_hook
    start = 0.99 * end
    star.age = start - 0.005 * end
    star.timestep()
    assert star.age + star.dt / 1e6 == pytest.approx(start, rel=1e-13)
    star.age = start
    star.timestep()
    assert star.dt / 1e6 == pytest.approx(0.001 * end, rel=1e-13)
    star.age = end - 0.0002 * end
    star.timestep()
    assert star.age + star.dt / 1e6 == pytest.approx(end, rel=1e-13)
    if mass == 1.2:
        # t_hook can precede the TMS even when the star has a hook.
        assert end < star.t_ms
        star.age = end
        star.timestep()
        assert star.dt / 1e6 == pytest.approx(0.02 * star.t_ms)


def test_no_refinement_without_a_hook_or_on_helium_main_sequence():
    for star in (_star(0.02, 0.8), SingleStar(7, 0.02, 3., max_evolution_steps=2)):
        star.age = 0.995 * star.t_hook
        star.timestep()
        assert star.dt / 1e6 == pytest.approx(0.02 * star.t_ms)


def test_hook_time_follows_the_accepted_mass():
    star = _star(0.02, 2.)
    star.age = 0.5 * star.t_ms
    previous = star.t_hook
    star.dt = 1e4
    star.mdot_mt = -0.2 / star.dt
    star.update()
    assert star.t_hook != previous
    assert star.t_hook == pytest.approx(star.t_hook_ratio() * star.t_bgb(), rel=1e-13)
    assert star.age == pytest.approx(0.5 * star.t_ms)


@pytest.mark.parametrize("z, mass", [(0.0003, 0.5), (0.001, 1.), (0.004, 1.3), (0.02, 5.), (0.025, 20.)])
def test_bgb_time_derivatives(z, mass):
    star = _star(z, mass)
    dm, dz = mass * 1e-5, z * 1e-5
    dt_dm = (star.t_bgb(mass + dm) - star.t_bgb(mass - dm)) / (2 * dm)
    dt_dz = (_star(z + dz, mass).t_bgb() - _star(z - dz, mass).t_bgb()) / (2 * dz)
    np.testing.assert_allclose([star.dt_bgb_dm(), star.dt_bgb_dz()], [dt_dm, dt_dz], rtol=1e-7)


@pytest.mark.parametrize("z", [0.0001, 0.001, 0.02, 0.03])
def test_tms_radius_interpolation(z):
    star = _star(z, 2.)
    low = star.msp[62]
    high = low + 0.1
    r1, r2 = star.r_tms(low), star.r_tms(high)
    np.testing.assert_array_equal(star.msp[63:65], [r1, r2])
    for fraction in (0.01, 0.25, 0.5, 0.99):
        radius = star.r_tms(low + 0.1 * fraction)
        assert radius == pytest.approx((1 - fraction) * r1 + fraction * r2, rel=1e-13)


def test_low_mass_radius_floor_and_metal_poor_luminosity_exponent():
    low_mass = _star(0.001, 0.2)
    assert low_mass.r_tms() == 1.5 * low_mass.r_zams()
    for m, expected in [(1., 10.), (1.05, 15.), (1.1, 20.)]:
        assert _star(0.0009, m).l_eta() == pytest.approx(expected)
        assert _star(np.nextafter(0.0009, 1.), m).l_eta() == 10.


@pytest.mark.parametrize("z", [0.0001, 0.001, 0.02, 0.03])
def test_hook_starts_above_threshold(z):
    m_hook = _star(z, 1.).zpars[1]
    for mass in (m_hook - 1e-6, m_hook):
        star = _star(z, mass)
        assert star.l_hook() == star.r_hook() == 0.
    star = _star(z, m_hook + 1e-6)
    assert star.l_hook() > 0. and star.r_hook() > 0.


# Fixed-mass samples from POPKIN before the refactor, including the final 1% of the hook.
@pytest.mark.parametrize("z, mass, age_fraction, luminosity, radius", [
    (0.0001, 1.05, 0.75, 4.39512413590219, 1.03427944410879),
    (0.001, 1.1, 0.995, 9.3496749745414, 2.5898609283609),
    (0.004, 1.3, 0.995, 10.7990634563196, 2.2566978771204),
    (0.02, 0.5, 0.8, 0.088813894514308, 0.587280687157276),
    (0.02, 1.2, 0.8, 2.78733969796822, 1.49291414258034),
    (0.02, 2., 0.995, 29.1343375335431, 4.06518424898618),
    (0.02, 5., 0.995, 1258.65026295536, 7.29835450835395),
    (0.03, 20., 0.9, 98978.365837628, 15.7877557175432),
])
def test_main_sequence_path_and_transition_to_hg(z, mass, age_fraction, luminosity, radius):
    star = _star(z, mass)
    star.age = age_fraction * star.t_ms
    star.StellarProp()
    assert star.type in (0, 1) and star.M_core == 0.
    np.testing.assert_allclose([star.L, star.R], [luminosity, radius], rtol=1e-12)

    star.age = np.nextafter(star.t_ms, 0.)
    star.StellarProp()
    assert star.type in (0, 1)
    np.testing.assert_allclose([star.L, star.R], [star.l_tms(), star.r_tms()], rtol=1e-12)
    star.age = star.t_ms
    # Check the raw HG fit before StellarProp_core applies the envelope correction.
    star.StellarProp_H_star()
    assert star.type == 2
    np.testing.assert_allclose([star.L, star.R], [star.l_tms(), star.r_tms()], rtol=1e-12)


def test_envelope_correction_at_start_of_hg():
    star = _star(0.03, 20.)
    star.age = star.t_ms
    star.StellarProp()
    assert star.type == 2
    # Preserve the existing corrected values separately from the TMS fit.
    np.testing.assert_allclose([star.L, star.R], [128009.06770012333, 17.619236847539735], rtol=1e-12)
