"""AGB shell growth, envelope loss and the ordering of terminal events."""

import numpy as np
import pytest

from popkin.stars import SingleStar


def _star(mass, z=0.02):
    return SingleStar(1, z, mass, max_evolution_steps=4)


@pytest.mark.parametrize("mass", [1., 3., 5., 7.])
def test_first_pulse_joins_the_two_shell_fits(mass):
    star = _star(mass)
    t_tp = star.tscls[13]
    m_he = star.GB[11]
    expected = m_he if m_he < 0.8 else 0.44 * m_he + 0.448
    star.age = np.nextafter(t_tp, 0.)
    star.StellarProp_H_star()
    assert star.type == 5 and star.M_core == m_he
    assert star.M_co_core == pytest.approx(expected, rel=1.e-10)
    before = star.L, star.R
    star.age = t_tp
    star.StellarProp_H_star()
    assert star.type == 6
    assert star.M_core == star.M_co_core == pytest.approx(expected, rel=1.e-10)
    np.testing.assert_allclose([star.L, star.R], before, rtol=1.e-10)


@pytest.mark.parametrize("mass", [1., 3., 5., 7.])
def test_third_dredge_up_changes_core_growth_and_its_inverse(mass):
    star = _star(mass)
    t_tp, t_end = star.tscls[13:15]
    star.age = t_tp + 0.7 * (t_end - t_tp)
    star.StellarProp_H_star()
    assert star.type == 6
    mc_du = star.lum_to_mc_gb(star.lums[8])
    raw = star.lum_to_mc_gb(star.L)
    efficiency = min(0.9, 0.3 + 0.001 * mass**5)
    assert mc_du < star.M_core < raw
    assert star.M_core == pytest.approx(mc_du + (1 - efficiency) * (raw - mc_du), rel=1.e-12)
    star.mass = star.M_core
    star.StellarCal()
    assert star.tn == pytest.approx(star.age, rel=1.e-13)
    star.StellarProp()
    assert star.type == (11 if mass < 7. else 12)
    assert star.mass == star.M_core == star.M_co_core
    assert star.age == 0. and star.event == "None"


@pytest.mark.parametrize("mass", [1., 5., 7., 10.])
def test_eagb_embedded_core_preserves_track_and_maps_to_helium_giant(mass):
    star = _star(mass)
    t_bagb = star.tscls[2] + star.tscls[3]
    star.age = 0.5 * (t_bagb + min(star.tscls[13], star.tscls[14]))
    star.StellarProp_H_star()
    assert star.type == 5
    he, co = star.M_core, star.M_co_core
    fits = star.tscls.copy(), star.lums.copy(), star.GB.copy()
    star.StellarProp_core()
    assert star.type == 5 and star.mass0 == star.mass == mass
    for actual, expected in zip((star.tscls, star.lums, star.GB), fits, strict=True):
        np.testing.assert_array_equal(actual, expected)
    star.mass = he
    star.StellarProp()
    assert star.type in (8, 9)
    assert star.mass0 == star.mass == he
    assert star.mass_zams == mass
    assert star.age >= star.t_ms
    assert star.M_co_core == star.M_core == pytest.approx(co, rel=1.e-10)


# Reference radii before separating the SSE envelope fit from the event clock.
@pytest.mark.parametrize("mass, radius", [
    (1., 0.12012726145717882), (5., 0.2472194244165289),
    (7., 0.3341916067184715), (8., 0.37667312197267455),
])
def test_eagb_core_radius_keeps_sse_interpolation(mass, radius):
    star = _star(mass)
    t_bagb = star.tscls[2] + star.tscls[3]
    star.age = t_bagb + 0.15 * (star.tscls[13] - t_bagb)
    star.StellarProp()
    assert star.type == 5
    assert star.R_core == pytest.approx(radius, rel=1.e-11)


@pytest.mark.parametrize("mass, stage, event", [
    (3., 6, "Ia"), (7., 6, "ECSN"), (8., 5, "ECSN"), (8.25, 5, "CCSN"), (20., 5, "CCSN"),
])
def test_timestep_lands_on_the_core_limit(mass, stage, event):
    star = _star(mass)
    terminal = star.tscls[14]
    assert star.tn == terminal
    star.age = terminal - 1.e-4
    star.StellarProp()
    assert star.type == stage
    assert star.M_co_core < star.GB[12]
    star.timestep()
    assert star.dt == pytest.approx(100., rel=1.e-8)
    star.age += star.dt / 1.e6
    star.StellarProp()
    assert star.event == event
    assert star.mass_pre_sn == mass
    assert star.age == 0.


@pytest.mark.parametrize("mass, threshold, wd, event", [(3., 1.44, 11, "Ia"), (7., 1.38, 12, "ECSN")])
@pytest.mark.parametrize("delta", [-1.e-6, 0., 1.e-6])
def test_pulse_envelope_loss_at_explosion_threshold(mass, threshold, wd, event, delta):
    star = _star(mass)
    star.type = 6
    star.mass = threshold + delta
    star.StellarCal()
    star.age = star.tn
    star.StellarProp()
    if delta < 0.:
        assert star.type == wd and star.event == "None"
        assert star.mass == star.M_co_core == threshold + delta
    else:
        assert star.event == event
        assert star.type == (15 if event == "Ia" else 13)
        assert star.mass_pre_sn == threshold + delta


@pytest.mark.parametrize("mass, z", [(55., 0.0001), (60., 0.0001), (60., 0.001), (60., 0.002)])
def test_massive_star_cannot_outgrow_its_helium_core(mass, z):
    star = _star(mass, z)
    t_bagb = star.tscls[2] + star.tscls[3]
    assert t_bagb <= star.tscls[14] <= star.tscls[13]
    assert star.GB[12] == star.GB[11]
    star.age = star.tscls[14]
    star.StellarProp()
    assert star.event == "CCSN"
    assert star.M_co_core == star.GB[11]


@pytest.mark.parametrize("mass", [1., 3., 5., 7., 10.])
def test_agb_radius_derivative(mass):
    star = _star(mass)
    lum = star.lums[7]
    dl = lum * 1.e-5
    for m in (mass, star.zpars[2] - 0.1):
        numerical = (star.r_agb(m, lum + dl) - star.r_agb(m, lum - dl)) / (2 * dl)
        assert star.dr_agb_dl(m, lum) == pytest.approx(numerical, rel=1.e-8)
