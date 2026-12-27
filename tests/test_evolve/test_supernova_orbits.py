"""Supernova impulses, limiting conic sections and binary event records."""

import numpy as np
import pytest

from popkin.constants import G, M_sun, R_sun, km, sec_per_year
from popkin.stars import BinaryStar, SingleStar
from popkin.stars.sn_binary import _solve_kepler_anomaly, post_supernova_orbit

GM = G * M_sun / (R_sun * km**2)


def _binary(m1=4., m2=2., axis=20.):
    stars = [SingleStar(1, 0.02, m, max_evolution_steps=8) for m in (m1, m2)]
    return BinaryStar(*stars, sep=axis, max_evolution_steps=8)


def _offset(row, prefix):
    return np.array([row[prefix + axis] for axis in "xyz"])


@pytest.mark.parametrize("ecc", [0., 0.8, 0.9999999, 1.0000001, 2., 5.])
def test_kepler_residual_across_periapsis(ecc):
    for mean in (0., 1.e-16, -1.e-10, 1.e-4, -0.8, 2., np.pi, 2. * np.pi, 10.):
        x = _solve_kepler_anomaly(ecc, mean)
        recovered = x - ecc * np.sin(x) if ecc < 1. else ecc * np.sinh(x) - x
        assert recovered == pytest.approx(mean, rel=2.e-14, abs=2.e-15)
    if ecc == 0.9999999:
        assert _solve_kepler_anomaly(ecc, 1.e-10) == pytest.approx(0.0006140719093316522, rel=1.e-12)


@pytest.mark.parametrize("ecc, mean", [(0., 3.), (0.7, -0.9), (0.9999999, 1.e-10), (0.99999, 2. * np.pi)])
def test_equal_impulses_only_move_the_barycentre(ecc, mean):
    kick = np.array([50., -11., 27.])
    result = post_supernova_orbit(10., ecc, 4., 2., kick=kick, kick2=kick, mean_anomaly=mean)
    assert result[:3] == ("bound", 10., ecc)
    assert result[3] == pytest.approx((8. / 6.) * np.sqrt(GM * 6. * 10. * (1. - ecc) * (1. + ecc))
                                      * km * sec_per_year / R_sun, rel=1.e-12)
    assert result[4] == pytest.approx(10. * (1. - ecc))
    np.testing.assert_allclose(result[5], kick)
    assert result[6:] == (None, None, None)


@pytest.mark.parametrize("axis", [1., 10., 100., 1.e5])
def test_exact_half_mass_loss_has_zero_escape_speed(axis):
    result = post_supernova_orbit(axis, 0., 4., 2., 1., 2.)
    assert result[0] == "disrupted" and result[1] == np.inf and result[2] == 1.
    assert result[4] == pytest.approx(axis)
    assert result[5] is None
    expected = np.array([0., -np.sqrt(GM * 6. / axis) / 3., 0.])
    for velocity in result[6:8]:
        np.testing.assert_allclose(velocity, expected, rtol=1.e-13)
    for shift, state in [(1.e-10, "bound"), (-1.e-10, "disrupted")]:
        near = post_supernova_orbit(axis, 0., 4., 2., 1. + shift, 2.)
        assert near[0] == state and 0. < near[1] < np.inf
        assert near[4] == pytest.approx(axis, rel=1.e-12)


def test_symmetric_mass_loss_from_circular_orbit():
    axis = 250.
    result = post_supernova_orbit(axis, 0., 4., 2., 2., 2.)
    assert result[0] == "bound"
    assert result[1] == pytest.approx(2. * axis)
    assert result[2] == pytest.approx(0.5)
    assert result[4] == pytest.approx(axis)
    np.testing.assert_allclose(result[5], [0., -np.sqrt(GM * 6. / axis) / 6., 0.])


def test_same_mass_loss_disrupts_at_periapsis_but_not_apastron():
    peri = post_supernova_orbit(20., 0.6, 4., 2., 2., 2., mean_anomaly=0.)
    apo = post_supernova_orbit(20., 0.6, 4., 2., 2., 2., mean_anomaly=np.pi)
    assert peri[0] == "disrupted" and peri[4] == pytest.approx(8.)
    assert apo[0] == "bound" and apo[1] * (1. + apo[2]) == pytest.approx(32.)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_hyperbolic_input_and_future_closest_approach(sign):
    result = post_supernova_orbit(10., 1.5, 3., 2., mean_anomaly=sign * (1.5 * np.sinh(1.) - 1.))
    assert result[0] == "disrupted"
    assert result[1] == pytest.approx(10.)
    assert result[2] == pytest.approx(1.5)
    assert result[4] == pytest.approx(5. if sign < 0. else 10. * (1.5 * np.cosh(1.) - 1.))
    assert result[8] == ("closing" if sign < 0. else "leaving")
    assert np.linalg.norm(result[6] - result[7]) == pytest.approx(np.sqrt(GM * 5. / 10.))


def test_hyperbolic_sampling_window_starts_at_periapsis():
    result = post_supernova_orbit(10., 1.5, 3., 2., reff=5.)
    assert result[4] == pytest.approx(5.)
    with pytest.raises(ValueError):
        post_supernova_orbit(10., 1.5, 3., 2., reff=4.9)


@pytest.mark.parametrize("radial", [-700., 700.])
def test_runaways_conserve_momentum_and_energy_with_two_kicks_and_impact(radial):
    initial = np.array([0., np.sqrt(GM * 6. / 20.), 0.])
    first = np.array([radial, 100., 250.])
    second = np.array([35., 27., 15.])
    kick2 = second.copy()
    result = post_supernova_orbit(20., 0., 4., 2., 1.4, 1.2, first, impact=10., kick2=kick2)
    np.testing.assert_array_equal(kick2, second)
    second[0] -= 10.
    v1, v2 = result[6:8]
    relative = initial + first - second
    assert result[0] == "disrupted"
    assert result[8] == ("closing" if radial < 0. else "leaving")
    assert result[4] == pytest.approx(result[1] * (result[2] - 1.) if radial < 0. else 20.)
    momentum = 1.4 * (initial / 3. + first) + 1.2 * (-2. * initial / 3. + second)
    np.testing.assert_allclose(1.4 * v1 + 1.2 * v2, momentum, rtol=1.e-12)
    assert (v1 - v2) @ (v1 - v2) == pytest.approx(relative @ relative - 2. * GM * 2.6 / 20.)
    assert np.cross([1., 0., 0.], relative) @ (v1 - v2) == pytest.approx(0., abs=1.e-9)


def test_radial_escape_does_not_divide_by_angular_momentum():
    speed = np.sqrt(GM * 6. / 10.)
    result = post_supernova_orbit(10., 0., 4., 2., kick=np.array([2. * speed, -speed, 0.]))
    assert result[0] == "disrupted"
    np.testing.assert_allclose(result[6] - result[7], [np.sqrt(2.) * speed, 0., 0.], atol=1.e-11)


@pytest.mark.parametrize("removed", [1, 2])
def test_simultaneous_destruction_and_companion_collapse(removed):
    binary = _binary()
    first, second = binary.star1, binary.star2
    gone, survivor = (first, second) if removed == 1 else (second, first)
    gone._type_ia()
    survivor.event = "CCSN"
    survivor.mass_pre_sn = survivor.mass
    survivor.mass = 1.4
    survivor.type = 13
    survivor.v_kick = np.array([10., 35., -12.])
    expected = survivor.v_kick.copy()
    expected[1] += (-4. if removed == 1 else 2.) / 6. * np.sqrt(GM * 6. / binary.sep)
    binary.update()
    assert binary.state == "disrupted"
    assert binary.data[0]["event"] == b"disrupt"
    assert np.isnan(_offset(binary.data[0], f"v{removed}_offset_")).all()
    np.testing.assert_allclose(_offset(binary.data[0], f"v{3 - removed}_offset_"), expected, rtol=1.e-12)
    np.testing.assert_allclose(_offset(survivor.data[0], "v_kick_"), [10., 35., -12.])


def test_pre_sn_orbit_includes_last_secular_step_and_bound_recoil():
    binary = _binary()
    # Previous masses 4+2, then 3.9+2.05 immediately before mass ejection.
    binary.save()
    binary.update_step()
    first, second = binary.star1, binary.star2
    first.mass_pre_sn, first.mass, first.event = 3.9, 2.8, "CCSN"
    first.v_kick = np.zeros(3)
    second.mass = 2.05
    binary.dt = 100.
    binary.jdot_wind = -0.01 * binary.jorb / binary.dt
    first.mdot_mt = -0.001
    initial = 20. * (3.9 + 2.05) / 6. * (0.99 * 4. * 2. / (3.9 * 2.05))**2
    final = initial * 4.85 / (2. * 4.85 - 5.95)
    binary.update()
    assert binary.sep == pytest.approx(final, rel=1.e-13)
    assert binary.ecc == pytest.approx(1.1 / 4.85, rel=1.e-13)
    assert binary.jorb == pytest.approx(binary._set_jorb(), rel=1.e-14)
    assert binary.jdot == first.mdot_mt == 0.
    assert first.event == "CCSN"
    binary.reset()
    binary.update()
    assert binary.sep == pytest.approx(final, rel=1.e-13)


def test_second_star_explosion_keeps_runaway_labels():
    binary = _binary()
    second = binary.star2
    second.event, second.mass_pre_sn, second.mass = "CCSN", 2., 1.4
    second.v_kick = np.array([300., -600., 180.])
    reference = post_supernova_orbit(20., 0., 2., 4., 1.4, 4., kick=second.v_kick)
    binary.update()
    row = binary.data[0]
    np.testing.assert_allclose(_offset(row, "v1_offset_"), reference[7])
    np.testing.assert_allclose(_offset(row, "v2_offset_"), reference[6])
    assert np.isnan(_offset(row, "v_offset_")).all()


@pytest.mark.parametrize("slot", [0, 1])
def test_merger_aic_kick_reaches_survivor(slot):
    a = SingleStar(12, 0.02, 1.1, max_evolution_steps=8)
    b = SingleStar(11, 0.02, 0.65, max_evolution_steps=8)
    binary = BinaryStar(a, b, sep=0.02, max_evolution_steps=8)
    binary.collision(slot)
    survivor = (a, b)[slot]
    assert survivor.data[1]["event"] == b"AIC"
    offset = _offset(binary.data[1], f"v{slot+1}_offset_")
    assert np.isfinite(offset).all()
    np.testing.assert_array_equal(offset, _offset(survivor.data[1], "v_kick_"))
    assert np.isnan(_offset(binary.data[1], f"v{2-slot}_offset_")).all()
