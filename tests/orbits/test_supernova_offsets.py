"""The Galactic integrator must apply each recorded impulse exactly once."""

import numpy as np
import pytest
from galpy.orbit import Orbit

from popkin.kinematics.orbit import OrbitIntegrator
from popkin.kinematics.rotations import rotate_velocity_offset_to_galactocentric

pytestmark = pytest.mark.integration

_COMPONENTS = ("vR", "vT", "vz")


def _track(times, bound):
    fields = [(f"{prefix}_offset_{axis}", "f8") for prefix in ("v", "v1", "v2") for axis in "xyz"]
    rows = np.zeros(len(times), dtype=[
        ("time", "f8"), ("bound", "?"), ("type1", "U8"), ("type2", "U8"), *fields,
    ])
    rows["time"], rows["bound"] = times, bound
    rows["type1"], rows["type2"] = "NS", "MS"
    for name, _ in fields:
        rows[name] = np.nan
    return rows


def _kick(rows, index, prefix, vector):
    for axis, value in zip("xyz", vector, strict=True):
        rows[f"{prefix}_offset_{axis}"][index] = value
    return rotate_velocity_offset_to_galactocentric(np.array(vector), random_seed=42_000_000 + index) / 220.


def _velocity(integrator, prefix, row):
    return np.array([integrator.orbit_pos_vel_temp[prefix + col][row] for col in _COMPONENTS])


def _orbit():
    return Orbit([1., 0., 1., 0., 0., 0.], ro=8., vo=220.)


def test_final_bound_recoil_and_shared_runaway_rotation_at_disruption():
    data = _track([0., 1., 1., 1.], [True, True, False, False])
    recoil = _kick(data, 1, "v", [13., 27., -5.])
    first = _kick(data, 2, "v1", [70., 0., 16.])
    second = _kick(data, 2, "v2", [-35., 0., -8.])
    later = _kick(data, 3, "v2", [3., 5., -20.])
    integrator = OrbitIntegrator(data, "binary", info_orbit={})
    reference = integrator._integrate_galactic_segment(_orbit(), np.array([0., 1.]))[-1, [1, 2, 4]]
    integrator.integrate_binary(_orbit())
    centre = reference + recoil
    np.testing.assert_allclose(_velocity(integrator, "", 1), centre, atol=1.e-12)
    np.testing.assert_allclose(_velocity(integrator, "star1_", 2), centre + first, atol=1.e-12)
    np.testing.assert_allclose(_velocity(integrator, "star2_", 2), centre + second, atol=1.e-12)
    np.testing.assert_allclose(_velocity(integrator, "star2_", 3), centre + second + later, atol=1.e-12)
    np.testing.assert_allclose(first + 2. * second, 0., atol=1.e-15)


def test_disruption_on_first_row_and_later_massless_component():
    data = _track([0., 0.], [False, False])
    data["type2"][1] = "massless"
    first = _kick(data, 0, "v1", [10., 13., 2.])
    second = _kick(data, 0, "v2", [-10., 2., 0.])
    integrator = OrbitIntegrator(data, "binary", info_orbit={})
    integrator.integrate_binary(_orbit())
    np.testing.assert_allclose(_velocity(integrator, "star1_", 0), [0., 1., 0.] + first)
    np.testing.assert_allclose(_velocity(integrator, "star2_", 0), [0., 1., 0.] + second)
    assert np.isnan(_velocity(integrator, "star2_", 1)).all()


def test_multiple_impulses_and_last_row_are_counted_once():
    data = _track([0., 0., 0., 0.], [True] * 4)
    impulses = [_kick(data, i, "v", [10., -4., 30.]) for i in range(4)]
    integrator = OrbitIntegrator(data, "binary", info_orbit={})
    final = integrator.integrate_segments(_orbit(), "binary")
    for i, change in enumerate(np.cumsum(impulses, axis=0)):
        np.testing.assert_allclose(_velocity(integrator, "", i), [0., 1., 0.] + change)
    np.testing.assert_allclose(final.vxvv[0, [1, 2, 4]], _velocity(integrator, "", -1))


def test_disruption_after_unsampled_gap_uses_propagated_centre():
    data = _track([0., 10.], [True, False])
    data["type1"][1] = "massless"
    kick = _kick(data, 1, "v2", [0., 17., 2.])
    integrator = OrbitIntegrator(data, "binary", info_orbit={})
    initial = Orbit([1., 0.1, 0.8, 0.01, 0.1, 0.], ro=8., vo=220.)
    expected = integrator._integrate_galactic_segment(initial, np.array([0., 10.]))[-1]
    integrator.integrate_binary(Orbit(initial.vxvv[0], ro=8., vo=220.))
    assert np.isnan(_velocity(integrator, "star1_", 1)).all()
    np.testing.assert_allclose(_velocity(integrator, "star2_", 1), expected[[1, 2, 4]] + kick, atol=1.e-12)
