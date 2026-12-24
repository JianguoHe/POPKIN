import unittest
from unittest.mock import patch

import numpy as np
import pytest

from popkin.kinematics.orbit import OrbitIntegrator
from popkin.kinematics.rotations import rotate_velocity_offset_to_galactocentric

pytestmark = pytest.mark.integration


class BirthVelocityTests(unittest.TestCase):
    def test_orbit_starts_from_sampled_birth_velocity(self):
        data = np.array(
            [
                (0.0, "thin_disk", 1.0, 2.0, 8.0, 0.2, 0.0, 10.0, 205.0, -3.0, 4.0),
                (1000.0, "thin_disk", 1.0, 2.0, 8.0, 0.2, 0.0, 10.0, 205.0, -3.0, 4.0),
            ],
            dtype=[
                ("time", "f8"), ("origin", "U16"), ("ini_x", "f8"),
                ("ini_y", "f8"), ("ini_rho", "f8"), ("ini_z", "f8"),
                ("ini_phi", "f8"), ("ini_vR", "f8"), ("ini_vT", "f8"),
                ("ini_vz", "f8"), ("ini_dist", "f8"),
            ],
        )
        integrator = OrbitIntegrator(data, "single", info_orbit={})
        with patch("popkin.kinematics.orbit.Orbit") as orbit_class:
            with patch.object(integrator, "integrate_segments"):
                integrator.integrate()

        initial_state = orbit_class.call_args.args[0]
        np.testing.assert_allclose(initial_state, [1.0, 10.0 / 220.0, 205.0 / 220.0,
                                                   0.2 / 8.0, -3.0 / 220.0, 0.0])

    def test_single_birth_propagates_across_gyr_and_through_disruption(self):
        from galpy.orbit import Orbit
        from galpy.potential import MWPotential2014
        import astropy.units as u

        full_track = [0., 1000., 1250., 1600.]
        for times, bar, spiral, evolving in (
            ([0.], False, False, False),
            (full_track, False, False, False),
            (full_track, True, True, False),
            (full_track, False, False, True),
            (full_track, True, True, True),
        ):
            with self.subTest(times=times, bar=bar, spiral=spiral, evolving=evolving):
                birth_tau = 9. if bar or evolving else None
                data = np.zeros(len(times), dtype=[
                    ("time", "f8"), ("origin", "U20"), ("bound", "?"),
                    ("type1", "U8"), ("type2", "U8"),
                ] + [(name, "f8") for name in (
                    "ini_x", "ini_y", "ini_z", "ini_rho", "ini_phi", "ini_dist",
                    "ini_vR", "ini_vT", "ini_vz", "v_offset_x", "v_offset_y", "v_offset_z",
                    "v1_offset_x", "v1_offset_y", "v1_offset_z", "v2_offset_x", "v2_offset_y", "v2_offset_z",
                )])
                data["time"] = times
                data["origin"] = "low_alpha_disk"
                data["bound"] = data["time"] < 1250.
                data["type1"] = "BH"
                data["type2"] = "MS"
                data["ini_x"] = data["ini_rho"] = 8.
                data["ini_vR"] = 15.
                data["ini_vT"] = 215.
                for name in ("v_offset_x", "v_offset_y", "v_offset_z"):
                    data[name] = np.nan
                integrator = OrbitIntegrator(data, "binary", info_orbit={}, enable_bar=bar, enable_spiral=spiral,
                                             enable_evolving_background=evolving, birth_lookback_gyr=birth_tau)
                integrator.integrate(single_birth=True)
                reference = Orbit([1., 15. / 220., 215. / 220., 0., 0., 0.], ro=8., vo=220.)
                if len(times) > 1:
                    ts = (np.array(times) - 1000. * (birth_tau or 0.)) * u.Myr
                    potential = integrator.gp if birth_tau is not None else MWPotential2014
                    reference.integrate(ts, potential, method="dop853_c")
                    bound = data["bound"]
                    np.testing.assert_allclose(integrator.orbit_pos_vel["R"][bound], reference.R(ts)[bound] / 8.)
                    np.testing.assert_allclose(integrator.orbit_pos_vel["star1_R"][~bound],
                                               reference.R(ts)[~bound] / 8., rtol=2e-6)
                else:
                    np.testing.assert_allclose(integrator.orbit_pos_vel["R"], [1.])

    def test_reused_single_star_propagates_earlier_kick_on_the_global_clock(self):
        import astropy.units as u
        from galpy.orbit import Orbit

        times = np.array([0., 500., 1000., 1300., 2000.])
        data = np.zeros(len(times), dtype=[("time", "f8"), ("origin", "U20")] + [
            (name, "f8") for name in ("ini_x", "ini_y", "ini_z", "ini_rho", "ini_phi", "ini_dist",
                                     "ini_vR", "ini_vT", "ini_vz", "v_kick_x", "v_kick_y", "v_kick_z")])
        data["time"] = times
        data["origin"] = ["low_alpha_disk", "low_alpha_disk", "", "low_alpha_disk", "low_alpha_disk"]
        data["ini_x"] = data["ini_rho"] = [8., 8., np.nan, 9., 9.]
        data["ini_vT"] = 220.
        kick = np.array([30., 12., 3.])
        for i, axis in enumerate("xyz"):
            data[f"v_kick_{axis}"] = np.nan
            data[f"v_kick_{axis}"][1] = kick[i]
        integrator = OrbitIntegrator(data, "single", info_orbit={}, enable_spiral=True,
                                     enable_evolving_background=True, base_seed=42)
        integrator.integrate()
        ts = (times - 2000.) * u.Myr
        initial = Orbit([9./8., 0., 1., 0., 0., 0.], ro=8., vo=220.)
        initial.integrate(ts[:2], integrator.gp, method="dop853_c")
        state = initial.getOrbit()[-1].copy()
        state[[1, 2, 4]] += rotate_velocity_offset_to_galactocentric(kick, random_seed=42_000_001) / 220.
        kicked = Orbit(state, ro=8., vo=220.)
        kicked.integrate(ts[1:], integrator.gp, method="dop853_c")
        np.testing.assert_allclose(integrator.orbit_pos_vel["R"][3:], kicked.getOrbit()[-2:, 0], rtol=2e-6)
        self.assertTrue(np.isnan(integrator.orbit_pos_vel["R"][2]))

    def test_orbit_rejects_rows_without_birth_velocities(self):
        data = np.array(
            [(0.0, "thin_disk", 1.0, 2.0, 8.0, 0.2, 0.0, 4.0),
             (1000.0, "thin_disk", 1.0, 2.0, 8.0, 0.2, 0.0, 4.0)],
            dtype=[
                ("time", "f8"), ("origin", "U16"), ("ini_x", "f8"),
                ("ini_y", "f8"), ("ini_rho", "f8"), ("ini_z", "f8"),
                ("ini_phi", "f8"), ("ini_dist", "f8"),
            ],
        )
        integrator = OrbitIntegrator(data, "single", info_orbit={})
        with self.assertRaisesRegex(ValueError, "requires Agama birth velocities"):
            integrator.integrate()


if __name__ == "__main__":
    unittest.main()
