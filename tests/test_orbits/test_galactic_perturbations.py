"""Force checks for the production bar/spiral models."""

import unittest

import numpy as np
import pytest
from galpy.orbit import Orbit
from galpy.potential import MWPotential2014, evaluateRforces, evaluatephitorques, evaluatezforces
from galpy.util._load_extension_libs import load_libgalpy

from popkin.galaxies.MW.potential import TIME_UNIT_GYR, galactic_orbit_potentials
from popkin.kinematics.orbit import OrbitIntegrator

pytestmark = pytest.mark.integration


class GalacticPerturbationTests(unittest.TestCase):
    def test_default_uses_unmodified_axisymmetric_potential(self):
        background, potential = galactic_orbit_potentials()
        self.assertIs(background, MWPotential2014)
        self.assertIs(potential, MWPotential2014)

    @unittest.skipUnless(load_libgalpy()[1], "galpy C extension required")
    def test_bar_growth_and_azimuthal_mean_force(self):
        background, bar = galactic_orbit_potentials(enable_bar=True)
        self.assertTrue(bar.hasC)
        r, z = .6, .035
        initial = dict(phi=.7, t=-9.4 / TIME_UNIT_GYR, use_physical=False)
        self.assertAlmostEqual(evaluatezforces(bar, r, z, **initial), evaluatezforces(background, r, z, **initial))
        angles = np.arange(127) * (2 * np.pi / 127)
        # Independent azimuth sampling, including during the exchange of shapes.
        for age in (8.5, 7.5, 0.):
            t = -age / TIME_UNIT_GYR
            for force in (evaluateRforces, evaluatezforces):
                bg = force(background, r, z, use_physical=False)
                sampled = np.array([force(bar, r, z, phi=phi, t=t, use_physical=False) for phi in angles])
                self.assertLess(abs(sampled.mean() / bg - 1), 5e-4)
                self.assertGreater(np.ptp(sampled) / abs(bg), .01)

    @unittest.skipUnless(load_libgalpy()[1], "galpy C extension required")
    def test_independent_spiral_arm_uses_configured_peak_force_and_width(self):
        tau, speed, phase = 4.5, 30., .4
        width, strength = .35, .02
        background, spiral = galactic_orbit_potentials(
            enable_spiral=True, spiral_parameters={"episodes": [(tau, speed, phase)],
                                                  "force_ratio": strength, "width_gyr": width})
        self.assertTrue(spiral.hasC)
        for offset, amplitude in ((0., 1.), (width, np.exp(-.5))):
            t = (-tau + offset) / TIME_UNIT_GYR
            crest = phase + (speed * 8 / 220) * t
            torque = evaluatephitorques(spiral, 1., 0., phi=crest + np.pi / 8, t=t, use_physical=False)
            bg_radial = evaluateRforces(background, 1., 0., use_physical=False)
            self.assertAlmostEqual(abs(torque / bg_radial), strength * amplitude, places=10)


    @unittest.skipUnless(load_libgalpy()[1], "galpy C extension required")
    def test_long_kicked_escape_with_spiral_returns_finite_trajectory(self):
        # Post-kick state of a population test. The 5 Gyr orbit reaches
        # |z|>200 kpc, where the unguarded native spiral R force overflows.
        initial = [1.45745, -.58270, 2.49954, .00325, .38278, 2.12679]
        times = np.array([-4995.456, -4800., -3000., -1500., 0.])
        data = np.zeros(2, dtype=[('time', 'f8')])
        data['time'] = [0., 5000.]
        integrator = OrbitIntegrator(data, 'single', {}, enable_evolving_background=True,
                                    enable_bar=True, enable_spiral=True,
                                    evolving_background_parameters={"disk_initial_mass_fraction": .45,
                                                                    "halo_initial_amplitude_fraction": .65})
        orbit = Orbit(initial, ro=8., vo=220.)
        guarded = integrator._integrate_galactic_segment(orbit, times)
        self.assertTrue(np.isfinite(guarded).all())
        self.assertGreater(guarded[-1, 3] * 8., 200.)
        # The short progenitor segment feels the full spiral potential.
        exact = Orbit(initial, ro=8., vo=220.)
        exact.integrate(times[:2] / (1e3 * TIME_UNIT_GYR), pot=integrator.gp, method='dop853_c')
        np.testing.assert_allclose(guarded[:2], exact.getOrbit(), atol=2e-8, rtol=2e-8)


if __name__ == "__main__":
    unittest.main()
