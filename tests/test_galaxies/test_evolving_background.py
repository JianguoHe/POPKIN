import unittest

import numpy as np
from galpy.potential import MWPotential2014, MiyamotoNagaiPotential, evaluateRforces, evaluatezforces

from popkin.galaxies.MW.potential import (
    RO_KPC, TIME_UNIT_GYR, _background_at_age, _background_parameters, galactic_orbit_potentials,
)


class EvolvingBackgroundTests(unittest.TestCase):
    def test_default_force_history(self):
        reference, evolving = galactic_orbit_potentials(enable_evolving_background=True)
        self.assertIs(reference, MWPotential2014)
        self.assertTrue(evolving.hasC)
        self.assertFalse(evolving.isNonAxi)
        bulge, disk, halo = reference
        compact = MiyamotoNagaiPotential(amp=disk._amp, a=1.95 / RO_KPC, b=disk._b)
        # At 6 Gyr the disk transition is halfway done, so each shape carries
        # 36.25% of today's disk mass. The halo has already passed the 9 Gyr break.
        x = 1. / 3.
        h6 = .88 + .12 * x**3 * (10. - 15. * x + 6. * x**2)
        expected = {
            13.: bulge + .45 * compact + .65 * halo,
            12.: bulge + .45 * compact + .65 * halo,
            6.: bulge + .3625 * compact + .3625 * disk + h6 * halo,
            0.: reference,
        }
        for tau, snapshot in expected.items():
            with self.subTest(tau=tau):
                self.assert_forces_equal(evolving, snapshot, tau)

    def test_custom_anchors_and_smbh(self):
        settings = dict(growth_start_gyr=11., halo_break_gyr=7.,
                        disk_initial_mass_fraction=.35, halo_initial_amplitude_fraction=.25,
                        halo_break_amplitude_fraction=.75, compact_disk_scale_kpc=2.4)
        reference, evolving = galactic_orbit_potentials(
            enable_smbh=True, enable_evolving_background=True, evolving_background_parameters=settings,
        )
        static, _ = galactic_orbit_potentials(enable_smbh=True)
        self.assertIs(reference, static)
        bulge, disk, halo, smbh = static
        compact = MiyamotoNagaiPotential(amp=disk._amp, a=2.4 / RO_KPC, b=disk._b)
        self.assert_forces_equal(evolving, bulge + .35 * compact + .25 * halo + smbh, 12.)
        self.assert_forces_equal(evolving, reference, 0.)

    def test_frozen_birth_fields_match_continuous_background(self):
        for overrides in (None, dict(growth_start_gyr=11., halo_break_gyr=7., compact_disk_scale_kpc=2.4,
                                     disk_initial_mass_fraction=0., halo_initial_amplitude_fraction=0.)):
            settings = _background_parameters(overrides)
            _, evolving = galactic_orbit_potentials(enable_evolving_background=True,
                                                   evolving_background_parameters=overrides)
            for tau in (13., 12., 10., 9., 8.1, 7., 4.4, .5, 0.):
                with self.subTest(overrides=overrides, tau=tau):
                    self.assert_forces_equal(evolving, _background_at_age(tau, settings), tau)

    def test_invalid_overrides(self):
        for overrides in ({"growth_start_gyr": 14.}, {"halo_break_gyr": 12.},
                          {"disk_initial_mass_fraction": 1.01}, {"halo_initial_amplitude_fraction": .9},
                          {"compact_disk_scale_kpc": 0.}, {"unexpected": 1.}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                galactic_orbit_potentials(enable_evolving_background=True, evolving_background_parameters=overrides)

    def assert_forces_equal(self, evolving, snapshot, tau):
        r = np.geomspace(.1, 50., 30) / RO_KPC
        for force in (evaluateRforces, evaluatezforces):
            np.testing.assert_allclose(
                force(evolving, r, .1, t=-tau / TIME_UNIT_GYR, use_physical=False),
                force(snapshot, r, .1, use_physical=False), rtol=1e-12,
            )
