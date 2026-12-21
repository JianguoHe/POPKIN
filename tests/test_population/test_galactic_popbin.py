"""Regression tests for Galactic POPBIN window masses and time weights."""

import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from popkin.config import controls_default
from popkin.drivers._galactic_births import galactic_step_counts
from popkin.galaxies import MilkyWay
from popkin.galaxies.MW.birth_chemistry import SOLAR_Z, metallicity_marginal
from popkin.galaxies.MW.birth_radial import DiskBirthRadialProfile
from popkin.stars.binary_star import BinaryStar
from popkin.stars.single_star import SingleStar


class GalacticPopbinTests(unittest.TestCase):
    def test_metallicity_cuts_formation_mass_in_each_window(self):
        galaxy = MilkyWay()
        windows = galaxy.population_birth_windows()
        self.assertEqual(len(windows), 24)
        self.assertTrue(all(w.tau_max - w.tau_min == 1. for w in windows))
        young = next(w for w in windows if w.tau_min == 0.)
        # The youngest Gaussian MDF has tails outside even the default Z range.
        expected = galaxy.formed_mass - (young.unrestricted_formed_mass - young.formed_mass)
        self.assertAlmostEqual(sum(w.formed_mass for w in windows), expected, delta=1e-4)
        narrow = MilkyWay(Z=(.002, .003)).population_birth_windows()
        full_by_key = {(w.origin, w.tau_min, w.tau_max): w.formed_mass for w in windows}
        donor_mass = sum(w.formed_mass for w in narrow if w.tau_min == 12. and
                         w.origin in ("bulge", "high_alpha_disk"))
        donor_full = full_by_key["bulge", 12., 13.] + full_by_key["high_alpha_disk", 12., 13.]
        donor_mdf = metallicity_marginal("high_alpha_disk", 12.)
        self.assertAlmostEqual(donor_mass / donor_full, np.diff(donor_mdf.metallicity_cdf([.002, .003]))[0])
        for window in narrow:
            if window.tau_min == 12. and window.origin in ("bulge", "high_alpha_disk"):
                continue
            if window.tau_min == 0.:
                continue
            key = (window.origin, window.tau_min, window.tau_max)
            mdf = metallicity_marginal(window.origin, (window.tau_min + window.tau_max) / 2)
            fraction = mdf.metallicity_cdf(.003) - mdf.metallicity_cdf(.002)
            self.assertAlmostEqual(window.formed_mass / full_by_key[key], fraction)
        self.assertLess(len(narrow), len(windows))
        tail = MilkyWay(Z=(.05, .06)).population_birth_windows()
        self.assertEqual([(w.origin, w.tau_min, w.tau_max) for w in tail], [("low_alpha_disk", 0., 1.)])

    def test_young_disk_mass_matches_radius_integral(self):
        bounds = (.009, .0092)
        galaxy = MilkyWay(Z=bounds)
        young = next(w for w in galaxy.population_birth_windows() if w.tau_min == 0.)
        epoch = (0., 1.)
        edges = controls_default.milky_way_birth_radius_edges_kpc
        profile = DiskBirthRadialProfile(
            edges, controls_default.milky_way_birth_radial_fractions["low_alpha_disk"][epoch],
            controls_default.milky_way_disk_qdf_parameters["low_alpha_disk"][epoch]["hr"],
        )
        lo, hi = np.log10(np.array(bounds) / SOLAR_Z)

        def selected_density(radius):
            shift = .074 * (radius - 8.)
            return profile.pdf(radius) * (ndtr((hi + shift) / .05) - ndtr((lo + shift) / .05))

        fraction = quad(selected_density, *profile.support, points=edges[1:-1])[0]
        np.testing.assert_allclose(young.metallicity_fraction, fraction, rtol=1e-5)
        np.testing.assert_allclose(young.formed_mass, 1e9 * galaxy.low_alpha_disk.sfr(.5) * fraction, rtol=1e-5)

    def test_counts_use_forward_steps_in_left_closed_birth_window(self):
        galaxy = MilkyWay(Z=(.008, .009))
        windows = galaxy.population_birth_windows()
        window = next(w for w in windows if w.origin == "low_alpha_disk" and w.tau_min == 3.)
        formed_systems = sum(w.formed_mass for w in windows) / galaxy.average_system_mass
        weight = 1e-6  # An intrinsic binary grid-cell weight, not 1 / grid size.
        times = np.array([0., 3000., 3500., 3500., 3950., 4000., 4500.])
        dt, rate, num = galactic_step_counts(times, window, weight, formed_systems)
        expected = weight * formed_systems * np.array([0., .5, 0., .45, .05, 0., 0.])
        np.testing.assert_allclose(num, expected)
        np.testing.assert_allclose(num, rate * dt * 1e6)
        self.assertAlmostEqual(num.sum(), weight * formed_systems)
        with self.assertRaisesRegex(ValueError, "missing a birth-window boundary"):
            galactic_step_counts(times[times != 3000.], window, weight, formed_systems)

    def test_special_binary_steps_stop_at_integer_gyr(self):
        binary = BinaryStar(SingleStar(type=1, mass=1., Z=.01), SingleStar(type=1, mass=1., Z=.01),
                            sep=1000., max_evolution_time_myr=4000., max_evolution_steps=16)
        # The short post-event step still needs clipping when the next
        # window edge is one representable time increment away.
        binary.time = np.nextafter(3e9, -np.inf)
        to_boundary = 3e9 - binary.time
        binary.update_time(use_min_timestep=True)
        self.assertEqual(binary.time, 3e9)
        self.assertEqual(binary.dt, to_boundary)
        self.assertEqual(binary.star1.time, 3e9)

        # After both stars disappear, the sparse track still records window edges.
        binary.time = 2.5e9
        binary.star1.time = binary.star2.time = binary.time
        binary.star1.type = binary.star2.type = 15
        binary.state = "disrupted"
        binary.evolve()
        np.testing.assert_array_equal(binary.data["time"], [2500., 3000., 4000.])

    def test_bulge_steps_use_integrated_sfr(self):
        galaxy = MilkyWay()
        window = next(w for w in galaxy.population_birth_windows() if w.origin == "bulge")
        middle = (window.tau_min + window.tau_max) / 2
        times = np.array([0., window.tau_min, middle, window.tau_max]) * 1000
        _, _, num = galactic_step_counts(times, window, 0.2, 50.)
        ages = np.linspace(window.tau_min, middle, 1001)
        formed_mass = np.trapezoid(galaxy.bulge.sfr(ages), ages) * 1e9
        self.assertAlmostEqual(num[1] / 10., formed_mass / window.formed_mass, places=6)
        self.assertAlmostEqual(num.sum(), 10.)

    def test_age_distribution_survives_splitting_the_high_alpha_donor(self):
        times = np.linspace(11_000., 13_000., 21)
        for bounds in ((.0001, .06), (.002, .003)):
            totals = []
            for eta in (0., .5):
                galaxy = MilkyWay(Z=bounds, bulge_transfer_fraction=eta)
                windows = [w for w in galaxy.population_birth_windows()
                           if w.tau_min >= 11. and w.origin in ("high_alpha_disk", "bulge")]
                total_mass = sum(w.formed_mass for w in windows)
                totals.append(sum(w.formed_mass / total_mass * galactic_step_counts(times, w, .2, 50.)[2]
                                  for w in windows))
            np.testing.assert_allclose(*totals, rtol=1e-10)


if __name__ == '__main__':
    unittest.main()
