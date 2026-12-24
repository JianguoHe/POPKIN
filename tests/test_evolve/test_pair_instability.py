"""Regression checks for Marchant pair instability and its orbital response.

Run with ``python tests/test_evolve/test_pair_instability.py``.
"""

import unittest

import numpy as np

from popkin.stars.single_star import SingleStar
from popkin.stars.binary_star import BinaryStar
from popkin.stars.sn_binary import post_supernova_orbit
from popkin.config import EvolutionConfig, RunConfig
from popkin.runtime.jit import conditional_njit


@conditional_njit
def _seed_orbit_rng(seed):
    # Seed the same random-number generator used by the orbital solver in either mode.
    np.random.seed(seed)


class PairInstabilityTests(unittest.TestCase):
    def test_mass_above_100_is_preserved(self):
        for z in (0.02, 0.001, 0.0001):
            previous_luminosity = 0.0
            for mass in (99.999, 100.0, 100.001, 120.0, 150.0):
                with self.subTest(z=z, mass=mass):
                    star = SingleStar(1, z, mass)
                    self.assertEqual(star.mass0, mass)
                    self.assertGreater(star.L, previous_luminosity)
                    self.assertTrue(np.all(np.isfinite([star.L, star.R, star.tm, star.tn])))
                    self.assertGreater(star.tn, star.tscls[2])
                    previous_luminosity = star.L

    def test_marchant_reference_masses(self):
        # COMPAS polynomial, followed by its default fixed 0.1 Msun neutrino loss.
        reference = (
            (35.0, 34.9),
            (40.0, 39.82489664),
            (45.0, 42.39378104),
            (50.0, 43.74112500),
            (55.0, 39.81998878),
            (60.0, 22.71361184),
        )
        for m_he, expected in reference:
            with self.subTest(m_he=m_he):
                star = SingleStar(1, 0.001, 150.0)
                star.SN_explosion(m_he)
                self.assertEqual(star.type, 14)
                self.assertEqual(star.event_map(), b'PPISN')
                self.assertAlmostEqual(star.mass, expected, delta=2e-6)
                self.assertEqual(star.M_core, star.mass)
                self.assertEqual(star.f_fb, 1.0)
                star.SN_kick()
                np.testing.assert_array_equal(star.v_kick, np.zeros(3))

    def test_channel_boundaries(self):
        for m_he, event in (
            (35.0 - 1e-6, 'CCSN'),
            (35.0, 'PPISN'),
            (60.0, 'PPISN'),
            (60.0 + 1e-6, 'PISN'),
            (135.0, 'PISN'),
            (135.0 + 1e-6, 'CCSN'),
        ):
            with self.subTest(m_he=m_he):
                star = SingleStar(7, 0.001, 150.0)
                star.M_core = 0.773 * m_he - 0.35
                star.SN_explosion(m_he)
                self.assertEqual(star.event, event)
                if event == 'PISN':
                    self.assertEqual(star.type, 15)
                    self.assertEqual(star.mass, 0.0)
                    self.assertEqual(star.M_core, 0.0)
                    np.testing.assert_array_equal(star.v_kick, np.zeros(3))

    def test_terminal_hydrogen_and_helium_branches(self):
        for stellar_type, mass, event in (
            (1, 65.0, 'CCSN'),
            (1, 100.0, 'PPISN'),
            (1, 150.0, 'PISN'),
            (7, 45.0, 'PPISN'),
            (7, 70.0, 'PISN'),
        ):
            with self.subTest(stellar_type=stellar_type, mass=mass):
                star = SingleStar(stellar_type, 0.001, mass)
                star.age = star.tscls[14] + 1e-8
                star.type = 5 if stellar_type == 1 else 8
                star.update()
                self.assertEqual(star.event, event)
                self.assertTrue(np.all(np.isfinite([star.mass, star.L, star.R, star.spin])))

        # Envelope exhaustion can precede the He-star CO-core collapse threshold.
        star = SingleStar(7, 0.001, 70.0)
        star.mass = 45.0
        star.type = 8
        star.StellarCal()
        star.age = star.tscls[14] + 1e-8
        star.update()
        self.assertEqual(star.event, 'PPISN')
        self.assertAlmostEqual(star.mass, 42.39378104, delta=2e-6)

    def test_full_tracks_record_pair_instability(self):
        for z, event, final_type in ((0.001, b'PPISN', 14), (0.0001, b'PISN', 15)):
            with self.subTest(z=z):
                star = SingleStar(1, z, 150.0)
                star.evolve()
                rows = star.data[star.data['event'] == event]
                self.assertEqual(len(rows), 1)
                self.assertEqual(star.type, final_type)
                self.assertAlmostEqual(star.data['time'][-1], RunConfig.max_evolution_time)
                np.testing.assert_array_equal(rows['v_kick_x'], np.zeros(1))
                if final_type == 15:
                    self.assertEqual(star.mass, 0.0)
                    self.assertTrue(np.all(star.data['mass'][star.data['type'] == 15] == 0.0))

    def test_ppisn_orbit_uses_pulse_mass_loss(self):
        primary = SingleStar(7, 0.001, 45.0)
        companion = SingleStar(1, 0.001, 10.0)
        binary = BinaryStar(primary, companion, ecc=0.0, sep=1e5)
        binary.save()
        binary.update_step()
        primary.type = 8
        primary.age = primary.tscls[14] + 1e-8
        primary.update()
        binary.update()
        self.assertEqual(binary.state, 'detached')
        pre_total = 55.0
        post_total = primary.mass + companion.mass
        self.assertAlmostEqual(binary.ecc, (pre_total - post_total) / post_total, delta=1e-9)
        expected_sep = 1e5 * post_total / (2.0 * post_total - pre_total)
        # The existing period/separation constants differ from the cgs solver by about 5 ppm.
        self.assertAlmostEqual(binary.sep / expected_sep, 1.0, delta=1e-5)

    def test_pisn_removes_either_binary_component(self):
        for exploding_index in (0, 1):
            with self.subTest(exploding_index=exploding_index):
                stars = [SingleStar(1, 0.001, 10.0), SingleStar(1, 0.001, 10.0)]
                stars[exploding_index] = SingleStar(7, 0.001, 70.0)
                binary = BinaryStar(stars[0], stars[1], ecc=0.0, sep=1e5)
                binary.save()
                binary.update_step()
                exploding = stars[exploding_index]
                exploding.type = 8
                exploding.age = exploding.tscls[14] + 1e-8
                exploding.update()
                binary.update()
                self.assertEqual(binary.state, 'disrupted')
                self.assertEqual(binary.sep, 0.0)
                self.assertEqual(binary.totalmass, 10.0)
                self.assertEqual(exploding.data[1]['event'], b'PISN')
                self.assertEqual(binary.data[1]['event'], b'disrupt')
                velocity = binary.data[1]
                prefix = 'v2_offset_' if exploding_index == 0 else 'v1_offset_'
                self.assertTrue(np.all(np.isfinite([velocity[prefix + axis] for axis in 'xyz'])))
                binary.evolve_disrupted_system()
                self.assertEqual(exploding.mass, 0.0)

    def test_simultaneous_pisn_leaves_no_survivor_velocity(self):
        binary = BinaryStar(
            SingleStar(7, 0.001, 70.0), SingleStar(7, 0.001, 80.0), sep=1e5,
        )
        binary.save()
        binary.update_step()
        for star in (binary.star1, binary.star2):
            star.type = 8
            star.age = star.tscls[14] + 1e-8
            star.update()
        binary.update()
        self.assertEqual(binary.state, 'disrupted')
        self.assertEqual(binary.totalmass, 0.0)
        for star in (binary.star1, binary.star2):
            self.assertEqual(star.data[1]['event'], b'PISN')
        for component in ('v1_offset_', 'v2_offset_'):
            self.assertTrue(all(np.isnan(binary.data[1][component + axis]) for axis in 'xyz'))
        # Complete the remaining track across integer-Gyr records.
        binary.evolve()
        self.assertAlmostEqual(binary.time / 1e6, RunConfig.max_evolution_time)

    def test_massless_orbit_ignores_kick(self):
        for eccentricity in (0.0, 0.8):
            with self.subTest(eccentricity=eccentricity):
                results = []
                for kick in (np.full(3, np.nan), np.zeros(3), np.array([100.0, -50.0, 20.0])):
                    _seed_orbit_rng(173)
                    result = post_supernova_orbit(
                        a=1e4, ecc=eccentricity, m1_pre=1.44, m2_pre=1.0,
                        m1_post=0.0, m2_post=1.0, kick=kick,
                    )
                    self.assertIsNone(result[0])
                    self.assertIsNone(result[6])
                    self.assertTrue(np.isfinite(result[7]).all())
                    results.append(result[7])
                np.testing.assert_array_equal(results[0], results[1])
                np.testing.assert_array_equal(results[0], results[2])

    def test_ia_is_saved_or_returned_to_binary_driver(self):
        # A CO WD crosses the destruction threshold after its initial state was set.
        for loop in (True, False):
            with self.subTest(loop=loop):
                star = SingleStar(11, 0.02, EvolutionConfig.chandrasekhar_mass - 0.01)
                star.mass = EvolutionConfig.chandrasekhar_mass
                star.evolve(loop)
                self.assertEqual(star.type, 15)
                self.assertEqual(star.mass, 0.0)
                if loop:
                    self.assertEqual(np.count_nonzero(star.data['event'] == b'Ia'), 1)
                    self.assertAlmostEqual(star.data['time'][-1], RunConfig.max_evolution_time)
                    self.assertTrue(np.all(star.data['mass'] == 0.0))
                else:
                    self.assertEqual(star.event, 'Ia')
                    self.assertEqual(star.step, 0)
                    self.assertEqual(star.dt, 1e-6)

    def test_initial_helium_star_can_record_ia(self):
        star = SingleStar(7, 0.02, 1.6)
        star.evolve()
        events = star.data[star.data['event'] == b'Ia']
        self.assertEqual(len(events), 1)
        self.assertEqual(star.type, 15)
        self.assertEqual(star.mass, 0.0)
        self.assertAlmostEqual(star.data['time'][-1], RunConfig.max_evolution_time)

    def test_ia_in_disrupted_system_is_recorded(self):
        binary = BinaryStar(
            SingleStar(11, 0.02, EvolutionConfig.chandrasekhar_mass - 0.01), SingleStar(1, 0.02, 1.0), sep=1e4,
        )
        binary.star2.type = 15
        binary.star2.StellarCal()
        binary.star2.StellarProp()
        binary.process_disrupted_system()
        binary.star1.mass = EvolutionConfig.chandrasekhar_mass
        step = binary.step
        binary.evolve_disrupted_system()
        self.assertEqual(binary.star1.data[step]['event'], b'Ia')
        self.assertEqual(binary.star1.type, 15)
        # Complete the remaining track across integer-Gyr records.
        binary.evolve()
        self.assertAlmostEqual(binary.time / 1e6, RunConfig.max_evolution_time)

    def test_ia_binary_accepts_nan_kick(self):
        for exploding_index in (0, 1):
            with self.subTest(exploding_index=exploding_index):
                stars = [SingleStar(1, 0.02, 1.0), SingleStar(1, 0.02, 1.0)]
                stars[exploding_index] = SingleStar(11, 0.02, EvolutionConfig.chandrasekhar_mass - 0.01)
                binary = BinaryStar(stars[0], stars[1], ecc=0.5, sep=1e4)
                binary.save()
                binary.update_step()
                exploding = stars[exploding_index]
                exploding.mass = EvolutionConfig.chandrasekhar_mass
                exploding.update()
                self.assertEqual(exploding.event, 'Ia')
                self.assertTrue(np.isnan(exploding.v_kick).all())
                binary.update()
                self.assertEqual(binary.state, 'disrupted')
                self.assertEqual(exploding.data[1]['event'], b'Ia')
                prefix = 'v2_offset_' if exploding_index == 0 else 'v1_offset_'
                self.assertTrue(all(np.isfinite(binary.data[1][prefix + axis]) for axis in 'xyz'))


if __name__ == '__main__':
    unittest.main()
