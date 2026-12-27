"""Regression for orbital angular-momentum loss during mass transfer."""

import unittest
from unittest.mock import patch

import numpy as np

from popkin.stars.binary_star import BinaryStar
from popkin.stars.single_star import SingleStar


class BinaryTimestepTests(unittest.TestCase):
    def test_contact_uses_elapsed_time_and_the_first_star_to_fill(self):
        primary = SingleStar(1, 0.02, 10., max_evolution_steps=4)
        secondary = SingleStar(1, 0.02, 7., max_evolution_steps=4)
        binary = BinaryStar(primary, secondary, sep=27., max_evolution_steps=4)
        binary.dt = 100.
        binary._limit_contact(0.99, 0.985, 10.)
        self.assertAlmostEqual(binary.dt, 20.)
        binary._limit_contact(0.95, 0.90, 10.)
        self.assertAlmostEqual(binary.dt, 10.)
        binary._limit_contact(0.99, 0.995, 10.)
        self.assertAlmostEqual(binary.dt, 10.)

    def test_contact_before_the_end_of_core_helium_burning(self):
        # A short detached step followed by a long phase step used to skip
        # the first contact and assign Case C to this Case B donor.
        z = 0.009750241454018361
        primary = SingleStar(1, z, 11.596635504788997, max_evolution_steps=1024)
        secondary = SingleStar(1, z, 11.386144424902055, max_evolution_steps=1024)
        binary = BinaryStar(primary, secondary, period=1110.8582066278063, index=270654,
                            max_evolution_time_myr=22.3, max_evolution_steps=1024)
        binary.evolve()
        onset = binary.data[binary.data["event"] == b"RLOF begin"]
        self.assertTrue(len(onset))
        self.assertEqual(onset[0]["type1"], 4)
        self.assertEqual(primary.first_mt_case, 2)
        self.assertAlmostEqual(onset[0]["time"], 22.212, delta=0.005)

    def test_first_overflow_during_main_sequence_hook(self):
        # A 2% MS step can miss the brief radius peak and delay contact to the HG.
        primary = SingleStar(1, 0.02, 10., index=10, max_evolution_steps=512)
        secondary = SingleStar(1, 0.02, 7., index=10, max_evolution_steps=512)
        binary = BinaryStar(primary, secondary, sep=27., ecc=0., index=10,
                            max_evolution_time_myr=24.37, max_evolution_steps=512)
        binary.evolve()
        onset = binary.data[binary.data["event"] == b"RLOF begin"]
        self.assertTrue(len(onset))
        self.assertEqual(onset[0]["type1"], 1)
        self.assertEqual(primary.first_mt_case, 1)
        # The reference uses steps of 0.01% of t_MS over the last 3% of the MS.
        self.assertAlmostEqual(onset[0]["time"], 24.122844, delta=0.025)
        self.assertEqual(binary.data["time"][-1], 24.37)

    def test_semidetached_compact_orbit_limits_angular_momentum_loss(self):
        # With the default CE prescription this progenitor becomes a close
        # double white dwarf whose late mass transfer is driven by GW losses.
        z = 0.013287869279967316
        index = 4054
        primary = SingleStar(type=1, Z=z, mass=5.785137412745165, index=index)
        secondary = SingleStar(type=1, Z=z, mass=3.057556736986532, index=index)
        binary = BinaryStar(primary, secondary, period=3.967086408413821, index=index,
                            max_evolution_time_myr=7000.)
        binary.evolve()

        data = binary.data
        self.assertEqual(data["time"][-1], 7000.)
        prior, current = data[:-1], data[1:]
        transfer = ((prior["state"] == b"semidetached") & (current["state"] != b"disrupted")
                    & (prior["type1"] == 11) & (prior["type2"] == 11)
                    & (current["type1"] == 11) & (current["type2"] == 11)
                    & (current["time"] > prior["time"]))
        self.assertTrue(transfer.any())
        self.assertTrue((current["jorb"][transfer] > 0.).all())
        dt_yr = (current["time"][transfer] - prior["time"][transfer]) * 1e6
        gw_loss = -prior["jdot_gr"][transfer] * dt_yr / prior["jorb"][transfer]
        net_loss = 1. - current["jorb"][transfer] / prior["jorb"][transfer]
        self.assertLessEqual(gw_loss.max(), 0.002 + 1e-9)
        self.assertLessEqual(net_loss.max(), 0.02 + 1e-12)

    def test_long_mass_transfer_does_not_exhaust_steps(self):
        # With wjl2016 these tracks exhausted 20,000 steps when the tidal
        # torque before synchronization was used to limit the timestep.
        cases = (
            (723, 5.177146521064102, 0.7939050037989239, 453.13823533420793, 0.00670676252491013, 13000.),
            (3571, 5.785137412745165, 0.7458236831340253, 280.9290984959402, 0.019730063597565854, 10000.),
        )
        with patch("popkin.stars.single_star.ce_lambda_prescription", "wjl2016"):
            for index, m1, m2, period, z, end in cases:
                with self.subTest(index=index):
                    primary = SingleStar(type=1, Z=z, mass=m1, index=index)
                    secondary = SingleStar(type=1, Z=z, mass=m2, index=index)
                    binary = BinaryStar(primary, secondary, period=period, index=index,
                                        max_evolution_time_myr=end, max_evolution_steps=20000)
                    binary.evolve()
                    self.assertEqual(binary.data["time"][-1], end)
