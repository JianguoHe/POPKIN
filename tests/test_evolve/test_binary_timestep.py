"""Regression for orbital angular-momentum loss during mass transfer."""

import unittest
from unittest.mock import patch

import numpy as np

from popkin.stars.binary_star import BinaryStar
from popkin.stars.single_star import SingleStar


class BinaryTimestepTests(unittest.TestCase):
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
