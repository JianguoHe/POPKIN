"""Milky Way POPSIN counts, birth metadata and zero-count transients."""

from queue import SimpleQueue
import unittest

import numpy as np

from popkin import MilkyWayConfig, POPSINConfig
from popkin.drivers._environment import BirthSamples
from popkin.drivers._galactic_births import GalacticBirths
from popkin.drivers._population import PopulationBatch
from popkin.drivers.popsin import popsin_main
from popkin.galaxies.MW.birth_sampling import BIRTH_COORDINATE_COLUMNS, PopulationBirthWindow


class GalacticPopsinTests(unittest.TestCase):
    def run_track(self, mass, Z, age, target, *, orbit=False):
        window = PopulationBirthWindow("high_alpha_disk", age, age + 1., 1., ((age, age + 1., 1.),))
        records = np.zeros(1, dtype=[("window", "u2"), ("Z", "f8")] + [
            (name, "f8") for name in BIRTH_COORDINATE_COLUMNS
        ])
        records["Z"] = Z
        records["ini_rho"] = records["ini_x"] = 8.
        records["ini_vT"] = 220.
        queue = SimpleQueue()
        config = POPSINConfig(
            environment="milky_way",
            targets=[{"filename": "target", **target}], simplify_output=True,
            output_columns=["time", "type", "event", "dt", "weight"],
            milky_way=MilkyWayConfig(
                enable_orbital_integration=orbit, enable_evolving_background=orbit,
                orbit_columns={"Galactocentric": ["rho"]}),
        )
        batch = PopulationBatch(
            config=config, parameters=np.array([[mass, .02]]),
            births=BirthSamples(galactic=GalacticBirths(records, (window,), 100.)),
            fixed_Z=None, targets=(("target", config.targets[0]),),
            output_queues={"target": [queue]},
        )
        popsin_main(batch, 0)
        return None if queue.empty() else queue.get_nowait()

    def test_orbit_does_not_change_birth_metadata_or_counts(self):
        target = {"star": "type == 'MS'"}
        plain = self.run_track(.5, .04, 3., target)
        integrated = self.run_track(.5, .04, 3., target, orbit=True)
        np.testing.assert_array_equal(plain, integrated[list(plain.dtype.names)])
        self.assertTrue(np.all(np.isfinite(integrated["rho"])))
        self.assertTrue(np.all(plain["Z_birth"] == .04))
        self.assertTrue(np.all(plain["Z"] == .03))
        self.assertTrue(np.all(plain["origin"] == "high_alpha_disk"))
        self.assertTrue(np.all(plain["tau_min"] == 3.))
        self.assertTrue(np.all(plain["tau_max"] == 4.))
        self.assertTrue(np.all(plain["ini_rho"] == 8.))
        np.testing.assert_allclose(plain["num"], plain["rate"] * plain["dt"] * 1e6)
        self.assertAlmostEqual(plain["num"].sum(), 2.)
        self.assertEqual(plain["time"][plain["num"] > 0].min(), 3000.)
        self.assertTrue(np.all(plain["time"][plain["num"] > 0] < 4000.))

    def test_pisn_is_recorded_without_present_day_massless_star(self):
        target = {"star": "type == 'massless'"}
        self.assertIsNone(self.run_track(150., .0001, 0., target))
        for age in (0., 3.):
            data = self.run_track(150., .0001, age, {**target, "events": ["PISN"]})
            self.assertEqual(np.count_nonzero(data["event"] == "PISN"), 1)
            np.testing.assert_array_equal(data["num"][data["type"] == "massless"], 0.)
