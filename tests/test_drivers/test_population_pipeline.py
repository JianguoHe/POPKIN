"""Regression checks for the common POPSIN and POPBIN workflow."""

from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from popkin import MilkyWayConfig, POPBINConfig, POPSINConfig
from popkin.drivers._environment import BirthSamples, prepare_environment
from popkin.drivers._population import PopulationBatch
from popkin.drivers.popbin import popbin_main
from popkin.drivers.popsin import popsin_main
from popkin.io.output_manager import OutputManager


class PopulationPipelineTests(unittest.TestCase):
    def test_galactic_setup_passes_the_selected_model_and_duration(self):
        config = POPBINConfig(milky_way=MilkyWayConfig(bulge_transfer_fraction=0.2),
                              max_evolution_time=14000.)
        with patch("popkin.drivers._galactic_births.prepare_galactic_births", autospec=True) as prepare:
            draws = prepare_environment(config, object(), (.001, .03), 4)
        self.assertIs(draws.galactic, prepare.return_value)
        self.assertIs(prepare.call_args.kwargs["milky_way_config"], config.milky_way)
        self.assertEqual(prepare.call_args.kwargs["max_evolution_time"], 14000.)

    def test_both_workers_use_the_same_continuous_and_fixed_z_fields(self):
        for program, worker, row in (
            (POPSINConfig, popsin_main, [1., .125]),
            (POPBINConfig, popbin_main, [1., .7, 100., 0., .125]),
        ):
            for environment in (None, "cosmos"):
                with self.subTest(program=program, environment=environment):
                    config = program(environment=environment,
                                     max_evolution_time=1., simplify_output=False)
                    queue = SimpleQueue()
                    births = BirthSamples(cosmic=(np.array([.04]), np.array([3.]))) if environment else BirthSamples()
                    batch = PopulationBatch(
                        config, np.array([row]), births, None if environment else .02,
                        (("sample", {}),), {"sample": [queue]},
                    )
                    worker(batch, 0)
                    data = queue.get_nowait()
                    self.assertEqual(data["time"][-1], 1.)
                    self.assertTrue(np.all(data["weight"] == .125))
                    self.assertNotIn("origin", data.dtype.names)
                    if environment:
                        self.assertTrue(np.all(data["Z_birth"] == .04))
                        self.assertTrue(np.all(data["Z"] == .03))
                        self.assertTrue(np.all(data["metallicity_pdf"] == 3.))
                    else:
                        self.assertTrue(np.all(data["Z"] == .02))
                        self.assertNotIn("Z_birth", data.dtype.names)
                        self.assertNotIn("metallicity_pdf", data.dtype.names)

    def test_each_target_keeps_its_matches_and_common_history(self):
        data = np.array([(0, "MS", ""), (1, "MS", ""), (2, "MS", ""),
                         (3, "HG", ""), (4, "HG", "CE")],
                        dtype=[("step", "i4"), ("type", "U4"), ("event", "U8")])
        queues = {name: [SimpleQueue()] for name in ("a", "b")}
        batch = PopulationBatch(POPSINConfig(), np.zeros((1, 2)), BirthSamples(), .02, (), queues)
        batch.publish(data, ["step"], [("a", data["step"] == 1), ("b", data["step"] == 2)], ("type",))
        for name, step in (("a", 1), ("b", 2)):
            result = queues[name][0].get_nowait()
            np.testing.assert_array_equal(result["step"], [0, step, 3, 4])

    def test_cleanup_is_scoped_to_catalogue_outputs(self):
        with TemporaryDirectory() as tmp:
            manager = OutputManager(1, tmp)
            for filename in ("BH.csv", "BH.notes", "BH.other.csv"):
                Path(tmp, filename).touch()
            with self.assertRaises(ValueError):
                manager.clean_old_outputs(["BH", "BH"])
            self.assertTrue(Path(tmp, "BH.csv").exists())
            manager.clean_old_outputs(["BH"])
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["BH.notes", "BH.other.csv"])


def test_unusable_initial_star_and_merger_fail_only_their_own_tracks():
    for cls, worker, row, steps in (
        (POPSINConfig, popsin_main, [270., 1.], 0),
        (POPBINConfig, popbin_main, [150., 120., 1., 0., 1.], 1),
    ):
        config = cls(environment=None, metallicity=0.0001, max_evolution_steps=16)
        batch = PopulationBatch(config, np.array([row]), BirthSamples(), 0.0001, (), {})
        outcome = worker(batch, 0)
        assert outcome.failure["stage"] == "evolution"
        assert outcome.failure["steps"] == steps
        assert "terminal main-sequence radius" in outcome.failure["reason"]
