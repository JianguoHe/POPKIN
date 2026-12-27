"""Regression checks for the common POPSIN and POPBIN workflow."""

from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pytest

from popkin import MilkyWayConfig, POPBINConfig, POPSINConfig
from popkin.drivers._environment import BirthSamples, prepare_environment
from popkin.drivers._population import PopulationBatch
from popkin.drivers._preflight import _grid
from popkin.drivers.popbin import create_binary, popbin_main
from popkin.constants import day_per_year
from popkin.stars import SingleStar
from popkin.drivers.popsin import popsin_main
from popkin.io.output_manager import OutputManager


class PopulationPipelineTests(unittest.TestCase):
    def test_same_companion_law_gives_both_programs_the_same_mass_budget(self):
        for scheme in ("uniform", "sana2012"):
            settings = dict(binary_mass_ratio_scheme=scheme, n_grid=3)
            single, _ = _grid(POPSINConfig(**settings))
            pair, _ = _grid(POPBINConfig(**settings))
            self.assertEqual(single.config.binary_mass_ratio_scheme, scheme)
            self.assertEqual(pair.config.binary_mass_ratio_scheme, scheme)
            self.assertEqual(single.average_system_mass(), pair.average_system_mass())

    def test_solar_type_orbit_uses_days_in_tracks_and_failure_records(self):
        config = POPBINConfig(environment=None, n_grid=3, sampling_method="grid",
                              m1_range=(0.75, 1.25), binary_orbit_scheme="raghavan2010",
                              log10_period_range=(-0.5, 8.5))
        _, grid = _grid(config)
        np.testing.assert_allclose(grid[:3, 2], 10.**np.array([-0.5, 4., 8.5]))
        batch = PopulationBatch(config, grid, BirthSamples(), 0.02, (), {})
        m1, m2, period, ecc, _ = grid[1]
        self.assertEqual(batch.failure_inputs(1)["period_days"], period)
        stars = [SingleStar(type=1, mass=m, Z=0.02, index=1) for m in (m1, m2)]
        binary = create_binary(*stars, period, ecc, 1, uses_separation=config.uses_separation,
                               end_time_myr=1., max_steps=100)
        self.assertAlmostEqual(binary.period * day_per_year, period)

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


def test_simplified_binary_keeps_component_events_without_exporting_event_columns():
    data = np.zeros(6, dtype=[("row", "i8"), ("type1", "U8"), ("type2", "U8"), ("event", "U16")])
    data["row"] = np.arange(len(data))
    data["event"][4] = "CE"
    q = SimpleQueue()
    batch = PopulationBatch(POPBINConfig(), np.zeros((1, 5)), BirthSamples(), .02, (), {"x": [q]})
    events = (np.array(["", "CCSN", "", "", "", ""]), np.array(["", "", "", "AIC", "", ""]))
    lengths = batch.publish(data, ["row"], [("x", data["row"] == 5)], ("type1", "type2"),
                            component_events=events)
    np.testing.assert_array_equal(q.get_nowait()["row"], [0, 1, 3, 4, 5])
    assert lengths == (5,)


def test_target_events_follow_the_matching_star_when_roles_are_swapped():
    from popkin.population.selection import search_popbin_source

    stars = [np.zeros(4, dtype=[("type", "U8"), ("event", "U16")]) for _ in range(2)]
    stars[0]["type"] = "MS"
    stars[1]["type"] = "NS"
    stars[0]["event"][0] = "CCSN"
    stars[1]["event"][1] = "CCSN"
    data = np.ones(4, dtype=[("bound", "?"), ("event", "U16")])
    data["event"] = ["", "", "CE", ""]
    present = np.array([False, False, False, True])
    target = dict(star1="type == 'NS'", binary="bound", events={"star1": ["CCSN"], "binary": ["CE"]})
    for a, b in (stars, stars[::-1]):
        selected = search_popbin_source(a, b, data, target, present=present)
        np.testing.assert_array_equal(selected, [False, True, True, True])
    stars[1]["event"] = ""
    assert not search_popbin_source(*stars, data, target, present=present).any()
    assert data["bound"].all()
    np.testing.assert_array_equal(present, [False, False, False, True])


def test_forward_steps_reject_corrupt_clocks_but_keep_instantaneous_events():
    from popkin.drivers._environment import TrackBirth
    from popkin.galaxies.MW.birth_sampling import PopulationBirthWindow

    window = PopulationBirthWindow("low_alpha_disk", 0., 1., 1., ((0., 1., 1.),))
    for w in (None, window):
        birth = TrackBirth(.02, .02, None, 1000., window=w, system_count=100.)
        for times in ([], [0., 600., 500., 1000.], [0., np.nan, 1000.]):
            with pytest.raises(ValueError, match="track"):
                birth.step_counts(np.asarray(times), .02)
        dt, rate, num = birth.step_counts(np.array([0., 200., 200., 1000.]), .02)
        np.testing.assert_array_equal(dt, [200., 0., 800., 0.])
        if w is not None:
            np.testing.assert_allclose(num, [.4, 0., 1.6, 0.])


@pytest.mark.parametrize("fmt, suffix", [("npy", "npy"), ("hdf5", "h5"), ("parquet", "parquet"), ("csv", "csv")])
def test_multibatch_catalogues_preserve_late_event_labels_and_rows(tmp_path, fmt, suffix):
    import multiprocessing as mp
    import pandas as pd

    manager = OutputManager(2, tmp_path, output_format=fmt, batch_size=1, writer_count=1,
                            context=mp.get_context("fork"))
    dtype = [("index", "i8"), ("type", "U8"), ("event", "U16"), ("weight", "f8")]
    source = np.array([(0, "MS", "", .25), (1, "massless", "RLOF begin", .75)], dtype=dtype)
    old = tmp_path / "target.parquet"
    old.mkdir()
    (old / "previous").touch()
    counts = {}
    manager.start(["target", "empty"])
    try:
        for row in range(len(source)):
            manager.put("target", source[row:row+1])
        manager.stop()
        assert (old / "previous").exists()
        manager.merge_all(expected_rows={"target": 2, "empty": 0}, on_output=counts.__setitem__)
    except BaseException:
        manager.abort()
        raise
    path = tmp_path / f"target.{suffix}"
    assert counts == {"target": 2} and list(tmp_path.iterdir()) == [path]
    actual = {
        "npy": lambda: pd.DataFrame(np.load(path)),
        "hdf5": lambda: pd.read_hdf(path, key="data"),
        "csv": lambda: pd.read_csv(path, keep_default_na=False),
        "parquet": lambda: pd.read_parquet(path),
    }[fmt]()
    pd.testing.assert_frame_equal(actual.sort_values("index").reset_index(drop=True),
                                  pd.DataFrame(source), check_dtype=False)


def test_row_count_mismatch_leaves_all_previous_targets_in_place(tmp_path):
    manager = OutputManager(1, tmp_path, output_format="npy")
    names = ["first", "incomplete"]
    manager.prepare(names)
    manager.queues = dict.fromkeys(names, ())
    for name in names:
        (tmp_path / f"{name}.npy").write_bytes(b"previous")
        manager._save_batch(name, 0, [np.ones(1, dtype=[("time", "f8")])], 0)
    with pytest.raises(RuntimeError, match="incomplete expected 2 output rows"):
        manager.merge_all(expected_rows={"first": 1, "incomplete": 2})
    for name in names:
        assert (tmp_path / f"{name}.npy").read_bytes() == b"previous"
