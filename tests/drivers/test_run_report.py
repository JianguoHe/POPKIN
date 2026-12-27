"""The user-visible run record must agree with files and physical endpoints."""

import csv
from dataclasses import replace
import json
import subprocess
import sys

import numpy as np
import pytest

from popkin import BSEConfig, MilkyWayConfig, POPBINConfig, POPSINConfig, SSEConfig, run


def _read(root, stem="run_summary"):
    return json.loads((root / "logs" / f"{stem}.json").read_text())


def _summary_level(root):
    lines = (root / "logs/popkin.log").read_text().splitlines()
    line = next(line for line in reversed(lines) if " | popkin.runtime.report | " in line)
    return line.split("|")[1].strip()


def _failures(root):
    with (root / "logs/failed_systems.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def _population(cls=POPSINConfig, **changes):
    return replace(cls(jit_enabled=False, environment=None, metallicity=.02, parallel=2,
                       max_evolution_time=1., n_grid=3, output_format="npy"), **changes)


@pytest.mark.parametrize("scheme, unused, active, bounds, column", [
    ("hurley2002", "log10_period_range", "sep_range", (3., 10000.), "sep"),
    ("sana2012", "sep_range", "log10_period_range", (.15, 5.5), "period"),
    ("raghavan2010", "sep_range", "log10_period_range", (.15, 5.5), "period"),
])
def test_orbit_fallback_records_actual_birth_window_once(tmp_path, capsys, scheme, unused, active, bounds, column):
    config = _population(POPBINConfig, binary_orbit_scheme=scheme, **{unused: (10., 20.)},
                         m1_range=(1., 1.2), q_range=(.5, .8), parallel=1, sampling_method="grid",
                         targets=[dict(filename="birth", binary="time == 0")],
                         output_columns={"binary": ["time", column]})
    output = run(config, workspace=tmp_path)
    note = f"{scheme} ignores {unused}"
    assert capsys.readouterr().out.count(note) == 1
    log = (tmp_path / "logs/popkin.log").read_text()
    assert log.count(note) == 1 and f"default {active}={bounds}" in log
    snap = _read(tmp_path, "run_config")
    assert snap["inactive_parameters"] == [unused]
    assert snap["config"][unused] == [10., 20.]
    assert snap["config"][active] == list(bounds)
    rows = np.load(output / "birth_Z002.npy")
    orbit = rows[column][rows["time"] == 0.]
    expected = bounds if column == "sep" else 10.**np.array(bounds)
    np.testing.assert_allclose([orbit.min(), orbit.max()], expected, rtol=1.e-12)


@pytest.mark.parametrize(("config", "message"), [
    (SSEConfig(output_columns=["unknown"]), "output_columns"),
    (BSEConfig(period=2., star_output_columns=["mass", "mass"]), "duplicate"),
    (_population(m_range=(.001, 1.)), "m_range"),
    (_population(POPBINConfig, log10_period_range=(-.1, 1.)), "log10_period_range"),
    (_population(POPBINConfig, binary_orbit_scheme="hurley2002", sep_range=(0., 10.)), "sep_range"),
    (_population(POPBINConfig, output_columns={"star1": ["mass"]}), "binary"),
    (_population(POPBINConfig, output_columns={"binary": ["mass"]}), "mass"),
    (_population(POPBINConfig, targets=[{"filename": "data", "events": ["CE"]}]), "events"),
    (_population(targets=[]), "targets"),
    (_population(targets=[{"filename": "data"}, {"filename": "data"}]), "unique"),
    (_population(targets=[{"filename": "../data"}]), "filename"),
    (_population(targets=[{"filename": "data", "star": "mas > 1"}]), "mas"),
    (_population(targets=[{"filename": "data", "star": "mass >"}]), "invalid filter"),
    (_population(targets=[{"filename": "data", "star": "mass"}]), "boolean"),
    (_population(targets=[{"filename": "data", "star": "type == 'BHH'"}]), "stellar type"),
    (_population(targets=[{"filename": "data", "events": ["CCN"]}]), "CCSN"),
    (_population(metallicity=(.01, .02)), "metallicity"),
    (_population(output_columns=["Z_birth"]), "Z_birth"),
    (POPBINConfig(jit_enabled=False, enable_gw_snr=True, milky_way=MilkyWayConfig(
        enable_orbital_integration=True, orbit_columns={"Galactocentric": ["rho"]})), "dist"),
])
def test_preflight_rejects_before_cleanup(tmp_path, config, message):
    data = tmp_path / "data" / config.program
    data.mkdir(parents=True)
    old = data / "data_Z002.npy"
    old.write_bytes(b"old catalogue")
    with pytest.raises(ValueError, match=message):
        run(config, workspace=tmp_path)
    assert old.read_bytes() == b"old catalogue"
    summary = _read(tmp_path)
    assert summary["status"] == "failed" and summary["processed_systems"] == 0
    assert summary["seconds"]["jit_warmup"] == 0.
    assert message in summary["error"]


def test_invalid_jit_run_does_not_bind_or_load_models(tmp_path):
    script = """
import sys, popkin
from popkin.config import stellar
try:
    popkin.run(popkin.POPBINConfig(targets=[{'filename': 'bad', 'binary': 'ecc <'}]))
except ValueError as exc:
    assert 'invalid filter' in str(exc)
else:
    raise AssertionError('Expected invalid filter')
assert stellar._bound is None
assert not {'numba', 'popkin.stars', 'popkin.runtime.jit', 'agama', 'galpy'} & sys.modules.keys()
popkin.run(popkin.SSEConfig(max_evolution_time=1.))
"""
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True, timeout=30)


def test_missing_selected_backend(tmp_path, monkeypatch):
    from popkin.drivers import _preflight

    original = _preflight.find_spec
    monkeypatch.setattr(_preflight, "find_spec", lambda name: None if name == "tables" else original(name))
    with pytest.raises(ImportError, match="tables"):
        run(_population(output_format="hdf5"), workspace=tmp_path)
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("config", [SSEConfig(), BSEConfig(period=20.)])
def test_individual_tracks_and_step_exhaustion(tmp_path, config):
    config = replace(config, max_evolution_time=1.)
    data = run(config, workspace=tmp_path)
    summary = _read(tmp_path)
    assert summary["status"] == "completed"
    assert summary["successful_evolutions"] == summary["total_systems"] == 1
    assert summary["output_rows"] == sum(len(p.read_text().splitlines()) - 1 for p in data.glob("*.csv"))
    assert summary["seconds"]["evolution_worker_sum"] > 0.
    run(replace(config, max_evolution_steps=1), workspace=tmp_path)
    assert _read(tmp_path)["status"] == "failed"
    row, = _failures(tmp_path)
    assert row["stage"] == "step_limit" and int(row["index"]) == config.index
    assert float(row["last_saved_time_myr"]) == 0. and int(row["steps"]) == 1


@pytest.mark.parametrize("config, files", [
    (SSEConfig(), ("star.csv",)),
    (BSEConfig(period=100.), ("star1.csv", "star2.csv")),
])
def test_stellar_csv_includes_fraction_of_critical_spin(tmp_path, config, files):
    data = run(replace(config, max_evolution_time=1.), workspace=tmp_path)
    for name in files:
        with (data / name).open(newline="") as stream:
            rows = csv.DictReader(stream)
            assert rows.fieldnames.index("spin_ratio") == rows.fieldnames.index("spin") + 1
            assert 0. < float(next(rows)["spin_ratio"]) < 1.
            assert all(0. <= float(row["spin_ratio"]) <= 1. for row in rows)


def test_population_can_filter_and_export_spin_ratio(tmp_path):
    single = _population(m_range=(0.8, 1.2), simplify_output=False,
                         targets=[{"filename": "rotating", "star": "spin_ratio > 0"}])
    data = run(single, workspace=tmp_path)
    rows = np.load(data / "rotating_Z002.npy")
    assert rows.dtype.names.index("spin_ratio") == rows.dtype.names.index("spin") + 1
    assert len(rows) and np.all((rows["spin_ratio"] > 0.) & (rows["spin_ratio"] <= 1.))

    binary = _population(POPBINConfig, m1_range=(2., 4.), q_range=(0.25, .5),
                         targets=[{"filename": "pair", "star1": "spin_ratio > 0"}],
                         output_columns={"binary": ["time"], "star1": ["spin_ratio"], "star2": ["spin_ratio"]})
    data = run(binary, workspace=tmp_path)
    rows = np.load(data / "pair_Z002.npy")
    assert len(rows)
    for name in ("star1_spin_ratio", "star2_spin_ratio"):
        assert np.all((rows[name] >= 0.) & (rows[name] <= 1.))


def test_multibatch_failure_and_no_matches_are_distinct(tmp_path):
    config = _population(POPBINConfig, metallicity=[.01, .04], max_evolution_steps=1,
                         targets=[{"filename": "rare", "binary": "m1 > 500"}])
    output = run(config, workspace=tmp_path)
    report = _read(tmp_path)
    assert report["status"] == "failed"
    assert _summary_level(tmp_path) == "WARNING"
    rows = _failures(tmp_path)
    assert len(rows) == report["total_systems"] == report["step_limit_reached"] > 0
    assert report["matched_systems"] == report["output_rows"] == report["evolution_failures"] == 0
    assert {r["stage"] for r in rows} == {"step_limit"}
    assert {(float(r["Z_birth"]), float(r["Z"])) for r in rows} == {(.01, .01), (.04, .03)}
    assert all(float(r["period_days"]) > 0 and float(r["m1"]) >= float(r["m2"]) for r in rows)
    for batch in report["batches"]:
        assert batch["failed_weight"] == pytest.approx(batch["initial_weight"])
    assert not list(output.iterdir())
    run(replace(config, max_evolution_steps=20000), workspace=tmp_path)
    report = _read(tmp_path)
    assert report["status"] == "no_matches"
    assert report["successful_evolutions"] == report["total_systems"]
    assert report["failed_systems"] == report["output_rows"] == 0
    assert not (tmp_path / "logs/failed_systems.csv").exists()
    archive, = (tmp_path / "logs/history").iterdir()
    assert json.loads((archive / "run_summary.json").read_text())["status"] == "failed"
    assert (archive / "failed_systems.csv").exists()
    assert not list(output.iterdir())


def test_matches_and_rows_are_counted_separately(tmp_path):
    config = _population(n_grid=21, metallicity=[.01, .02], targets=[
        {"filename": "all"}, {"filename": "first", "star": "time == 0"},
        {"filename": "none", "star": "mass > 500"},
    ])
    data = run(config, workspace=tmp_path)
    report = _read(tmp_path)
    assert report["total_systems"] == report["matched_systems"] == 42
    assert report["workers"] == 2 and report["systems_per_second"] > 0.
    for batch in report["batches"]:
        for name, counts in batch["outputs"].items():
            if name.startswith("none"):
                assert counts == {"matched_systems": 0, "rows": 0}
                continue
            rows = np.load(data / f"{name}.npy")
            assert counts == {"matched_systems": 21, "rows": len(rows)}
    assert sum(len(np.load(path)) for path in data.glob("*.npy")) == report["output_rows"]


def test_effective_inputs_reproduce_fresh_draws(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    config = _population(sampling_seed=None, metallicity=None, environment="cosmos", parallel=1,
                         output_columns=["index", "time", "mass", "weight"])
    data = run(config, workspace=tmp_path)
    initial = np.load(data / "data.npy")
    snapshot = _read(tmp_path, "run_config")
    assert snapshot["program"] == "popsin" and snapshot["run_id"] == _read(tmp_path)["run_id"]
    settings = snapshot["config"]
    assert settings["data_dir"] == str(data) and settings["metallicity"] == [.0001, .03]
    assert "(0.0, 1.0)" in settings["milky_way"]["birth_radial_fractions"]["low_alpha_disk"]
    assert settings["evolution"]["wind_model"] == config.evolution.wind_model
    assert snapshot["software"]["dependencies"]["numpy"] == np.__version__
    assert snapshot["software"]["thread_env"] == {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": None}
    assert snapshot["software"]["popkin"] and "git" in snapshot["software"]
    seed = settings["sampling_seed"]
    assert isinstance(seed, int) and config.sampling_seed is None
    run(replace(config, sampling_seed=seed), workspace=tmp_path)
    np.testing.assert_array_equal(initial, np.load(data / "data.npy"))


def test_individual_exception_keeps_original_error_and_report(tmp_path, monkeypatch):
    from popkin.stars import SingleStar

    def fail(self):
        raise ArithmeticError("test error")

    monkeypatch.setattr(SingleStar, "evolve", fail)
    with pytest.raises(ArithmeticError, match="test error"):
        run(SSEConfig(), workspace=tmp_path)
    assert _read(tmp_path)["evolution_failures"] == 1
    row, = _failures(tmp_path)
    assert row["stage"] == "evolution" and row["reason"] == "ArithmeticError: test error"


def test_step_limit_only_partial_run_is_informational(tmp_path):
    run(_population(sampling_method="grid", m_range=(1., 100.), max_evolution_steps=2), workspace=tmp_path)
    report = _read(tmp_path)
    assert report["status"] == "partial"
    assert _summary_level(tmp_path) == "INFO"
    assert len(_failures(tmp_path)) == report["step_limit_reached"] == report["failed_systems"] > 0


def test_partial_population_run(tmp_path, monkeypatch):
    from popkin.stars import SingleStar

    original = SingleStar.evolve

    def fail_some(self):
        if self.mass > 2.:
            raise ArithmeticError("test error")
        return original(self)

    monkeypatch.setattr(SingleStar, "evolve", fail_some)
    run(_population(sampling_method="grid", m_range=(1., 4.)), workspace=tmp_path)
    report = _read(tmp_path)
    assert report["status"] == "partial"
    assert _summary_level(tmp_path) == "WARNING"
    assert report["successful_evolutions"] + report["evolution_failures"] == report["processed_systems"] == 3
    assert len(_failures(tmp_path)) == report["evolution_failures"] > 0


def test_orbit_failure_keeps_match_and_separate_evolution_count(tmp_path, monkeypatch):
    from popkin.drivers import _environment
    from popkin.drivers._galactic_births import GalacticBirths
    from popkin.galaxies.MW.birth_sampling import BIRTH_COORDINATE_COLUMNS, PopulationBirthWindow
    from popkin.kinematics import OrbitIntegrator

    window = PopulationBirthWindow("low_alpha_disk", 0., 1., 1., ((0., 1., 1.),))
    records = np.zeros(1, dtype=[("Z", "f8"), ("window", "u2")] +
                       [(name, "f8") for name in BIRTH_COORDINATE_COLUMNS])
    records["Z"] = .02
    births = _environment.BirthSamples(galactic=GalacticBirths(records, (window,), 1.))

    def fail(self, **kwargs):
        raise ArithmeticError("orbit failed")

    monkeypatch.setattr(_environment, "prepare_environment", lambda *args: births)
    monkeypatch.setattr(OrbitIntegrator, "integrate", fail)
    config = POPSINConfig(jit_enabled=False, n_grid=1, m_range=(.5, .6), output_format="npy",
                          milky_way=MilkyWayConfig(enable_orbital_integration=True))
    run(config, workspace=tmp_path)
    report = _read(tmp_path)
    assert report["matched_systems"] == report["successful_evolutions"] == 1
    assert report["postprocessing_failures"] == 1 and report["output_rows"] == 0
    assert report["seconds"]["orbit_worker_sum"] > 0.
    row, = _failures(tmp_path)
    assert row["stage"] == "orbit" and "orbit failed" in row["reason"]


def test_merge_failure_does_not_claim_rows(tmp_path, monkeypatch):
    from popkin.io.output_manager import OutputManager

    def fail(*args):
        raise OSError("output unavailable")

    old = tmp_path / "data/popsin/data_Z002.npy"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"previous catalogue")
    monkeypatch.setattr(OutputManager, "_merge_npy", fail)
    with pytest.raises(OSError, match="output unavailable"):
        run(_population(), workspace=tmp_path)
    report = _read(tmp_path)
    assert report["status"] == "failed" and "output unavailable" in report["error"]
    assert report["matched_systems"] == 3 and report["output_rows"] == 0
    assert old.read_bytes() == b"previous catalogue"


def test_failed_batch_preserves_previous_result_but_successful_empty_selection_removes_it(tmp_path):
    config = _population(n_grid=4, m_range=(1., 2.), parallel=2)
    data = run(config, workspace=tmp_path)
    path = data / "data_Z002.npy"
    previous = path.read_bytes()
    run(replace(config, max_evolution_steps=1), workspace=tmp_path)
    assert _read(tmp_path)["status"] == "failed"
    assert path.read_bytes() == previous
    run(replace(config, targets=[{"filename": "data", "star": "mass > 500"}]), workspace=tmp_path)
    assert _read(tmp_path)["status"] == "no_matches"
    assert not list(data.iterdir())


def test_requested_component_phases_reach_bse_csv(tmp_path):
    config = BSEConfig(type1=3, m1=3., type2=9, m2=1., sep=1.e5, max_evolution_time=0.001)
    data = run(config, workspace=tmp_path)
    first = {}
    for name in ("binary", "star1", "star2"):
        with (data / f"{name}.csv").open(newline="") as stream:
            first[name] = next(csv.DictReader(stream))
    for key, number, phase in (("star1", 1, "GB"), ("star2", 2, "HeGB")):
        assert first[key]["type"] == first["binary"][f"type{number}"] == phase
        assert float(first[key]["time"]) == float(first["binary"]["time"]) == 0.


def test_absent_initial_phase_is_reported_before_first_row(tmp_path):
    with pytest.raises(ValueError, match="absent"):
        run(SSEConfig(star_type=3, mass=20.), workspace=tmp_path)
    assert _read(tmp_path)["evolution_failures"] == 1
    failure, = _failures(tmp_path)
    assert failure["stage"] == "evolution" and "absent" in failure["reason"]
    assert int(failure["steps"]) == 0 and not failure["last_saved_time_myr"]


def test_step_exhaustion_during_collision_keeps_partial_output(tmp_path):
    data = run(BSEConfig(m1=2., m2=1., period=0.01, max_evolution_steps=1), workspace=tmp_path)
    assert _read(tmp_path)["step_limit_reached"] == 1
    for name in ("binary", "star1", "star2"):
        with (data / f"{name}.csv").open(newline="") as stream:
            row, = csv.DictReader(stream)
        assert float(row["time"]) == 0.
