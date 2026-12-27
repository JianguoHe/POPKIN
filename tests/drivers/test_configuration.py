"""Public configuration and execution contracts."""

from dataclasses import FrozenInstanceError, replace
import logging
import os
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

from popkin import BSEConfig, EvolutionConfig, MilkyWayConfig, POPBINConfig, POPSINConfig, SSEConfig, run
from popkin.config import output_defaults as defaults


@pytest.mark.parametrize(("settings", "name"), [
    (SSEConfig(), "sse"),
    (BSEConfig(period=100.), "bse"),
    (POPSINConfig(), "popsin"),
    (POPBINConfig(), "popbin"),
])
def test_program_follows_config_type(settings, name):
    assert settings.program == name
    assert settings.data_dir is None
    with pytest.raises(FrozenInstanceError):
        settings.output_precision = 9


@pytest.mark.parametrize(("mode", "cls", "default"), [
    ("sse", SSEConfig, False),
    ("bse", BSEConfig, False),
    ("popsin", POPSINConfig, True),
    ("popbin", POPBINConfig, True),
])
def test_template_and_mode_jit_defaults(mode, cls, default):
    template = runpy.run_path(str(Path(__file__).resolve().parents[2] / "work_template/run.py"))
    config = template["make_config"](mode)
    assert type(config) is cls
    assert config.jit_enabled is default
    assert cls(**({"period": 100.} if cls is BSEConfig else {})).jit_enabled is default
    overridden = replace(config, jit_enabled=not default)
    assert overridden.jit_enabled is not default
    assert overridden.evolution is config.evolution


def test_independent_nested_options():
    first, second = POPBINConfig(), POPBINConfig()
    first.output_columns["binary"].append("new_column")
    first.targets[0]["events"]["binary"].append("merge")
    assert "new_column" not in second.output_columns["binary"]
    assert "new_column" not in defaults.popbin_output_columns["binary"]
    assert second.targets[0]["events"]["binary"] == []


@pytest.mark.parametrize(("model", "kwargs", "message"), [
    (BSEConfig, {}, "period or sep"),
    (BSEConfig, {"period": 1., "sep": 1.}, "period or sep"),
    (BSEConfig, {"period": 1., "ecc": 1.}, "ecc"),
    (POPSINConfig, {"environment": "unknown"}, "environment"),
    (POPSINConfig, {"sampling_method": "unknown"}, "sampling_method"),
    (POPSINConfig, {"environment": None, "milky_way": MilkyWayConfig(enable_orbital_integration=True)}, "milky_way"),
    (POPBINConfig, {"environment": "cosmos", "enable_gw_snr": True}, "milky_way"),
    (SSEConfig, {"max_evolution_time": -1.}, "max_evolution_time"),
])
def test_invalid_combinations_fail_before_execution(model, kwargs, message):
    with pytest.raises(ValueError, match=message):
        model(**kwargs)


def test_reject_misspelt_keyword():
    with pytest.raises(TypeError, match="n_gird"):
        POPBINConfig(n_gird=3)


def test_run_resolves_paths_and_restores_logging(tmp_path):
    root_handlers = logging.getLogger().handlers.copy()
    package_handlers = logging.getLogger("popkin").handlers.copy()
    original = SSEConfig(mass=1., max_evolution_time=1., output_columns=["time", "mass"])
    for directory, output, time in [("a", None, 1.), ("b", "tracks", 2.)]:
        workspace = tmp_path / directory
        config = replace(original, max_evolution_time=time, data_dir=output)
        result = run(config, workspace=workspace)
        assert result == workspace / (output or "data/sse")
        assert (workspace / "logs/popkin.log").is_file()
        rows = (result / "star.csv").read_text().splitlines()
        assert rows[0] == "time,mass"
        assert float(rows[-1].split(",")[0]) == time
        assert logging.getLogger("popkin").handlers == package_handlers
        assert logging.getLogger().handlers == root_handlers
    assert original.data_dir is None


def test_run_divider_only_between_runs_in_file(tmp_path, capsys):
    config = SSEConfig(max_evolution_time=1.)
    log = tmp_path / "logs/popkin.log"
    rule = "=" * 100
    run(config, workspace=tmp_path)
    first = log.read_text()
    assert rule not in first

    run(config, workspace=tmp_path)
    text = log.read_text()
    assert text.startswith(first)
    lines = text[len(first):].splitlines()
    assert lines[:4] == [rule, "", "", rule]
    assert "Starting sse" in lines[4]
    assert text.count(rule) == 2
    assert rule not in capsys.readouterr().out


def test_stellar_tables_are_loaded():
    from popkin.stars.binding_energy import z002, z0001, z00001

    for array in (z002, z0001, z00001):
        assert array.shape[0] == 10
        assert array.dtype != object


def test_clean_interpreter_binds_requested_physics_before_import(tmp_path):
    root = Path(__file__).resolve().parents[2]
    (tmp_path / "inlist.py").write_text("raise AssertionError('Unexpected implicit import')\n")
    script = """
import sys
from popkin import POPSINConfig, EvolutionConfig, run
assert 'popkin.stars.single_star' not in sys.modules
settings = POPSINConfig(
    environment=None, metallicity=0.02, parallel=1, n_grid=2, output_format="npy",
    jit_enabled=False,
    evolution=EvolutionConfig(ce_alpha=0.73, wind_model="hurley2000"),
    max_evolution_time=1.,
)
output = run(settings)
assert (output / "data_Z002.npy").is_file()
from popkin.stars.single_star import wind_model
from popkin.stars.binary_star import ce_alpha
from popkin.runtime.jit import jit_enabled
assert not jit_enabled
assert ce_alpha == 0.73 and wind_model == "hurley2000"
for name in ("popkin.cosmos", "popkin.galaxies", "galpy", "agama", "legwork", "pyphot"):
    assert name not in sys.modules, name
"""
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(root / "src")},
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_changed_physics_cannot_silently_reuse_kernels(tmp_path):
    from popkin.config.stellar import bind_stellar

    current = bind_stellar().evolution
    changed = replace(current, ce_alpha=current.ce_alpha + 1.)
    with pytest.raises(RuntimeError, match="fresh Python process"):
        run(SSEConfig(evolution=changed), workspace=tmp_path)
    assert not list(tmp_path.iterdir())


def test_changed_jit_cannot_silently_reuse_kernels(tmp_path):
    from popkin.config.stellar import bind_stellar

    current = bind_stellar()
    with pytest.raises(RuntimeError, match="jit_enabled.*fresh Python process"):
        run(POPSINConfig(evolution=current.evolution, jit_enabled=not current.jit_enabled),
            workspace=tmp_path)
    assert not list(tmp_path.iterdir())
