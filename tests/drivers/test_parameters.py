"""Configuration discoverability, example execution, validation and manual freshness."""

from dataclasses import fields
import inspect
from pathlib import Path
import subprocess
import sys

import pytest

import popkin
from popkin import BSEConfig, EvolutionConfig, MilkyWayConfig, POPBINConfig, POPSINConfig, SSEConfig
from popkin.config.reference import MODES, parameters


def test_reference_covers_each_constructor_without_hiding_the_signature():
    for cls in MODES:
        names = set(inspect.signature(cls).parameters)
        assert names == {f.name for f in fields(cls)}
        assert names == {p.name for p in parameters()
                         if cls in p.modes and p.owner not in (EvolutionConfig, MilkyWayConfig)}
    assert {p.name for p in parameters() if p.owner is EvolutionConfig} == set(inspect.signature(EvolutionConfig).parameters)
    assert {p.name for p in parameters() if p.owner is MilkyWayConfig} == set(inspect.signature(MilkyWayConfig).parameters)


def test_all_documented_examples_are_valid_and_set_the_named_field():
    namespace = {cls.__name__: cls for cls in (*MODES, EvolutionConfig, MilkyWayConfig)}
    for item in parameters():
        assert item.field.doc and item.type
        for mode in item.modes:
            expression = item.example(mode)
            config = eval(expression, {"__builtins__": {}}, namespace)
            assert type(config) is mode, expression
            assert item.name + "=" in expression
            assert ("evolution=EvolutionConfig(" in expression) == (item.owner is EvolutionConfig or item.name == "evolution")
            assert ("milky_way=MilkyWayConfig(" in expression) == (
                item.owner is MilkyWayConfig or item.name == "milky_way")


def test_top_level_and_nested_placement(capsys):
    popkin.describe("max_evolution_time")
    text = capsys.readouterr().out
    assert "RunConfig (top level)" in text
    assert "SSEConfig, BSEConfig, POPSINConfig, POPBINConfig" in text
    assert "Myr" in text and "13000.0" in text
    popkin.describe("evolution.ce_alpha", mode=BSEConfig)
    text = capsys.readouterr().out
    assert "BSEConfig(period=1000.0, evolution=EvolutionConfig(ce_alpha=" in text
    assert "affects binary evolution only" in text


def test_distribution_examples_match_the_primary_mass_range(capsys):
    popkin.describe("raghavan2010")
    assert "m1_range=(0.75, 1.25)" in capsys.readouterr().out
    for scheme in ("kroupa1993", "weisz2015"):
        for mode, key in [(POPSINConfig, "m_range"), (POPBINConfig, "m1_range")]:
            popkin.describe(scheme, mode=mode)
            assert f"{key}=(0.1, 100.0)" in capsys.readouterr().out


def test_same_name_different_defaults(capsys):
    popkin.describe("n_grid")
    text = capsys.readouterr().out
    assert "POPSINConfig" in text and "POPBINConfig" in text
    assert "10000" in text and "50" in text
    popkin.describe("n_grid", mode="popbin")
    text = capsys.readouterr().out
    assert "10000" not in text and "POPSINConfig" not in text
    assert "50" in text and "POPBINConfig" in text


def test_jit_is_a_program_keyword(capsys):
    for mode in MODES:
        popkin.describe("jit_enabled", mode=mode)
        text = capsys.readouterr().out
        assert f"{mode.__name__} (top level)" in text
        assert f"jit_enabled={mode in (POPSINConfig, POPBINConfig)}" in text
    with pytest.raises(TypeError, match="Set it directly on SSEConfig, BSEConfig, POPSINConfig, POPBINConfig"):
        EvolutionConfig(jit_enabled=True)


def test_search_modes_and_internal_constants(capsys):
    popkin.search("WIND")
    text = capsys.readouterr().out
    assert "evolution.wind_model" in text
    assert "max_evolution_time" not in text
    popkin.search(mode="sse")
    text = capsys.readouterr().out
    assert "mass " in text and "n_grid" not in text
    popkin.describe("MILKY_WAY_AGE")
    assert "internal model input" in capsys.readouterr().out
    with pytest.raises(ValueError, match="n_grid"):
        popkin.describe("n_gird")
    with pytest.raises(ValueError, match="POPBINConfig"):
        popkin.describe("enable_gw_snr", mode="sse")



def test_milky_way_choice_sfh_and_radial_priors_have_real_scopes():
    from popkin.config import model_defaults

    sfr = (1.9,) + (0.5,) * 12
    fractions = (.05, .10, .35, .25, .15, .07, .03)
    settings = MilkyWayConfig(
        disk_star_formation_rate={"low_alpha_disk": sfr},
        birth_radial_fractions={"low_alpha_disk": {(0.0, 1.0): fractions}},
    )
    config = POPSINConfig(milky_way=settings)
    assert config.milky_way.disk_star_formation_rate["low_alpha_disk"] == sfr
    assert config.milky_way.disk_star_formation_rate["high_alpha_disk"] == model_defaults.milky_way_disk_sfr_msun_per_year["high_alpha_disk"]
    assert config.milky_way.birth_radial_fractions["low_alpha_disk"][(0.0, 1.0)] == fractions
    assert config.milky_way.birth_radial_fractions["low_alpha_disk"][(3.0, 5.0)] == model_defaults.milky_way_birth_radial_fractions["low_alpha_disk"][(3.0, 5.0)]
    with pytest.raises(TypeError, match="milky_way"):
        POPBINConfig(disk_star_formation_rate={"low_alpha_disk": sfr})
    with pytest.raises(ValueError, match="13"):
        MilkyWayConfig(disk_star_formation_rate={"low_alpha_disk": (1.0, 2.0)})
    with pytest.raises(ValueError, match="summing to one"):
        MilkyWayConfig(birth_radial_fractions={"low_alpha_disk": {(0.0, 1.0): (.5,) * 7}})
    with pytest.raises(ValueError, match="unknown age windows"):
        MilkyWayConfig(birth_radial_fractions={"low_alpha_disk": {(13.0, 14.0): fractions}})
    with pytest.raises(ValueError, match="enable_orbital_integration"):
        MilkyWayConfig(enable_bar=True)
    MilkyWayConfig(enable_orbital_integration=True, enable_spiral=True)
    assert "ini_rho" in POPSINConfig().milky_way.galactic_columns


def test_qdf_overrides_are_based_on_the_milky_way_configuration():
    from popkin.config import model_defaults
    from popkin.galaxies.MW.birth_sampling import _disk_parameters

    galaxy = MilkyWayConfig(disk_qdf_parameters={"low_alpha_disk": {(0.0, 1.0): {"sr": 7.0}}})
    parameters = _disk_parameters({}, galaxy.disk_qdf_parameters)
    young = next(item for item in parameters if item[1:3] == ("low_alpha_disk", (0.0, 1.0)))
    assert young[3]["sr"] == 7.0
    assert young[3]["hr"] == model_defaults.milky_way_disk_qdf_parameters["low_alpha_disk"][(0.0, 1.0)]["hr"]

def test_milky_way_scope_identifies_the_fix():
    config = POPSINConfig(
        milky_way=MilkyWayConfig(disk_star_formation_rate={"low_alpha_disk": (1.0,) * 13})
    )
    assert len(config.milky_way.disk_star_formation_rate["low_alpha_disk"]) == 13
    with pytest.raises(TypeError, match=r"milky_way=MilkyWayConfig"):
        POPSINConfig(birth_radial_fractions={"low_alpha_disk": {}})
    from popkin.config.reference import describe
    with pytest.raises(TypeError, match="MilkyWayConfig"):
        MilkyWayConfig(max_evolution_time=13000.0)


def test_wrong_scope_identifies_the_fix_and_keeps_the_entered_value():
    with pytest.raises(TypeError, match=r"POPBINConfig\(max_evolution_time=120.0\)"):
        EvolutionConfig(max_evolution_time=120.0)
    with pytest.raises(TypeError, match=r"evolution=EvolutionConfig\(ce_alpha=0.4\)"):
        POPBINConfig(ce_alpha=0.4)
    with pytest.raises(TypeError, match="Did you mean 'n_grid'"):
        POPBINConfig(n_gird=3)
    with pytest.raises(TypeError, match="POPSINConfig"):
        SSEConfig(n_grid=3)


@pytest.mark.parametrize(("cls", "kwargs", "error"), [
    (EvolutionConfig, {"wind_model": "unknown"}, ValueError),
    (POPSINConfig, {"jit_enabled": "False"}, TypeError),
    (EvolutionConfig, {"compact_star_max_timestep": 0.0}, ValueError),
    (EvolutionConfig, {"ccsn_remnant_maltsev_fallback": 1.3}, ValueError),
    (SSEConfig, {"max_evolution_steps": True}, TypeError),
    (SSEConfig, {"mass": float("nan")}, ValueError),
    (POPBINConfig, {"gw_snr_parameters": {"t_ob_yr": 4.0}}, ValueError),
    (POPBINConfig, {"parallel": 1.5}, TypeError),
    (POPBINConfig, {"output_columns": ["time"]}, TypeError),
    (POPSINConfig, {"m_range": (20., 1.)}, ValueError),
    (POPSINConfig, {"sampling_seed": -1}, ValueError),
])
def test_field_constraints_report_the_keyword(cls, kwargs, error):
    with pytest.raises(error, match=next(iter(kwargs))):
        cls(**kwargs)


def test_optional_and_callable_arguments_are_preserved():
    fraction = lambda mass: .4
    assert POPBINConfig(binary_fraction=fraction).binary_fraction is fraction
    assert POPSINConfig(binary_fraction=0.).binary_fraction == 0.
    assert POPSINConfig(environment=None, sampling_seed=None).sampling_seed is None
    assert EvolutionConfig(ccsn_kick_lognormal_vmax=None).ccsn_kick_lognormal_vmax is None


def test_lookup_does_not_freeze_stellar_physics(tmp_path):
    script = """
import sys, popkin
popkin.describe('wind_model')
popkin.search('kick')
assert not {'numba', 'galpy', 'agama', 'popkin.stars', 'popkin.runtime.jit'} & sys.modules.keys()
from popkin.config.stellar import StellarSettings, bind_stellar
settings = StellarSettings(popkin.EvolutionConfig(wind_model='hurley2000'), jit_enabled=True)
assert bind_stellar(settings) == settings
from popkin.runtime.jit import jit_enabled
from popkin.stars._parameters import wind_model
assert jit_enabled and wind_model == 'hurley2000'
"""
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True, timeout=30)


def test_generated_parameter_manual_is_current():
    root = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, "-m", "scripts.generate_parameters", "--check"],
                   cwd=root, check=True, timeout=30)


def test_remnant_options_report_physics_and_reference(capsys):
    popkin.describe("ccsn_remnant_prescription")
    text = capsys.readouterr().out
    for option in ("fryer2012_rapid", "fryer2012_delayed", "mandel2020", "maltsev2025"):
        assert option in text
    assert "Fryer et al. (2012)" in text and "10.1088/0004-637X/749/1/91" in text
    assert "max_ns_mass" in text and "ccsn_kick_prescription" in text
    popkin.describe("fryer2012_rapid", mode="bse")
    text = capsys.readouterr().out
    assert "evolution.ccsn_remnant_prescription" in text
    assert "core bounce" in " ".join(text.split()) and "fryer2012_delayed" not in text
    assert "ccsn_remnant_prescription='fryer2012_rapid'" in text
    popkin.search("core bounce")
    assert "ccsn_remnant_prescription" in capsys.readouterr().out


def test_shared_option_names_and_none(capsys):
    popkin.describe("mandel2020")
    text = capsys.readouterr().out
    assert "ccsn_remnant_prescription='mandel2020'" in text
    assert "ccsn_kick_prescription='mandel2020'" in text
    popkin.describe("None")
    assert "environment=None" in capsys.readouterr().out
    with pytest.raises(ValueError, match="SSEConfig"):
        popkin.describe("thermal", mode="sse")


def test_every_choice_has_a_working_example_and_visible_help(capsys):
    namespace = {cls.__name__: cls for cls in (*MODES, EvolutionConfig, MilkyWayConfig)}
    for item in parameters():
        if not item.choices:
            continue
        assert item.default in item.choices
        popkin.describe(item.name)
        text = " ".join(capsys.readouterr().out.split())
        for value, choice in item.choices.items():
            assert choice.doc.strip() and " ".join(choice.doc.split()) in text
            if choice.doi:
                assert choice.doi in text
            for mode in item.modes:
                example = item.example(mode, value)
                config = eval(example, {"__builtins__": {}}, namespace)
                owner = config.evolution if item.owner is EvolutionConfig else config
                assert getattr(owner, item.name) == value, example
