"""Public conditional draws and the shared population controls."""

from dataclasses import fields, replace
import json

import numpy as np
import pytest

from popkin import POPBINConfig, POPSINConfig, run
from popkin.config import PopulationConfig
from popkin.config.reference import parameters
from popkin.drivers._preflight import _grid
from popkin.population import InitialMassFunction, StellarPopulationModel
from popkin.population.popkin2026 import JointDistribution, SUPPORT
from popkin.constants import day_per_year, period_to_sep

JOINT = dict(binary_mass_ratio_scheme="popkin2026", binary_orbit_scheme="popkin2026", binary_ecc_scheme="moe2017")


def test_population_fields_follow_the_order_of_the_physical_choices():
    names = ["imf_scheme", "binary_fraction",
             "binary_mass_ratio_scheme", "binary_orbit_scheme", "binary_ecc_scheme"]
    controls = [p for p in parameters() if p.owner is PopulationConfig]
    assert [p.name for p in controls[:5]] == names
    for mode in (POPSINConfig, POPBINConfig):
        assert [f.name for f in fields(mode) if f.name in names] == names
        assert not set(mode.__annotations__).intersection(names)
        for p in controls[:5]:
            for option in p.choices:
                expression = p.example(mode, option)
                config = eval(expression, {"__builtins__": {}}, {mode.__name__: mode})
                assert getattr(config, p.name) == option


@pytest.mark.parametrize("initial", ["uniform", "popkin2026"])
def test_popsin_accepts_but_ignores_orbit_and_eccentricity_options(initial, tmp_path):
    config = POPSINConfig(binary_mass_ratio_scheme=initial, n_grid=4, sampling_seed=77, jit_enabled=False,
                          parallel=1, environment=None, metallicity=.02, max_evolution_time=.01,
                          targets=[{"filename": "all"}], output_format="npy")
    modified = replace(config, binary_orbit_scheme="hurley2002", binary_ecc_scheme="thermal")
    first, grid = _grid(config)
    second, changed = _grid(modified)
    assert first.config is config and first.binary.config is config and first.binary.imf is first.imf
    np.testing.assert_array_equal(grid, changed)
    assert first.average_system_mass() == second.average_system_mass()
    run(modified, workspace=tmp_path)
    settings = json.loads((tmp_path / "logs/run_config.json").read_text())
    assert set(settings["inactive_parameters"]) >= {"binary_ecc_scheme", "binary_orbit_scheme"}


@pytest.mark.parametrize("initial", ["uniform", "popkin2026"])
@pytest.mark.parametrize("method", ["grid", "jitter"])
def test_model_and_driver_use_identical_configured_windows_and_random_seed(initial, method):
    config = POPBINConfig(binary_mass_ratio_scheme=initial, sampling_method=method, sampling_seed=88,
                          m1_range=(1., 7.), q_range=(.2, .7), log10_period_range=(1., 3.), n_grid=5)
    pop = StellarPopulationModel(config)
    grid = pop.create_binary_star_parameter_space()
    np.testing.assert_array_equal(grid, _grid(config)[1])
    assert ((1. <= grid[:, 0]) & (grid[:, 0] <= 7.)).all()
    assert ((.2 * grid[:, 0] <= grid[:, 1]) & (grid[:, 1] <= .7 * grid[:, 0])).all()
    assert ((10. <= grid[:, 2]) & (grid[:, 2] <= 1000.)).all()
    assert len(np.unique(grid[:, 0])) == 5


@pytest.mark.parametrize("method", ["grid", "jitter"])
@pytest.mark.parametrize("options", [
    {}, {"binary_mass_ratio_scheme": "sana2012"}, JOINT,
    {"binary_orbit_scheme": "raghavan2010"},
])
def test_n_is_the_exact_number_of_conditional_samples(options, method):
    config = PopulationConfig(sampling_seed=9, sampling_method=method, **options)
    binary = StellarPopulationModel(config).binary
    m2, wm = binary.sample_m2(5., n=7, q_range=(.2, .8))
    assert m2.shape == wm.shape == (7,)
    assert np.all((1. <= m2) & (m2 <= 4.))
    assert wm.sum() == pytest.approx(binary.companion_probability(5., 1., 4.))
    periods, wp = binary.sample_periods(5., m2, n=10, period_range=(10., 1000.))
    ecc = binary.sample_eccentricities(5., periods)
    assert periods.shape == wp.shape == ecc.shape == (7, 10)
    assert np.all((10. <= periods) & (periods <= 1000.))
    assert np.all(wp > 0.) and np.all(wp.sum(axis=1) < 1.)
    assert np.all((0. <= ecc) & (ecc < 1.))
    single, weight = binary.sample_periods(5., m2[0], 10, (10., 1000.))
    assert single.shape == weight.shape == (10,)
    assert weight.sum() == pytest.approx(wp[0].sum(), abs=1.e-10)
    if method == "grid":
        np.testing.assert_allclose(m2[[0, -1]], [1., 4.])
        np.testing.assert_allclose(single[[0, -1]], [10., 1000.])
    replica = StellarPopulationModel(config).binary
    np.testing.assert_array_equal(replica.sample_m2(5., 7, (.2, .8))[0], m2)
    np.testing.assert_array_equal(replica.sample_periods(5., m2, 10, (10., 1000.))[0], periods)
    np.testing.assert_array_equal(replica.sample_eccentricities(5., periods), ecc)


@pytest.mark.parametrize("method", ["grid", "jitter"])
def test_hurley_draws_native_separations_and_keeps_absolute_weights(method):
    config = PopulationConfig(binary_orbit_scheme="hurley2002", binary_ecc_scheme="thermal",
                              sampling_method=method, sampling_seed=9)
    binary = StellarPopulationModel(config).binary
    m2, wm = binary.sample_m2(5., n=7, q_range=(.2, .8))
    sep, wa = binary.sample_separations(5., m2, n=10, sep_range=(10., 1000.))
    ecc = binary.sample_eccentricities(5., separations=sep, rng=np.random.default_rng(7))
    assert sep.shape == wa.shape == ecc.shape == (7, 10)
    assert np.all((10. <= sep) & (sep <= 1000.))
    assert np.all(wa > 0.)
    fraction = np.log(100.) / np.log(10000. / 3.)
    np.testing.assert_allclose(wa.sum(axis=1), fraction)
    assert (wm[:, None] * wa).sum() == pytest.approx(wm.sum() * fraction)
    np.testing.assert_allclose(ecc**2, np.random.default_rng(7).random(sep.shape))
    single, weights = binary.sample_separations(5., m2[0], 10)
    assert single.shape == weights.shape == (10,)
    assert weights.sum() == pytest.approx(1.)
    if method == "grid":
        np.testing.assert_array_equal(sep[0, [0, -1]], [10., 1000.])
        np.testing.assert_array_equal(single[[0, -1]], [3., 10000.])
    replica = StellarPopulationModel(config).binary
    np.testing.assert_array_equal(replica.sample_m2(5., 7, (.2, .8))[0], m2)
    np.testing.assert_array_equal(replica.sample_separations(5., m2, 10, (10., 1000.))[0], sep)


def test_native_orbit_methods_do_not_silently_change_units():
    hurley = StellarPopulationModel(PopulationConfig(binary_orbit_scheme="hurley2002")).binary
    with pytest.raises(ValueError, match="sample_separations"):
        hurley.sample_periods(5., 1., 3)
    for scheme in ("sana2012", "popkin2026"):
        binary = StellarPopulationModel(PopulationConfig(binary_orbit_scheme=scheme)).binary
        with pytest.raises(ValueError, match="sample_periods"):
            binary.sample_separations(5., 1., 3)
    with pytest.raises(ValueError, match="sep_range"):
        hurley.sample_separations(5., 1., 3, sep_range=(10., 1.))
    with pytest.raises(ValueError, match="exactly one"):
        hurley.sample_eccentricities(5., [10.], separations=[20.])
    np.testing.assert_array_equal(hurley.sample_eccentricities(5., separations=[10., 20.]), [0., 0.])


def test_moe_law_uses_the_actual_total_mass_with_hurley():
    cfg = PopulationConfig(binary_orbit_scheme="hurley2002", binary_ecc_scheme="moe2017")
    binary = StellarPopulationModel(cfg).binary
    m2 = np.array([1., 2., 4.])
    sep, _ = binary.sample_separations(5., m2, n=5)
    days = day_per_year * np.sqrt((sep / period_to_sep)**3 / (5. + m2[:, None]))
    actual = binary.sample_eccentricities(5., separations=sep, m2=m2, rng=np.random.default_rng(7))
    expected = binary.sample_eccentricities(5., days, rng=np.random.default_rng(7))
    np.testing.assert_allclose(actual, expected)
    with pytest.raises(ValueError, match="m2"):
        binary.sample_eccentricities(5., separations=sep)


@pytest.mark.parametrize("bounds", [(-.1, 1.), (.5, 1.1), (0., 0.), (1., .2), (np.nan, 1.)])
def test_bad_ratio_bounds_rejected_at_all_entry_points(bounds):
    with pytest.raises(ValueError, match="q_range"):
        POPBINConfig(q_range=bounds)
    pop = StellarPopulationModel()
    with pytest.raises(ValueError, match="q_range"):
        pop.create_binary_star_parameter_space(q_range=bounds)
    with pytest.raises(ValueError, match="q_range"):
        pop.binary.sample_m2(1., 3, q_range=bounds)


@pytest.mark.parametrize("ratio", ["popkin2026", "sana2012"])
def test_ratio_cut_intersects_model_floor_without_extrapolation(ratio):
    cfg = POPBINConfig(binary_mass_ratio_scheme=ratio, sampling_method="grid", n_grid=4)
    assert cfg.q_range == (0., 1.)
    pop, grid = _grid(cfg)
    np.testing.assert_array_equal(grid, _grid(replace(cfg, q_range=(.1, 1.)))[1])
    assert np.min(grid[:, 1] / grid[:, 0]) == pytest.approx(.1)
    masses, weights = pop.binary.sample_m2(10., 4, q_range=(0., .5))
    assert masses[0] == 1.
    assert weights.sum() == pytest.approx(pop.binary.companion_probability(10., 1., 5.))
    with pytest.raises(ValueError, match="q_range"):
        _grid(replace(cfg, q_range=(0., .1)))


def test_uniform_with_conditional_period_preserves_missing_probability(caplog):
    cfg = POPBINConfig(binary_orbit_scheme="popkin2026", n_grid=4)
    pop, grid = _grid(cfg)
    assert "q >= 0.1" in caplog.text
    np.testing.assert_allclose(grid, _grid(replace(cfg, q_range=(.1, 1.)))[1])
    full = _grid(replace(cfg, binary_orbit_scheme="sana2012"))[1]
    excluded = _grid(replace(cfg, binary_orbit_scheme="sana2012", q_range=(0., .1)))[1]
    assert grid[:, 4].sum() + excluded[:, 4].sum() == pytest.approx(full[:, 4].sum(), abs=1.e-12)
    _, w = pop.binary.sample_m2(10., 5)
    assert w.sum() == pytest.approx(.9 / (1. - .008))
    assert pop.average_system_mass() == StellarPopulationModel().average_system_mass()
    assert cfg.orbit_window()[2] == SUPPORT


@pytest.mark.parametrize("scheme, wrong, default, custom", [
    ("hurley2002", {"log10_period_range": (.15, 5.5)}, (3., 10000.), (10., 100.)),
    ("sana2012", {"sep_range": (3., 10000.)}, (.15, 5.5), (1., 2.)),
    ("raghavan2010", {"sep_range": (10., 20.)}, (.15, 5.5), (-1., 6.)),
])
def test_only_an_inactive_window_triggers_fallback(scheme, wrong, default, custom, caplog):
    base = POPBINConfig(binary_orbit_scheme=scheme, n_grid=3, sampling_method="grid")
    active = "sep_range" if scheme == "hurley2002" else "log10_period_range"
    _, expected = _grid(base)
    _, both = _grid(replace(base, **wrong, **{active: custom}))
    _, native = _grid(replace(base, **{active: custom}))
    np.testing.assert_array_equal(both, native)
    assert not np.array_equal(both[:, 2], expected[:, 2])
    assert not caplog.records
    _, fallback = _grid(replace(base, **wrong))
    np.testing.assert_array_equal(fallback, expected)
    record, = caplog.records
    assert record.levelname == "WARNING"
    assert scheme in record.message and next(iter(wrong)) in record.message
    assert f"default {active}={default}" in record.message


@pytest.mark.parametrize("m1", [.08, .25, .7, 1., 5., 30., 140.])
def test_joint_weights_cover_the_full_parent_and_period_splits(m1):
    binary = StellarPopulationModel(PopulationConfig(**JOINT)).binary
    m2, wm = binary.sample_m2(m1, 10)
    assert wm.sum() == pytest.approx(1., abs=1.e-12)
    _, wp = binary.sample_periods(m1, m2, 10)
    np.testing.assert_allclose(wp.sum(axis=1), 1., atol=1.e-12, rtol=0.)
    _, short = binary.sample_periods(m1, m2, 3, (10.**SUPPORT[0], 100.))
    _, long = binary.sample_periods(m1, m2, 5, (100., 10.**SUPPORT[1]))
    np.testing.assert_allclose(short.sum(axis=1) + long.sum(axis=1), 1., atol=1.e-9, rtol=0.)
    assert (wm[:, None] * wp).sum() == pytest.approx(1., abs=1.e-12)


def test_period_cut_depends_on_the_companion_and_recovers_joint_integral():
    config = PopulationConfig(**JOINT, sampling_method="grid")
    binary = StellarPopulationModel(config).binary
    m2, wm = binary.sample_m2(5., 256, q_range=(.2, .8))
    _, wp = binary.sample_periods(5., m2, 10, period_range=(10., 1000.))
    assert np.ptp(wp.sum(axis=1)) > .1
    expected = JointDistribution(5., .08).moment(.2, .8, (1., 3.))
    assert (wm[:, None] * wp).sum() == pytest.approx(expected, abs=2.e-7)


def test_one_eccentricity_per_period_for_either_mass_shape():
    binary = StellarPopulationModel(PopulationConfig(**JOINT)).binary
    periods = np.geomspace(2., 1000., 10)
    scalar = binary.sample_eccentricities(6., periods, rng=np.random.default_rng(5))
    vector = binary.sample_eccentricities(np.full(10, 6.), periods, rng=np.random.default_rng(5))
    assert isinstance(scalar, np.ndarray) and scalar.shape == (10,)
    np.testing.assert_array_equal(scalar, vector)
    np.testing.assert_array_equal(scalar, binary.sample_eccentricities([6.], periods, rng=np.random.default_rng(5)))
    assert binary.sample_eccentricities(np.arange(1., 11.), periods).shape == (10,)
    with pytest.raises(ValueError, match="shape"):
        binary.sample_eccentricities([1., 2.], periods)


def test_mass_floor_and_invalid_stages():
    binary = StellarPopulationModel(imf=InitialMassFunction(mass_min=.25)).binary
    assert binary.sample_m2(1., 3, (.25, .5))[1].sum() == pytest.approx(1./3.)
    with pytest.raises(ValueError, match="q_range"):
        binary.sample_m2(1., 3, (1.1, 1.5))
    with pytest.raises(ValueError, match="period_range"):
        binary.sample_periods(1., .3, 3, (10., 1.))
    with pytest.raises(ValueError, match="m2"):
        binary.sample_periods(1., 1.1, 5)
    with pytest.raises(ValueError, match="positive integer"):
        binary.sample_m2(.25, 0)
    with pytest.raises(ValueError, match="periods"):
        binary.sample_eccentricities(1., [np.nan, 1.])
