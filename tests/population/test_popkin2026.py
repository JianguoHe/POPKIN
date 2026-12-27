"""Tests for the joint binary birth model and its absolute normalization."""

import json

import numpy as np
import pytest
from scipy.integrate import quad

from popkin import POPBINConfig, POPSINConfig, run
from popkin.drivers._preflight import _grid
from popkin.config import PopulationConfig
from popkin.population import StellarPopulationModel
from popkin.population.popkin2026 import (
    JointDistribution, SUPPORT, _companion_frequency, _dwarf_parameters, _ratio_parameters, _integral,
    inner_limit, period_breaks,
)
from popkin.population.distributions import moe2017


JOINT = dict(binary_mass_ratio_scheme="popkin2026", binary_orbit_scheme="popkin2026", binary_ecc_scheme="moe2017")


def _model(**kwargs):
    return StellarPopulationModel(PopulationConfig(**JOINT, **kwargs))


@pytest.mark.parametrize("mass", [0.08, 0.105, 0.6, 0.7, 0.8, 1., 3.5, 7., 28., 40., 150.])
def test_joint_normalization_and_partition_at_fixed_primary(mass):
    law = JointDistribution(mass, 0.08)
    assert law.moment(0., 1.) == pytest.approx(1., abs=1.e-13)
    assert law.moment(0., 0.09) == 0.
    windows = [(0.15, 1.9), (1.9, 5.3), (5.3, 8.)]
    ratios = [(0., 0.3), (0.3, 0.97), (0.97, 1.)]
    partition = sum(law.moment(lo, hi, window) for window in windows for lo, hi in ratios)
    assert partition == pytest.approx(1., abs=3.e-10)
    mean = _model().binary.mean_companion_mass(mass)
    assert max(0.08, mass * 0.1) <= mean <= mass
    if mass > 40.:
        assert law.moment(0.2, 0.8) == pytest.approx(JointDistribution(40., 0.08).moment(0.2, 0.8))


def test_literature_slopes_twin_definition_and_frequency():
    # Moe & Di Stefano (2017), Eqs. 5–15 and 20–23.
    assert _ratio_parameters(1., 1.) == pytest.approx((0.3, -0.5, 0.30))
    assert _ratio_parameters(3.5, 4.5) == pytest.approx((-0.4, -1.2, 0.))
    assert _ratio_parameters(10., 3.) == pytest.approx((-0.2, -1.7, 0.))
    assert _ratio_parameters(10., 7.) == pytest.approx((-1.5, -2., 0.))
    assert _integral(0.1, 0.3, -1.) == pytest.approx(np.log(3.))
    np.testing.assert_allclose(_companion_frequency(1., np.array([0.5, 2.7, 5.5])), [.020, .039, .078])
    law = JointDistribution(1., 0.08)
    # The excess is defined relative to q > 0.3. Include the power-law tail too.
    expected = 0.3 + 0.7 * (1. - np.sqrt(0.95)) / (1. - np.sqrt(0.3))
    assert law.moment(.95, 1., (.2, 1.)) / law.moment(.3, 1., (.2, 1.)) == pytest.approx(expected)
    assert law.moment(.95, 1., (.2, 1.)) / law.moment(.1, 1., (.2, 1.)) < expected


def test_dwarf_ratio_slopes_use_the_measured_intermediate_separation_bins():
    # Offner et al. (2023), Table 1. No slope is reported in the lowest bin.
    centers = np.sqrt([.075 * .15, .15 * .3, .3 * .6])
    gamma, _, _ = _dwarf_parameters(centers, 0.9)
    np.testing.assert_allclose(gamma, [0.7, 0.7, 0.1])


def test_dwarf_separation_law_uses_both_masses():
    for m, a, sigma in [(np.sqrt(.075 * .15), 4., .7), (np.sqrt(.3 * .6), 25., 1.3)]:
        law = JointDistribution(m, .08)
        for q in (.81, 1.):
            peak = np.log10(365.25 * np.sqrt(a**3 / (m * (1. + q))))
            assert law.density(q, peak + 1.5 * sigma) / law.density(q, peak) == pytest.approx(np.exp(-.5))


def test_joint_sampler_uses_conditional_eccentricity_without_independent_options():
    periods = np.array([2., 4., 100., 100., 100., 1.e7])
    primary = np.array([9., 1., 1., 5., 9., 9.])
    ecc = _model().binary.sample_eccentricities(primary, periods, rng=np.random.default_rng(7))
    assert (ecc[:2] == 0.).all()
    late, early = 0.6 - 0.7 / 1.5, 0.9 - 0.2 / 1.5
    k = 1. + np.array([late, (late + early) / 2., early, 0.9 - 0.2 / 4.5])
    y = ecc[2:] / (1. - (periods[2:] / 2.)**(-2. / 3.))
    core = 0.8 / (0.8 + 0.1 * k)
    cdf = np.where(y <= .8, core * (y / .8)**k, 1. - (1. - core) * ((1. - y) / .2)**2)
    np.testing.assert_allclose(cdf, np.random.default_rng(7).random(6)[2:])


def test_conditional_eccentricity_inverts_core_and_triangle():
    periods = np.array([2., 3., 100., 100., 100.])
    u = np.array([.95, .4, .2, .9, .99999])
    e = moe2017(np.full(len(u), 10.), periods, u)
    assert (e[:2] == 0.).all()
    k = 1. + 0.9 - 0.2 / 1.5
    core = 0.8 / (0.8 + 0.1 * k)
    y = e[2:] / (1. - (100. / 2.)**(-2. / 3.))
    assert (y < 1.).all()
    cdf = np.where(y <= .8, core * (y / .8)**k, 1. - (1. - core) * ((1. - y) / .2)**2)
    np.testing.assert_allclose(cdf, u[2:])


@pytest.mark.parametrize("scheme", ["kroupa2001", "kroupa1993", "weisz2015"])
@pytest.mark.parametrize("method", ["grid", "jitter"])
def test_joint_grid_and_single_grid_share_one_mass_budget(scheme, method):
    population = _model(imf_scheme=scheme)
    bounds = (population.imf.mass_min, population.imf.mass_max)
    options = dict(n_grid=6, sampling_method=method, random_seed=232)
    one = population.create_single_star_parameter_space(bounds, **options)
    pairs = population.create_binary_star_parameter_space(bounds, (0., 1.), **options)
    assert one[:, 1].sum() + pairs[:, 4].sum() == pytest.approx(1., abs=1.e-11)
    assert (pairs[:, 4] > 0.).all()
    assert np.all(pairs[:, 1] <= pairs[:, 0])
    assert np.all(pairs[:, 1] >= np.maximum(bounds[0], 0.1 * pairs[:, 0]) - 1.e-14)
    if method == "grid":
        assert np.all(pairs[pairs[:, 0] == bounds[0], 1] == bounds[0])
    cfg = dict(**JOINT, imf_scheme=scheme, n_grid=3, sampling_method=method)
    single, _ = _grid(POPSINConfig(m_range=bounds, **cfg))
    pair, _ = _grid(POPBINConfig(m1_range=bounds, log10_period_range=(1., 2.), **cfg))
    assert single.average_system_mass() == pair.average_system_mass() == population.average_system_mass()
    if scheme == "kroupa2001":
        assert pair.average_system_mass() == pytest.approx(0.755124028, abs=2.e-9)


@pytest.mark.parametrize("cuts", [(.08001, .3), (.1, 1.), (.5, .96), (.95, 1.)])
def test_restricted_grid_preserves_both_selection_probabilities(cuts):
    model = _model()
    def make(window, n, method, seed):
        return model.create_binary_star_parameter_space(
            (.08, 150.), cuts, 10.**np.array(window), n_grid=n, sampling_method=method, random_seed=seed)
    full = make(SUPPORT, 1, "grid", 1)[:, 4].sum()
    a = make((.15, 3.25), 4, "grid", 2)
    b = make((3.25, 8.), 11, "jitter", 3)
    assert a[:, 4].sum() + b[:, 4].sum() == pytest.approx(full, rel=2.e-9)
    np.testing.assert_array_equal(b, make((3.25, 8.), 11, "jitter", 3))
    assert b[:, 4].sum() == pytest.approx(make((3.25, 8.), 7, "jitter", 4)[:, 4].sum(), rel=1.e-10)
    for g in (a, b):
        q = g[:, 1] / g[:, 0]
        assert ((q >= cuts[0] - 1.e-15) & (q <= cuts[1] + 1.e-15)).all()
        assert (np.log10(g[:, 2]) <= inner_limit(g[:, 0]) + 1.e-13).all()
        assert np.isfinite(g).all() and (g[:, 4] > 0.).all()


def test_one_cell_jitter_follows_the_selected_joint_cdf():
    # All masses here are above the last calibration point. The normalized
    # law is constant in M1, so the primary CDF is the truncated IMF.
    model = _model(binary_fraction=0.5)
    u, v, w = np.random.default_rng(13).random(3)
    m, m2, p, _, weight = model.create_binary_star_parameter_space(
        (45., 90.), (0., 1.), (10., 10000.), n_grid=1, random_seed=13)[0]
    law = JointDistribution(m, .08)
    q = m2 / m
    assert (m**-1.3 - 45.**-1.3) / (90.**-1.3 - 45.**-1.3) == pytest.approx(u, abs=2.e-9)
    selected = law.moment(.1, 1., (1., 4.))
    assert weight == pytest.approx(.5 * model.imf.integral(45., 90.) * selected, rel=1.e-10)
    assert law.moment(.1, q, (1., 4.)) / selected == pytest.approx(v, abs=1.e-8)
    def cdf(end):
        return quad(lambda x: law.density(q, x), 1., end, points=period_breaks(m), epsabs=1.e-11)[0]
    assert cdf(np.log10(p)) / cdf(4.) == pytest.approx(w, abs=1.e-8)


@pytest.mark.parametrize("ratio", ["uniform", "sana2012", "popkin2026"])
@pytest.mark.parametrize("orbit", ["sana2012", "raghavan2010", "hurley2002", "popkin2026"])
def test_all_model_combinations_share_the_ratio_mass_budget(ratio, orbit):
    base = StellarPopulationModel(PopulationConfig(binary_mass_ratio_scheme=ratio))
    expected = base.average_system_mass()
    reference = None
    for ecc in ("zero", "uniform", "thermal", "sana2012", "moe2017"):
        config = POPBINConfig(binary_mass_ratio_scheme=ratio, binary_orbit_scheme=orbit,
                              binary_ecc_scheme=ecc, q_range=(.2, .8), n_grid=3)
        pop, grid = _grid(config)
        assert np.isfinite(grid).all() and (grid[:, 4] > 0.).all()
        assert pop.average_system_mass() == expected
        if reference is None:
            reference = grid
        np.testing.assert_array_equal(grid[:, [0, 1, 2, 4]], reference[:, [0, 1, 2, 4]])
        assert ((grid[:, 3] >= 0.) & (grid[:, 3] < 1.)).all()
        if ecc == "zero":
            assert not grid[:, 3].any()


@pytest.mark.parametrize("ratio, k", [("uniform", 1.), ("sana2012", .9)])
def test_mixed_period_acceptance_integrates_over_the_actual_ratio_law(ratio, k):
    cfg = PopulationConfig(binary_fraction=.5, binary_mass_ratio_scheme=ratio,
                           binary_orbit_scheme="popkin2026")
    pop = StellarPopulationModel(cfg)
    # Above 40 the period fit freezes. Integrate the conditional law directly
    # over linear q and use an independent IMF integral for each primary.
    law = JointDistribution(40., .08)
    def f(q):
        return k * q**(k - 1.) * law.q_density(q, (1., 3.)) / law.q_density(q, SUPPORT)
    selected = quad(f, .11, .99, points=[.3, .95], epsabs=1.e-12)[0]
    def integrand(m):
        floor = .08 / m if ratio == "uniform" else .1
        return pop.imf(m) * .5 * selected / (1. - floor**k)
    expected = quad(integrand, 45., 90.)[0]
    for n, method in ((1, "grid"), (4, "jitter")):
        grid = pop.create_binary_star_parameter_space(
            (45., 90.), (.11, .99), (10., 1000.), n_grid=n, sampling_method=method)
        assert grid[:, 4].sum() == pytest.approx(expected, rel=2.e-9)


def test_unavailable_long_orbit_window_is_rejected():
    with pytest.raises(ValueError, match="No inner binaries"):
        _grid(POPBINConfig(**JOINT, m1_range=(35., 40.), log10_period_range=(7., 8.)))
    with pytest.raises(ValueError, match="log10_period_range"):
        _grid(POPBINConfig(**JOINT, log10_period_range=(.15, 8.1)))


def test_fixed_mass_ratio_boundary_survives_roundoff():
    grid = _model().create_binary_star_parameter_space(
        (.08, 150.), (.1, .6), n_grid=4, sampling_method="grid")
    assert np.isfinite(grid).all() and (grid[:, 4] > 0.).all()
    assert grid[0, 0] == pytest.approx(.08 / .6)
    assert grid[0, 1] == pytest.approx(.08)
    assert grid[-1, 1] == pytest.approx(.6 * grid[-1, 0])


def test_birth_snapshot_matches_evolved_period_and_eccentricity(tmp_path):
    config = POPBINConfig(**JOINT, environment=None, metallicity=.02,
                          jit_enabled=False, parallel=1, max_evolution_time=.01, n_grid=3,
                          m1_range=(.3, 10.), q_range=(.1, 1.), log10_period_range=(1., 7.),
                          targets=[dict(filename="all", binary="time == 0")],
                          output_columns={"binary": ["index", "time", "m1", "m2", "period", "ecc", "weight"]},
                          output_format="npy")
    _, grid = _grid(config)
    output = run(config, workspace=tmp_path)
    snap = json.loads((tmp_path / "logs/run_config.json").read_text())
    assert all(snap["config"][key] == value for key, value in JOINT.items())
    assert "binary_ecc_scheme" not in snap["inactive_parameters"]
    rows = np.load(output / "all_Z002.npy")
    birth = rows[rows["time"] == 0.]
    assert len(birth) == len(grid)
    for i, key in enumerate(("m1", "m2", "period", "ecc", "weight")):
        np.testing.assert_allclose(birth[key], grid[birth["index"], i], rtol=1.e-11, atol=1.e-12)
