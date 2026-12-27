"""Analytic and independent quadrature checks for the birth-system probabilities."""

from statistics import NormalDist

import numpy as np
import pytest
from scipy.integrate import quad

from popkin import POPBINConfig, POPSINConfig
from popkin.config import PopulationConfig
from popkin.population import InitialMassFunction, StellarPopulationModel
from popkin.population.sampling import sample_1d_distribution


def test_two_segment_stellar_imf_is_the_shared_default():
    imf = InitialMassFunction()
    assert POPBINConfig().imf_scheme == POPSINConfig().imf_scheme == imf.scheme == "kroupa2001"
    assert StellarPopulationModel().imf.breaks == imf.breaks == (0.5,)
    assert imf(0.4) / imf(0.2) == pytest.approx(2.**-1.3)
    for m in (0.5, 0.75, 1., 15.):
        assert imf(2. * m) / imf(m) == pytest.approx(2.**-2.3)


@pytest.mark.parametrize("model, lower, upper, slope", [
    ("kroupa2001", 0.08, 150., 2.3), ("kroupa1993", 0.1, 100., 2.7), ("weisz2015", 0.08, 100., 2.45),
])
def test_imf_integrates_to_one_and_is_continuous(model, lower, upper, slope):
    imf = InitialMassFunction(model)
    assert (imf.mass_min, imf.mass_max) == (lower, upper)
    assert quad(imf, lower, upper, points=[0.5, 1.], epsrel=1.e-12)[0] == pytest.approx(1., abs=1.e-12)
    assert imf(20.) / imf(10.) == pytest.approx(2.**-slope)
    for mass in (0.5, 1.):
        assert imf(np.nextafter(mass, np.inf)) == pytest.approx(imf(mass), rel=1.e-13)
    np.testing.assert_allclose(imf.pdf([0., 1., 2., 200.]), [0., imf(1.), imf(2.), 0.])
    assert imf.integral(2., 7.) == pytest.approx(quad(imf, 2., 7.)[0], rel=1.e-12)


def test_configured_imf_support_is_distinct_from_a_sampling_cut():
    full = InitialMassFunction()
    limited = InitialMassFunction(mass_min=2., mass_max=10.)
    assert limited(1.) == limited(11.) == 0.
    assert limited(3.) == pytest.approx(full(3.) / full.integral(2., 10.))
    assert quad(limited, 2., 10.)[0] == pytest.approx(1.)
    with pytest.raises(ValueError, match="IMF mass limits"):
        InitialMassFunction("kroupa1993", mass_max=150.)


@pytest.mark.parametrize("scheme", ["kroupa2001", "kroupa1993", "weisz2015"])
@pytest.mark.parametrize("method", ["grid", "jitter"])
@pytest.mark.parametrize("fraction", [0.4, "offner2023", "haaften2013"])
def test_full_grid_recovers_system_fractions_and_mass_budget(scheme, method, fraction):
    model = StellarPopulationModel(PopulationConfig(imf_scheme=scheme, binary_fraction=fraction))
    imf = model.imf
    support = (imf.mass_min, imf.mass_max)
    cuts = [x for x in (0.5, 1., 100.) if x < imf.mass_max]
    kwargs = dict(n_grid=5, sampling_method=method, random_seed=42)
    single = model.create_single_star_parameter_space(support, **kwargs)
    binary = model.create_binary_star_parameter_space(support, (0., 1.), **kwargs)
    expected = quad(lambda m: imf(m) * model.frac_binary(m), *support, points=cuts, epsabs=1.e-13)[0]
    assert binary[:, 4].sum() == pytest.approx(expected, abs=2.e-12)
    assert single[:, 1].sum() + binary[:, 4].sum() == pytest.approx(1., abs=2.e-12)
    # Integrate each channel independently, with a uniform companion mass.
    ms = quad(lambda m: imf(m) * model.frac_single(m) * m, *support, points=cuts)[0]
    mb = quad(lambda m: imf(m) * model.frac_binary(m) * (1.5 * m + 0.5 * support[0]),
              *support, points=cuts)[0]
    assert model.average_system_mass() == pytest.approx(ms + mb, rel=2.e-11)
    assert (binary[:, 1] <= binary[:, 0]).all()
    assert (binary[:, 4] > 0.).all()


@pytest.mark.parametrize("low, high", [(0., .05), (.1, 1.), (.2, .8), (.999, 1.)])
@pytest.mark.parametrize("method, n", [("grid", 1), ("grid", 3), ("jitter", 4), ("jitter", 32)])
def test_restricted_companions_keep_joint_probability_even_on_coarse_grids(low, high, method, n):
    model = StellarPopulationModel()
    primary = (0.08, 50.)
    grid = model.create_binary_star_parameter_space(
        primary, (low, high), n_grid=n, sampling_method=method, random_seed=7)
    def selected(m):
        return model.imf(m) * model.frac_binary(m) * (high - max(.08 / m, low)) / (1. - .08 / m)
    start = .08 / high
    cuts = [.5, 1.] + ([.08 / low] if low else [])
    expected = quad(selected, start, 50., points=cuts, epsabs=1.e-14, epsrel=1.e-12)[0]
    assert grid[:, 4].sum() == pytest.approx(expected, rel=1.e-10, abs=1.e-15)
    q = grid[:, 1] / grid[:, 0]
    assert (grid[:, 1] >= .08).all()
    assert ((q >= low - 1.e-15) & (q <= high + 1.e-15)).all()


@pytest.mark.parametrize("scheme", ["sana2012", "hurley2002"])
def test_period_and_separation_cuts_preserve_full_support_probability(scheme):
    model = StellarPopulationModel(PopulationConfig(binary_fraction=0.5, binary_orbit_scheme=scheme))
    if scheme == "sana2012":
        bounds = (10., 1000.)
        fraction = (3.**0.45 - 1.) / (5.5**0.45 - 0.15**0.45)
    else:
        bounds = (30., 3000.)
        fraction = np.log(100.) / np.log(10000. / 3.)
    grid = model.create_binary_star_parameter_space(
        (1., 2.), (0., 1.), bounds, n_grid=4, sampling_method="grid")
    assert (grid[:, 2].min(), grid[:, 2].max()) == bounds
    assert grid[:, 4].sum() == pytest.approx(0.5 * model.imf.integral(1., 2.) * fraction, rel=1.e-12)


def test_jitter_uses_the_conditional_cdf_on_each_axis():
    # One cell isolates all three inverse transforms from grid convergence.
    model = StellarPopulationModel(PopulationConfig(binary_fraction=0.5))
    for seed in range(8):
        rng = np.random.default_rng(seed)
        u, v, w = rng.random(3)
        m, n, period, ecc, weight = model.create_binary_star_parameter_space(
            (1., 50.), (0., 1.), n_grid=1, sampling_method="jitter", random_seed=seed)[0]
        assert (m**-1.3 - 1.) / (50.**-1.3 - 1.) == pytest.approx(u, abs=1.e-12)
        assert (np.log10(period)**0.45 - 0.15**0.45) / (5.5**0.45 - 0.15**0.45) == pytest.approx(v)
        assert (n - 0.08) / (m - 0.08) == pytest.approx(w, abs=1.e-12)
        assert ecc == 0. and weight == pytest.approx(0.5 * model.imf.integral(1., 50.))


@pytest.mark.parametrize("scheme", ["zero", "uniform", "thermal", "sana2012", "moe2017"])
def test_eccentricities_do_not_reweight_the_grid(scheme):
    model = StellarPopulationModel(PopulationConfig(binary_ecc_scheme=scheme))
    options = dict(n_grid=8, random_seed=42)
    grid = model.create_binary_star_parameter_space(**options)
    np.testing.assert_array_equal(grid, model.create_binary_star_parameter_space(**options))
    circular = StellarPopulationModel().create_binary_star_parameter_space(**options)
    np.testing.assert_array_equal(grid[:, [0, 1, 2, 4]], circular[:, [0, 1, 2, 4]])
    ecc = grid[:, 3]
    assert ((0. <= ecc) & (ecc < 1.)).all()
    if scheme == "uniform":
        np.testing.assert_allclose(np.unique(ecc), np.arange(10) / 10.)
    elif scheme == "thermal":
        assert np.mean(ecc**2) == pytest.approx(0.5, abs=0.06)
    elif scheme == "zero":
        assert not ecc.any()
    else:
        assert ecc.any()


@pytest.mark.parametrize("method", ["grid", "jitter"])
@pytest.mark.parametrize("n", [1, 7])
def test_sana_companion_cut_changes_the_primary_support_and_joint_probability(method, n):
    model = StellarPopulationModel(PopulationConfig(binary_mass_ratio_scheme="sana2012"))
    grid = model.create_binary_star_parameter_space(
        (0.08, 50.), (0.2, .5), n_grid=n, sampling_method=method, random_seed=11)
    m1, m2 = grid[:, 0], grid[:, 1]
    assert (m1 >= .16).all() and (m2 >= .2*m1 - 1.e-14).all() and (m2 <= .5*m1).all()
    assert (m2 <= m1).all() and (m2 >= 0.1 * m1 - 1.e-14).all()

    def density(m):
        q0 = max(0.1, 0.08 / m)
        select = quad(lambda q: q**-0.1, max(q0, 0.2), .5)[0]
        total = quad(lambda q: q**-0.1, q0, 1.)[0]
        return model.imf(m) * model.frac_binary(m) * select / total

    expected = quad(density, .16, 50., points=[.4, .5, .8], epsabs=1.e-13)[0]
    assert grid[:, 4].sum() == pytest.approx(expected, rel=1.e-10)


def test_companion_probability_at_and_near_the_imf_floor():
    binary = StellarPopulationModel(PopulationConfig(binary_mass_ratio_scheme="sana2012")).binary
    assert binary.companion_probability(0.08, 0.08, 1.) == 1.
    assert binary.companion_probability(0.08, 0.1, 1.) == 0.
    step = 2.**-40  # Make the two halves exactly equal in floating point.
    assert binary.companion_probability(0.08 + 2 * step, 0.08, 0.08 + step) == pytest.approx(0.5, abs=1.e-12)


@pytest.mark.parametrize("bounds, probability", [
    (None, 0.5654961493278499), ((0.1, 1.e9), 0.955090), ((1.e25, 1.e26), None),
])
def test_raghavan_period_grid_retains_absolute_probability(bounds, probability):
    model = StellarPopulationModel(PopulationConfig(binary_fraction=1., binary_orbit_scheme="raghavan2010"))
    window = bounds or (10.**0.15, 10.**5.5)
    x1, x2 = np.log10(window)
    expected = quad(NormalDist(5.03, 2.28).pdf, x1, x2)[0]
    if probability is not None:
        assert expected == pytest.approx(probability, abs=5.e-7)
    for method in ("grid", "jitter"):
        grid = model.create_binary_star_parameter_space(
            (0.75, 1.25), (0., 1.), bounds, n_grid=6, sampling_method=method, random_seed=2)
        assert grid[:, 4].sum() == pytest.approx(expected * model.imf.integral(0.75, 1.25), rel=1.e-11, abs=0.)
        assert (grid[:, 4] > 0.).all()
        assert np.all((grid[:, 2] >= window[0]) & (grid[:, 2] <= window[1]))
        if method == "grid":
            assert (grid[:, 2].min(), grid[:, 2].max()) == window


def test_raghavan_and_sana_inverse_cdfs():
    model = StellarPopulationModel(PopulationConfig(
        binary_orbit_scheme="raghavan2010", binary_mass_ratio_scheme="sana2012", binary_ecc_scheme="sana2012"))
    cdf = NormalDist(5.03, 2.28).cdf
    for seed in range(5):
        _, v, w, u = np.random.default_rng(seed).random(4)
        m, n, period, e, _ = model.create_binary_star_parameter_space(
            (1., 1.25), (0., 1.), n_grid=1, sampling_method="jitter", random_seed=seed)[0]
        assert (cdf(np.log10(period)) - cdf(0.15)) / (cdf(5.5) - cdf(0.15)) == pytest.approx(v)
        assert ((n / m)**0.9 - 0.1**0.9) / (1. - 0.1**0.9) == pytest.approx(w)
        assert (e / 0.9)**0.58 == pytest.approx(u)


@pytest.mark.parametrize("scheme", ["zero", "uniform", "thermal", "sana2012"])
def test_independent_eccentricities_ignore_masses_and_orbital_coordinates(scheme):
    by_period = StellarPopulationModel(PopulationConfig(binary_ecc_scheme=scheme)).binary
    by_sep = StellarPopulationModel(PopulationConfig(
        binary_orbit_scheme="hurley2002", binary_ecc_scheme=scheme)).binary
    periods = np.geomspace(2., 1.e5, 10)
    separations = np.geomspace(10000., 3., 10)
    expected = by_period.sample_eccentricities(1., periods)
    actual = by_sep.sample_eccentricities(np.arange(1., 11.), separations=separations)
    np.testing.assert_array_equal(actual, expected)


def test_custom_fractions_and_zero_probability_cells():
    model = StellarPopulationModel(PopulationConfig(binary_fraction=lambda m: np.minimum(1., m / 2.)))
    grid = model.create_single_star_parameter_space((1., 4.), n_grid=24)
    assert (grid[:, 0] <= 2.).all()
    expected = quad(lambda m: model.imf(m) * (1. - m / 2.), 1., 2.)[0]
    assert grid[:, 1].sum() == pytest.approx(expected, rel=1.e-10)
    with pytest.raises(ValueError, match="positive probability"):
        StellarPopulationModel(PopulationConfig(binary_fraction=1.)).create_single_star_parameter_space(n_grid=2)
    with pytest.raises(ValueError, match="No binary"):
        model.create_binary_star_parameter_space((1., 2.), (0., .03), n_grid=1)


@pytest.mark.parametrize("space", ["linear", "ln", "log10"])
@pytest.mark.parametrize("pdf_space", ["linear", "ln", "log10"])
def test_density_and_grid_coordinates_are_independent(space, pdf_space):
    density = {"linear": lambda x: 1., "ln": np.exp, "log10": lambda x: np.log(10.) * 10.**x}[pdf_space]
    samples = sample_1d_distribution(density, (2., 6.), 4, sample_space=space, pdf_space=pdf_space,
                                     normalization_range=(1., 9.), jitter=True, seed=6)
    edges = np.linspace(2., 6., 5) if space == "linear" else np.geomspace(2., 6., 5)
    np.testing.assert_allclose(samples[:, 1], np.diff(edges) / 8., rtol=1.e-12)
    np.testing.assert_allclose(samples[:, 0], np.random.default_rng(6).uniform(edges[:-1], edges[1:]))
