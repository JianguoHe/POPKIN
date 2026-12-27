"""Normalization, sampling and survey-window checks for the optional low-q extension."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

from popkin import POPBINConfig, POPSINConfig
from popkin.population import StellarPopulationModel, low_q
from popkin.population.popkin2026 import SUPPORT, inner_limit


def config(ratio, orbit="popkin2026", **kw):
    return POPBINConfig(binary_mass_ratio_scheme=ratio, binary_orbit_scheme=orbit,
                        binary_low_q_scheme="survey", **kw)


@pytest.mark.parametrize("ratio", ["sana2012", "popkin2026"])
def test_offner_selection_and_mass_budget(ratio):
    settings = config(ratio)
    model = StellarPopulationModel(settings)
    old = StellarPopulationModel(replace(settings, binary_low_q_scheme="native"))
    m = np.array([.08, .4, .8, 1., 1.25, 1.5, 1.6, 2., 5., 10., 40., 150.])
    h, l = low_q.components(m, .08)
    np.testing.assert_allclose(model.frac_binary(m), h + l)
    np.testing.assert_allclose(model.frac_single(m) + h + l, 1.)
    np.testing.assert_allclose((h+l)[m <= 1.25], old.frac_binary(m[m <= 1.25]))
    np.testing.assert_allclose(h[m >= 1.6], old.frac_binary(m[m >= 1.6]))
    assert np.all(l[m <= .8] == 0.) and np.all(l[m > .8] > 0.)
    selected = model.binary.companion_probability(m, .08, .1*m)
    np.testing.assert_allclose(selected * (h+l), l, atol=1.e-14)
    expected = h*old.binary.mean_companion_mass(m) + l*(.08 + .1*m)/2
    np.testing.assert_allclose((h+l)*model.binary.mean_companion_mass(m), expected)
    single = StellarPopulationModel(POPSINConfig(binary_mass_ratio_scheme=ratio, binary_low_q_scheme="survey"))
    assert single.average_system_mass() == model.average_system_mass()
    full = model.create_binary_star_parameter_space((.08, 150.), n_grid=5)
    one = single.create_single_star_parameter_space((.08, 150.), n_grid=6)
    assert full[:,4].sum() + one[:,1].sum() == pytest.approx(1., abs=1.e-10)


@pytest.mark.parametrize("ratio", ["uniform", "sana2012", "popkin2026"])
@pytest.mark.parametrize("method", ["grid", "jitter"])
def test_conditional_low_orbits_sample_exact_counts_and_correct_weights(ratio, method):
    model = StellarPopulationModel(config(ratio, sampling_method=method))
    b = model.binary
    for m in (.08, .8, 1., 2.5, 10., 80.):
        for n in (1, 2, 15):
            m2, weights = b.sample_m2(m, n)
            assert m2.shape == weights.shape == (n,)
            assert np.all(weights > 0.) and weights.sum() == pytest.approx(1., abs=1.e-12)
            assert np.all(m2 >= .08) and np.all(m2 <= m)
            periods, wp = b.sample_periods(m, m2, 4)
            assert np.all(np.log10(periods) <= inner_limit(m) + 1.e-12)
            np.testing.assert_allclose(wp.sum(axis=1), 1., atol=1.e-11, rtol=0.)
    with pytest.raises(ValueError, match="q_range"):
        b.sample_m2(.8, 5, (0., .1))
    for bounds in ((.01, .04), (.04, .15), (.05, .1), (.1, .9)):
        m2, weights = b.sample_m2(10., 12, bounds)
        assert weights.sum() == pytest.approx(b.companion_probability(10., 10*bounds[0], 10*bounds[1]))
        assert (m2 >= bounds[0]*10).all() and (m2 <= bounds[1]*10).all()
        if bounds[1] <= .1:
            assert (m2 / 10. < .1).all()
    _, wp = b.sample_periods(10., [.3, .7, 2.], 7, period_range=(3., 8.5))
    assert 0. < wp[0].sum() < wp[1].sum() < 1.
    for m2, row in zip([.3,.7,2.], wp, strict=True):
        _, left = b.sample_periods(10., m2, 1, (10**SUPPORT[0], 3.))
        _, right = b.sample_periods(10., m2, 3, (8.5, 1.e8))
        assert left.sum() + row.sum() + right.sum() == pytest.approx(1., abs=1.e-10)


@pytest.mark.parametrize("ratio", ["sana2012", "popkin2026"])
@pytest.mark.parametrize("orbit", ["sana2012", "popkin2026", "hurley2002", "raghavan2010"])
def test_catalogue_cuts_are_absolute_and_partition_q(ratio, orbit):
    c = config(ratio, orbit, binary_ecc_scheme="moe2017", n_grid=4, m1_range=(2., 12.))
    model = StellarPopulationModel(c)
    def make(bounds):
        return model.create_binary_star_parameter_space(q_range=bounds)
    full = make((0.,1.))
    below = make((0.,.1))
    above = make((.1,1.))
    assert (below[:,1] < .1 * below[:,0]).all() and (below[:,1] >= .08).all()
    assert (above[:,1] >= .1 * above[:,0] - 1.e-13).all()
    assert (full[:,4] > 0.).all() and np.isfinite(full).all()
    assert full[:,4].sum() == pytest.approx(above[:,4].sum()+below[:,4].sum(), abs=1.e-10)
    original = StellarPopulationModel(replace(c, binary_low_q_scheme="native"))
    assert above[:,4].sum() == pytest.approx(original.create_binary_star_parameter_space()[:,4].sum(),
                                             abs=1.e-10)
    np.testing.assert_array_equal(full, make((0.,1.)))


@pytest.mark.parametrize("fraction", [.4, "haaften2013"])
def test_other_fraction_choices_keep_their_total(fraction):
    c = config("sana2012", binary_fraction=fraction)
    m = np.geomspace(.08, 150., 50)
    native = StellarPopulationModel(replace(c, binary_low_q_scheme="native"))
    np.testing.assert_array_equal(native.frac_binary(m), StellarPopulationModel(c).frac_binary(m))


def test_short_period_constraint_and_partition_at_ogle_edge():
    m = StellarPopulationModel(config("popkin2026"))
    for n in (1, 4):
        def weight(q, window):
            g = m.create_binary_star_parameter_space((6.,16.), q, window, n_grid=n)
            return g[:,4].sum()/m.imf.integral(6.,16.)
        w = (3.,8.5)
        predicted = weight((.06,.1), w)
        assert predicted == pytest.approx(.0077, abs=2.e-6)
        assert weight((0.,.1), w) == pytest.approx(weight((0.,.06), w) + predicted, abs=1.e-12)
        assert weight((0.,.1), None) == pytest.approx(
            weight((0.,.1), (10.**.15, 3.)) + weight((0.,.1), (3., 1.e8)), abs=1.e-11)
        # Independently integrate the calibrated absolute low-branch frequency.
        def integrand(mass):
            return m.imf(mass) * (1.-low_q.offner_fraction(mass)) * -np.expm1(-7.24*(.1-.08/mass))
        assert weight((0.,.1), None) == pytest.approx(
            quad(integrand, 6.,16.)[0]/m.imf.integral(6.,16.), abs=1.e-11)


def test_vanishing_tail_and_mass_floor():
    model = StellarPopulationModel(config("sana2012", binary_fraction=lambda m: .6 * (m < .8)))
    grid = model.create_binary_star_parameter_space((.08, 1.5), n_grid=4)
    assert (grid[:, 1] >= .1 * grid[:, 0]).all()
    with pytest.raises(ValueError, match="positive probability"):
        model.create_binary_star_parameter_space((.08, 1.5), (0., .1), n_grid=4)
    for ratio in ("uniform", "sana2012", "popkin2026"):
        binary = StellarPopulationModel(config(ratio, "sana2012")).binary
        with pytest.raises(ValueError, match="q_range"):
            binary.sample_m2(.8, 3, (0., .1))
