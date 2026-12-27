"""Remnant formation, kick sampling and the event row seen by the binary."""

import numpy as np
import pytest

from popkin import EvolutionConfig
from popkin.constants import Z_sun
from popkin.runtime.jit import jit_enabled
from popkin.stars import BinaryStar, SingleStar
from popkin.stars import single_star as physics

requires_python = pytest.mark.skipif(jit_enabled, reason="JIT fixes the physics settings at compilation")


def _progenitor(mass, co, seed=1):
    star = SingleStar(7, Z_sun, mass, seed, max_evolution_steps=4)
    star.M_core = star.M_co_core = co
    return star


@requires_python
@pytest.mark.parametrize("mass", [2.25, 2.26, 2.27])
def test_mandel_kick_with_maltsev_at_lowest_ccsn_masses(monkeypatch, mass):
    monkeypatch.setattr(physics, "ccsn_kick_prescription", "mandel2020")
    star = SingleStar(7, 0.02, mass, max_evolution_steps=4)
    star.type = 8
    star.StellarCal()
    star.age = star.tn + 1.e-8
    star.update()
    assert (star.event, star.type, star.mass) == ("CCSN", 13, 1.4)
    mean = 520. * max(0., 0.773 * mass - 0.35 - 1.4) / 1.4
    assert star.kick_mean == pytest.approx(mean)
    assert star.kick_sigma == pytest.approx(0.3 * mean)
    assert np.isfinite(star.v_kick).all()
    assert (np.linalg.norm(star.v_kick) > 0.) == (mean > 0.)


def test_accreting_ns_uses_bh_properties_on_collapse_step():
    star = SingleStar(13, 0.02, 2.49, max_evolution_steps=4)
    star.mass = physics.max_ns_mass
    star.update()
    assert star.type == 13 and star.event == "None"
    star.mass += 0.01
    star.update()
    star.save()
    row = star.data[0]
    assert (row["type"], row["event"]) == (14, b"AIC")
    assert star.mass_pre_sn == row["mass"] == row["M_core"] == star.mass
    assert row["R"] == row["R_core"] == 4.24e-6 * star.mass
    assert row["L"] == 1.e-10 and star.age == 0.
    star.reset()
    star.update()
    assert star.event == "None" and np.isnan(star.mass_pre_sn)


@requires_python
def test_mandel_kick_above_cutoff_can_still_be_sampled(monkeypatch):
    monkeypatch.setattr(physics, "ccsn_kick_prescription", "mandel2020")
    star = _progenitor(19., 14., seed=10)
    star.first_mt_case = 1
    star.SN_explosion(19.)
    assert star.type == 13 and star.kick_mean == pytest.approx(4680.)
    monkeypatch.setattr(np.random, "normal", lambda mu, sigma: mu)
    star.SN_kick()
    assert 0. < np.linalg.norm(star.v_kick) < 2000.


def test_one_accretion_collapse_preserves_progenitor_mass():
    star = SingleStar(12, 0.02, 1.2, max_evolution_steps=4)
    star.mass = physics.ecsn_core_mass_threshold
    star.update()
    assert (star.event, star.type) == ("AIC", 13)
    assert star.mass_pre_sn == physics.ecsn_core_mass_threshold
    assert star.mass == star.M_core == 1.3
    assert star.age == 0. and np.isfinite(star.v_kick).all()


@pytest.mark.parametrize("wd_type, initial, final", [(10, 0.6, 0.71), (11, 1., 1.16)])
def test_helium_transfer_ia_preserves_mass_for_orbit(wd_type, initial, final):
    donor = SingleStar(7, 0.02, 1., max_evolution_steps=4)
    wd = SingleStar(wd_type, 0.02, initial, max_evolution_steps=4)
    binary = BinaryStar(donor, wd, sep=10., max_evolution_steps=4)
    donor.update()
    wd.mass = final
    wd.update()
    donor.R_mt = 1.01 * donor.R_rl
    binary.RLOF(0)
    assert wd.event == "Ia" and wd.mass_pre_sn == final
    assert wd.mass == wd.M_core == wd.M_co_core == 0.
    binary.process_massless_SN()
    assert binary.state == "disrupted"
    assert wd.data[0]["event"] == b"Ia" and wd.data[0]["M_core"] == 0.
    assert np.isfinite([binary.data[0]["v1_offset_" + axis] for axis in "xyz"]).all()


@pytest.mark.parametrize("engine, co, proto, fallback", [
    ("rapid", 2.49, 1., 0.2), ("rapid", 2.5, 1., 0.201),
    ("rapid", 6., 1., 9.), ("rapid", 6.5, 1., 9.), ("rapid", 7., 1., 5.1),
    ("delayed", 2.5, 1.2, 0.2), ("delayed", 3.5, 1.2, 0.7),
    ("delayed", 6., 1.3, 8.7 - 5. * (0.133 * 8.7 - 0.093)),
    ("delayed", 6.5, 1.4, 8.6 - 4.5 * (0.133 * 8.6 - 0.093)),
])
def test_fryer_mass_and_fallback(engine, co, proto, fallback):
    star = _progenitor(10., co)
    getattr(star, "SN_remnant_fryer2012_" + engine)()
    assert star.f_fb == pytest.approx(fallback / (10. - proto))
    baryonic = proto + fallback
    if co < 6.:
        assert star.type == 13
        assert star.mass == pytest.approx(-6.6667 + 0.6667 * np.sqrt(100 + 30 * baryonic))
    else:
        assert star.type == 14
        assert star.mass == pytest.approx(0.9 * baryonic)


def test_delayed_fallback_cannot_exceed_remaining_mass():
    star = _progenitor(1.39, 1.38925)
    star.SN_remnant_fryer2012_delayed()
    assert star.f_fb == 1.
    assert star.mass == pytest.approx(-6.6667 + 0.6667 * np.sqrt(100 + 30 * 1.39))


@pytest.mark.parametrize("case, low, high, direct", [
    (0, 6.6, 7.2, 13.), (1, 7.4, 8.4, 15.4), (2, 7.7, 8.3, 15.2), (3, 6.6, 7.1, 13.2),
])
def test_maltsev_direct_collapse_intervals(case, low, high, direct):
    for co in (low, high, direct):
        star = _progenitor(20., co)
        star.first_mt_case = case
        star.SN_explosion(18.)
        assert (star.type, star.mass, star.f_fb) == (14, 18., 1.)
        assert star.mass_pre_sn == 20.
        star.SN_kick()
        np.testing.assert_array_equal(star.v_kick, np.zeros(3))


@requires_python
def test_maltsev_fallback_window_and_random_draws(monkeypatch):
    monkeypatch.setattr(physics, "ccsn_remnant_maltsev_fallback_model", "A")
    draws = iter([0.12, 0.12, 0.09])
    monkeypatch.setattr(np.random, "random", lambda: next(draws))
    for core, expected in [(9., 13), (10.2, 13), (8., 14)]:
        star = _progenitor(15., core)
        star.SN_remnant_maltsev2025(12.)
        assert star.type == expected
    monkeypatch.setattr(physics, "ccsn_remnant_maltsev_fallback_model", "B")
    for expected in (13, 14):
        star = _progenitor(15., 9.)
        star.SN_remnant_maltsev2025(12.)
        assert star.type == expected
        assert star.mass == pytest.approx(1.4 if expected == 13 else 6.7)


def test_direct_collapse_respects_remaining_mass():
    star = _progenitor(15., 14.)
    star.SN_explosion(16.)
    assert star.mass == star.mass_pre_sn == 15.


@pytest.mark.parametrize("co", [1.4, 2.5, 4., 7., 8.])
def test_mandel_mass_bounds_and_fallback(co):
    for seed in range(8):
        star = _progenitor(12., co, seed)
        star.SN_remnant_mandel2020(11.)
        assert 0. <= star.f_fb <= 1.
        if star.type == 13:
            assert 1.13 <= star.mass < 2.
        else:
            assert star.type == 14 and 2. <= star.mass <= 11.
        if co >= 8.:
            assert star.mass == 11. and star.f_fb == 1.


def test_lognormal_zero_dispersion_unreachable_cutoff():
    options = dict(ccsn_kick_prescription="lognormal", ccsn_kick_lognormal_sigma=0.,
                   ccsn_kick_lognormal_mu=0.)
    with pytest.raises(ValueError, match="vmax"):
        EvolutionConfig(**options, ccsn_kick_lognormal_vmax=0.5)
    EvolutionConfig(**options, ccsn_kick_lognormal_vmax=1.)
    EvolutionConfig(**options, ccsn_kick_lognormal_vmax=None)
    EvolutionConfig(ccsn_kick_lognormal_sigma=0., ccsn_kick_lognormal_vmax=1.)


@requires_python
def test_lognormal_rare_tail_respects_cutoff(monkeypatch):
    monkeypatch.setattr(physics, "ccsn_kick_lognormal_vmax", 0.1)
    star = _progenitor(10., 3.)
    speeds = np.array([star._lognormal_kick_speed() for _ in range(200)])
    assert np.all((speeds > 0.) & (speeds <= 0.1))
    assert np.ptp(speeds) > 0.
