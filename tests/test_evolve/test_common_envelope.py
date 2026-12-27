"""Common-envelope energetics, interaction records and merger products."""

from itertools import combinations_with_replacement

import numpy as np
import pytest

from popkin.constants import T_eff_sun
from popkin.runtime.jit import jit_enabled
from popkin.stars import BinaryStar, SingleStar
from popkin.stars import binary_star as binary_physics
from popkin.stars import single_star as stellar
from popkin.stars.binding_energy import lambda_XL2010, z002, z0001, z00001

requires_python = pytest.mark.skipif(jit_enabled, reason="Physics switches are fixed during JIT compilation")


def _star(stage, z=0.02):
    """Construct a representative physical model in each pre-interaction phase."""
    mass = (0.55, 2., 4., 3., 5., 5., 4., 1., 2., 1., 0.3, 0.7, 1.16, 1.4, 7.)[stage]
    initial = 1 if 2 <= stage <= 6 else 7 if stage in (8, 9) else stage
    star = SingleStar(initial, z, mass, max_evolution_steps=8)
    t = star.tscls
    if stage in (1, 7):
        star.age = 0.3 * star.t_ms
    elif stage == 2:
        star.age = (star.t_ms + t[1]) / 2.
    elif stage == 3:
        star.age = (t[1] + t[2]) / 2.
    elif stage == 4:
        star.age = t[2] + 0.3 * t[3]
    elif stage == 5:
        star.age = (t[2] + t[3] + t[13]) / 2.
    elif stage == 6:
        star.age = (t[13] + star.tn) / 2.
    elif stage in (8, 9):
        star.age = star.t_ms + (0.05 if stage == 8 else 0.99) * (star.tn - star.t_ms)
    star.update()
    assert star.type == stage
    return star


def _interact(first, second, z):
    a, b = _star(first, z), _star(second, z)
    total = a.mass + b.mass
    binary = BinaryStar(a, b, sep=0.5, max_evolution_steps=8)
    if first in (2, 3, 4, 5, 6, 8, 9) or second in (2, 3, 4, 5, 6, 8, 9):
        binary.CE_evolution(0)
    else:
        binary.collision(0)
    assert a.mass + b.mass <= total + 1.e-10
    assert binary.totalmass == pytest.approx(a.mass + b.mass)
    products = []
    for s in (a, b):
        assert 0. <= s.M_core <= s.mass + 1.e-10
        assert np.isfinite([s.mass, s.M_core, s.R, s.Teff, s.age]).all()
        if s.type != 15:
            assert 0. <= s.spin <= s.critical_spin() * (1. + 1.e-12)
            assert s.Teff == pytest.approx(T_eff_sun * (s.L / s.R**2)**0.25)
            products.append((s.type, s.mass, s.M_core, s.age, s.R, s.Teff))
    return sorted(products)


@pytest.mark.parametrize("z", [0.001, 0.02])
def test_product_structure_independent_of_progenitor_order(z):
    for i, j in combinations_with_replacement(range(15), 2):
        forward = _interact(i, j, z)
        reverse = _interact(j, i, z)
        np.testing.assert_allclose(forward, reverse, rtol=1.e-10, atol=1.e-10, err_msg=f"types {i}, {j}")


@pytest.mark.parametrize("total, core, exponent", [
    (0.08, 0.01, 0.1), (0.999475, 0.842634, 0.32), (15., 0.4, 0.28), (90., 37., 0.31),
])
def test_merger_mass_satisfies_normalized_binding_equation(total, core, exponent):
    solve = BinaryStar.solve_merging_mass
    assert solve(total, core, -0.01, exponent) == core
    assert solve(total, core, 1.7, exponent) == total
    assert solve(total, total, 0.5, exponent) == total
    previous = core
    for retained in (1.e-9, 1.e-5, 0.01, 0.3, 0.99, 1.):
        mass = solve(total, core, retained, exponent)
        assert previous < mass <= total
        ratio = (mass / total)**(1. + exponent) * (mass - core) / (total - core)
        assert ratio == pytest.approx(retained, rel=2.e-12, abs=2.e-14)
        previous = mass


@pytest.mark.parametrize("companion, ecc", [(1, 0.8), (6, 0.4), (10, 0.7), (11, 0.)])
def test_ce_survival_balances_binding_energy_of_both_envelopes(companion, ecc):
    a, b = _star(6), _star(companion)
    binary = BinaryStar(a, b, sep=150., ecc=ecc, max_evolution_steps=8)
    initial = a.mass * b.mass / (2. * binary.sep)
    binding = 0.
    for s in (a, b):
        if s.type == 6:
            s.cal_lambda()
            binding += s.mass * (s.mass - s.M_core) / (s.R_mt * s.lambda_bind)
    a.mdot_wind_loss = -1.e-7
    binary.jdot_tide = 1.
    binary.refresh()
    binary.CE_evolution(0)
    assert binary.data[0]["event"] == b"CE"
    assert binary.event == "CE" and binary.state == "detached"
    final = a.mass * b.mass / (2. * binary.sep)
    assert (final - initial) * binary_physics.ce_alpha == pytest.approx(binding, rel=1.e-10)
    assert binary.ecc**2 == pytest.approx(max(0., 1. - (1. - ecc**2) * final / initial))
    assert binary.jorb == pytest.approx(binary._set_jorb())
    assert a.mdot == binary.jdot == 0.
    for s in (a, b):
        assert s.spin == pytest.approx(binary.omega)
        assert s.jspin == pytest.approx(s.spin * s.moment_of_inertia())
        assert s.R_mt < s.R_rl * (1. - binary.ecc)


def test_eccentric_survivor_must_fit_at_periastron():
    a, b = _star(6), _star(1)
    binary = BinaryStar(a, b, sep=80., ecc=0.8, max_evolution_steps=8)
    core, _, binding = binary._ce_component(a)
    initial = a.mass * b.mass / (2. * binary.sep)
    final = initial + binding / binary_physics.ce_alpha
    sep = core * b.mass / (2. * final)
    ecc = binary._ce_eccentricity(binary.ecc, initial, final)
    rl = sep * binary.rl_ratio(b.mass / core)
    assert rl * (1. - ecc) < b.R < rl
    binary.CE_evolution(0)
    assert binary.state == "disrupted"
    assert list(binary.data["event"][:2]) == [b"CE", b"merge"]
    assert b.type == 15 and b.mass == 0.


@requires_python
@pytest.mark.parametrize("allow", [False, True])
def test_hg_survival_switch_applies_to_actual_giant(monkeypatch, allow):
    monkeypatch.setattr(binary_physics, "ce_alpha", 10.)
    monkeypatch.setattr(binary_physics, "ce_allow_hg_survival", allow)
    wd, giant = _star(11), _star(2)
    binary = BinaryStar(wd, giant, sep=25., max_evolution_steps=8)
    binary.CE_evolution(0)
    assert (binary.state == "detached") == allow
    if allow:
        assert wd.type == 11 and giant.type == 7
    else:
        assert wd.type == 15 and giant.type != 15


@pytest.mark.parametrize("reverse", [False, True])
def test_ms_helium_collision_uses_only_the_helium_star_as_core(reverse):
    ms, he = _star(1), _star(7)
    a, b = (he, ms) if reverse else (ms, he)
    binary = BinaryStar(a, b, sep=1., max_evolution_steps=8)
    binary.collision(0)
    assert (a.type, b.type) == (4, 15)
    assert a.mass == 3. and a.M_core == pytest.approx(1.)
    assert (a.age - a.tscls[2]) / a.tscls[3] == pytest.approx(0.3)
    assert a.data[1]["R"] == a.R_mt == a.R
    assert a.data[1]["Teff"] == pytest.approx(T_eff_sun * (a.L / a.R**2)**0.25)
    assert b.data[1]["Teff"] == b.data[1]["M_core"] == b.data[1]["mass"] == 0.


def test_ce_helium_age_uses_both_progenitors_before_stripping():
    a, b = _star(4), _star(7)
    core = a.M_core + b.mass
    progress = (a.age - a.tscls[2]) / (a.tscls[13] - a.tscls[2])
    expected = (progress * a.M_core + 0.3 * b.mass) / core
    binary = BinaryStar(a, b, sep=0.5, max_evolution_steps=8)
    binary.CE_evolution(0)
    assert a.type == 4 and a.M_core == pytest.approx(core)
    assert (a.age - a.tscls[2]) / a.tscls[3] == pytest.approx(expected)


@pytest.mark.parametrize("a_type, b_type, result, event", [
    (10, 10, 15, b"None"), (11, 10, 8, b"None"), (11, 11, 11, b"None"),
    (12, 11, 13, b"AIC"), (13, 11, 13, b"None"), (14, 13, 14, b"None"),
])
def test_compact_collision_product_and_event(a_type, b_type, result, event):
    a, b = _star(a_type), _star(b_type)
    binary = BinaryStar(a, b, sep=0.02, max_evolution_steps=8)
    binary.collision(0)
    assert (a.type, b.type) == (result, 15)
    assert a.data[1]["event"] == event
    if (a_type, b_type) == (11, 10):
        assert a.M_core == pytest.approx(0.7)
    if a.type == 11:
        assert a.mass0 == a.mass == 1.4


def test_wjl_lookup_follows_evolution_order_and_metallicity():
    table = np.array([[1., 0., 1.], [5., 0., 2.], [3., 0., 3.], [8., 0., 4.]])
    star = _star(3, 0.00055)
    assert star._wjl_lambda(table, 3.) == 1.
    assert star._wjl_lambda(table, 4.) == 3.
    assert star._wjl_lambda(table, 8.) == 4.
    star.R_mt = 1.e6
    star.cal_lambda_WJL2016()
    assert star.lambda_bind == pytest.approx((z00001[1, -1, 2] + z0001[1, -1, 2]) / 2)
    star.Z = 0.03
    star.cal_lambda_WJL2016()
    assert star.lambda_bind == z002[1, -1, 2]


@requires_python
@pytest.mark.parametrize("weight", [0., 0.3, 1.])
def test_xl_interpolates_internal_energy_and_metallicity(monkeypatch, weight):
    monkeypatch.setattr(stellar, "ce_internal_energy_fraction", weight)
    star = _star(2, 0.0105)
    star.mass0 = 4.5
    star.R_mt = 20.
    star.M_core = 1.
    values = []
    for z in (0.001, 0.02):
        full, gravity = lambda_XL2010(z, 1, 4, 20., 0.75)
        values.append(full * weight + gravity * (1. - weight))
    star.cal_lambda_XL2010()
    assert star.lambda_bind == pytest.approx(sum(values) / 2)


def test_hg_absorbing_ms_preserves_core_when_isolated_evolution_resumes():
    # In the old track the first isolated step changed the core from
    # 0.425 to 0.884 solar masses in one microyear.
    limits = dict(index=805442, max_evolution_time_myr=381., max_evolution_steps=2000)
    a = SingleStar(1, 0.02, 3., **limits)
    b = SingleStar(1, 0.02, 2.4, **limits)
    binary = BinaryStar(a, b, period=50., ecc=0.65, **limits)
    binary.evolve()
    rows = binary.data
    j, = np.flatnonzero(rows["event"] == b"merge")
    before, product, resumed = rows[j - 1:j + 2]
    assert before["event"] == b"CE" and (before["type1"], before["type2"]) == (2, 1)
    assert product["type1"] == resumed["type1"] == 2
    assert product["m1"] > before["m1"]
    assert product["mc1"] == pytest.approx(before["mc1"], abs=1.e-10)
    assert resumed["mc1"] == pytest.approx(product["mc1"], abs=1.e-10)
    assert a.data[j + 1]["R"] == pytest.approx(a.data[j]["R"], rel=1.e-8)
    assert rows[-1]["time"] == 381.


def test_ce_exposed_helium_giant_can_overflow_on_the_next_step():
    # The fitted radius of an exposed EAGB core can exceed its former
    # embedded radius. The surface temperature uses the Roche-limited radius.
    z = 0.007857118246394392
    limits = dict(index=131047, max_evolution_time_myr=140., max_evolution_steps=2000)
    a = SingleStar(1, z, 4.609540152333653, **limits)
    b = SingleStar(1, z, 1.7830875817241965, **limits)
    binary = BinaryStar(a, b, period=507.72586615802527, **limits)
    binary.evolve()
    rows = binary.data
    j = np.flatnonzero(rows["event"] == b"CE")[0]
    post = rows[j + 1]
    assert rows[j]["type1"] == 5 and post["type1"] in (8, 9)
    assert post["R1_div_RL1"] > 1.
    assert rows[j + 2]["event"] == b"RLOF begin"
    star = a.data[j + 1]
    radius = star["R"] / post["R1_div_RL1"]
    assert star["Teff"] == pytest.approx(T_eff_sun * (star["L"] / radius**2)**0.25)
    assert star["mdot"] == star["jdot"] == 0.
