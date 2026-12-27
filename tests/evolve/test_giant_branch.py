"""Hydrogen-rich phase boundaries and the outcome of losing the envelope."""

import numpy as np
import pytest

from popkin.stars import BinaryStar, SingleStar


def _star(mass, z=0.02):
    return SingleStar(1, z, mass, max_evolution_steps=4)


@pytest.mark.parametrize("mass", [1., 3., 5.])
def test_hg_and_first_giant_branch_endpoints(mass):
    star = _star(mass)
    t_bgb, t_hei = star.tscls[1:3]
    mc_bgb, mc_hei = star.GB[9:11]
    star.age = (star.t_ms + t_bgb) / 2
    star.StellarProp_H_star()
    assert star.type == 2
    assert star.M_core == pytest.approx(0.5 * (1 + star.mc_tms_ratio()) * mc_bgb)
    assert star.L == pytest.approx(np.sqrt(star.l_tms() * star.l_bgb()))
    assert star.R == pytest.approx(np.sqrt(star.r_tms() * star.r_gb(mass, star.l_bgb())))

    star.age = t_bgb
    star.StellarProp_H_star()
    assert star.type == 3
    assert star.M_core == pytest.approx(mc_bgb)
    assert star.L == pytest.approx(star.l_bgb())
    assert star.R == pytest.approx(star.r_gb(mass, star.L))

    star.age = (t_bgb + t_hei) / 2
    star.StellarProp_H_star()
    if mass <= star.zpars[2]:
        assert star.M_core == pytest.approx(star.lum_to_mc_gb(star.L))
    else:
        assert star.M_core == pytest.approx(0.5 * (mc_bgb + mc_hei))

    star.age = t_hei
    star.StellarProp_H_star()
    assert star.type == 4
    assert star.M_core == pytest.approx(mc_hei)


@pytest.mark.parametrize("mass, z", [(5., 0.0001), (15., 0.02)])
def test_massive_star_skips_first_giant_branch(mass, z):
    star = _star(mass, z)
    assert mass > star.zpars[3]
    assert star.tscls[1] == star.tscls[2]
    star.age = (star.t_ms + star.tscls[1]) / 2
    star.StellarProp_H_star()
    assert star.type == 2 and np.isfinite(star.R)
    star.age = star.tscls[2]
    star.StellarProp_H_star()
    assert star.type == 4
    assert star.M_core == pytest.approx(star.GB[10])


@pytest.mark.parametrize("mass, change, accepted", [
    (5., -0.025, True), (5., -0.4, False), (5., 0.1, True), (20., -0.1, True),
])
def test_hg_mass_change_preserves_progress_and_existing_core(mass, change, accepted):
    star = _star(mass)
    star.age = (star.t_ms + star.tscls[1]) / 2
    star.StellarProp()
    old_age, old_core = star.age, star.M_core
    trial = _star(mass + change)
    assert bool(trial.GB[9] >= old_core) is accepted

    star.dt = 1.e3
    star.mdot_mt = change / star.dt
    star.update()

    assert star.type == 2 and star.mass_zams == mass
    assert star.mass == pytest.approx(mass + change)
    assert star.mass0 == pytest.approx(mass + change if accepted else mass)
    assert star.age == pytest.approx((trial.t_ms + trial.tscls[1]) / 2 if accepted else old_age)
    fit = 0.5 * (1 + star.mc_tms_ratio()) * star.GB[9]
    assert star.M_core == pytest.approx(max(old_core, fit))


@pytest.mark.parametrize("z", [0.0001, 0.02])
def test_gb_core_luminosity_relation_and_inverse(z):
    m_hef = _star(1., z).zpars[2]
    for mass, p, q in [(m_hef, 6., 3.), ((m_hef + 2.5) / 2, 5.5, 2.5), (2.5, 5., 2.)]:
        star = _star(mass, z)
        b, d, p_fit, q_fit, mc_break = star.GB[3:8]
        assert (p_fit, q_fit) == pytest.approx((p, q))
        assert b * mc_break**q == pytest.approx(d * mc_break**p)
        assert star.lums[6] == pytest.approx(d * mc_break**p)
        for mc in (0.8 * mc_break, mc_break, 1.2 * mc_break):
            lum = star.mc_to_lum_gb(mc, star.GB)
            assert lum == pytest.approx(min(b * mc**q, d * mc**p))
            assert star.lum_to_mc_gb(lum) == pytest.approx(mc)


@pytest.mark.parametrize("stage", [2, 3])
@pytest.mark.parametrize("mass, stripped_mass, expected", [(1., 0.1, 10), (5., 0.75, 7), (5., 0.25, 10)])
def test_envelope_loss_before_helium_ignition(stage, mass, stripped_mass, expected):
    star = _star(mass)
    t_bgb, t_hei = star.tscls[1:3]
    star.age = (star.t_ms + t_bgb) / 2 if stage == 2 else (t_bgb + t_hei) / 2
    star.mass = stripped_mass
    star.StellarProp()
    assert star.type == expected
    assert star.age == 0. and star.mass == stripped_mass
    assert star.mass_zams == mass
    assert star.t_hook == 0.
    assert star.R > 0. and star.L > 0.


def _assert_stripped_limit(star, stage, expected):
    core = star.M_core
    star.mass = core + 1.e-7
    star.StellarProp()
    assert star.type == stage and star.M_core == core
    if star.mass0 > star.zpars[2]:
        assert star.R_core == pytest.approx(min(star.r_he_zams(core), star.R))
    thin = star.L, star.R

    star.mass = core
    star.StellarProp()
    assert star.type == expected and star.age == 0.
    np.testing.assert_allclose(thin, [star.L, star.R], rtol=1.e-9)


@pytest.mark.parametrize("stage", [2, 3])
@pytest.mark.parametrize("mass, z, expected", [
    (1., 0.02, 10), (2., 0.02, 10), (2.1, 0.0001, 10), (3., 0.02, 7),
])
def test_thin_envelope_approaches_stripped_star(stage, mass, z, expected):
    star = _star(mass, z)
    t_bgb, t_hei = star.tscls[1:3]
    star.age = (star.t_ms + t_bgb) / 2 if stage == 2 else (t_bgb + t_hei) / 2
    star.StellarProp()
    _assert_stripped_limit(star, stage, expected)


@pytest.mark.parametrize("offset, expected", [(-1.e-8, 10), (0., 10), (1.e-8, 7)])
def test_stripping_at_minimum_helium_star_mass(offset, expected):
    star = _star(2.5)
    star.age = star.t_ms
    # Retain a pre-existing HG core just below, at or above the cutoff.
    star.M_core = star.zpars[10] + offset
    _assert_stripped_limit(star, 2, expected)


def test_hg_core_does_not_shrink_on_a_new_track():
    star = _star(3.)
    star.age = star.t_ms
    star.M_core = star.GB[9]
    star.StellarProp_H_star()
    assert star.type == 2 and star.M_core == star.GB[9]


def test_helium_flash_uses_current_mass_and_preserves_birth_mass():
    star = _star(1.)
    star.type = 3
    star.mass = 0.85
    star.age = star.tscls[2]
    star.StellarProp_H_star()
    assert star.type == 4
    assert star.mass0 == star.mass == 0.85
    assert star.mass_zams == 1.
    assert star.age == star.tscls[2] == _star(0.85).tscls[2]


@pytest.mark.parametrize("z, mass0", [(0.001, 15.), (0.004, 20.), (0.02, 15.)])
def test_gb_merger_above_giant_branch_limit_keeps_core_at_helium_ignition(z, mass0):
    star = _star(10., z)
    binary = BinaryStar(star, _star(1., z), period=100., max_evolution_steps=4)
    core = _star(mass0, z).GB[10]
    star.type = 3
    star.M_core = core
    binary.set_new_star(0)
    assert star.type == 4 and star.age == star.tscls[2]
    assert star.mass0 == pytest.approx(mass0, rel=1.e-12)
    star.StellarProp()
    assert star.M_core == pytest.approx(core, rel=1.e-12)


@pytest.mark.parametrize("fraction", [0., 0.4, 1.])
def test_helium_burning_mass_inverse_includes_endpoints(fraction):
    star = _star(3.)
    core = (1 - fraction) * _star(5.).GB[10] + fraction * star.mc_bagb(5.)
    star.type = 4
    star.solve_initial_mass_CHeB(core, fraction)
    assert star.type == 4
    assert star.mass0 == pytest.approx(5., rel=1.e-12)


def test_core_too_small_for_helium_ignition_returns_to_gb():
    star = _star(3.)
    star.type = 4
    with np.errstate(invalid="raise"):
        star.solve_initial_mass_CHeB(0.15, 0.)
    assert star.type == 3 and star.mass0 == star.zpars[2]


@pytest.mark.parametrize("mass", [1., 3., 5.])
def test_agb_phase_boundaries(mass):
    star = _star(mass)
    star.age = star.tscls[2] + star.tscls[3]
    star.StellarProp_H_star()
    assert star.type == 5
    assert star.M_core == pytest.approx(star.mc_bagb(mass))
    assert star.M_co_core <= star.M_core
    star.age = star.tscls[13]
    star.StellarProp_H_star()
    assert star.type == 6
    assert star.M_core == star.M_co_core
    assert star.R > 0. and star.L > 0.


@pytest.mark.parametrize("mass, z", [(1., 0.0001), (2., 0.004), (5., 0.02)])
def test_giant_branch_derivatives(mass, z):
    star = _star(mass, z)
    lum = star.l_bgb()
    dm, dl = mass * 1e-5, lum * 1e-5
    dl_dm = (star.l_bgb(mass + dm) - star.l_bgb(mass - dm)) / (2 * dm)
    dr_dl = (star.r_gb(mass, lum + dl) - star.r_gb(mass, lum - dl)) / (2 * dl)
    np.testing.assert_allclose([star.dl_bgb_dm(), star.dr_gb_dl(mass, lum)], [dl_dm, dr_dl], rtol=1e-7)
