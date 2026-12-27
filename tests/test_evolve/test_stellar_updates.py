"""Regression tests for the per-step calculations and saved track labels."""

import numpy as np
import pytest

from popkin.stars import BinaryStar, SingleStar


@pytest.mark.parametrize("stage, z, mass", [
    (-1, 0.02, 1.), (16, 0.02, 1.), (1, 0., 1.), (1, 1., 1.),
    (1, np.nan, 1.), (1, 0.02, 0.), (7, 0.02, -1.), (1, 0.02, np.inf),
])
def test_invalid_direct_inputs_are_rejected_before_evaluating_fits(stage, z, mass):
    with pytest.raises(ValueError):
        SingleStar(stage, z, mass, max_evolution_steps=2)


@pytest.mark.parametrize("mass, z", [(1., 0.02), (3., 0.004), (5., 0.0001), (20., 0.03)])
def test_continuous_phase_boundaries_at_fixed_mass(mass, z):
    star = SingleStar(1, z, mass, max_evolution_steps=2)
    bgb, ignition, duration = star.tscls[1:4]
    boundaries = [ignition, ignition + duration]
    if bgb < ignition:
        boundaries.insert(0, bgb)
    for age in boundaries:
        star.age = np.nextafter(age, 0.)
        star.StellarProp()
        before = star.L, star.R, star.M_core
        stage = star.type
        star.age = age
        star.StellarProp()
        assert star.type != stage
        if age == ignition and mass <= star.zpars[2]:
            # Advance through the flash so the CHeB age is reset before the BAGB.
            assert star.type == 4 and star.age == star.tscls[2]
            assert star.M_core == pytest.approx(before[2])
            continue
        np.testing.assert_allclose([star.L, star.R, star.M_core], before, rtol=1.e-9)


def test_explosion_has_one_event_row_and_the_clock_hits_each_window():
    star = SingleStar(1, 0.02, 12., max_evolution_time_myr=2456.75)
    star.evolve()
    rows = star.data
    assert rows["time"][-1] == 2456.75
    for boundary in (1000., 2000.):
        assert np.count_nonzero(rows["time"] == boundary) == 1
    event, = np.flatnonzero(rows["event"] == b"CCSN")
    dt = np.diff(rows["time"])
    np.testing.assert_array_equal(np.flatnonzero(dt <= 0.), [event])
    assert dt[event] == 0.
    for name in ("v_kick_x", "v_kick_y", "v_kick_z"):
        assert np.isfinite(rows[name][event])
        assert np.isnan(rows[name][event + 1:]).all()


@pytest.mark.parametrize("stage, mass_change, accepted_mass", [
    (1, -0.4, 4.6),  # Main sequence
    (2, 0.15, 5.15),  # Hertzsprung gap, accepted mass update
    (2, -0.4, 5.0),  # Smaller trial core requires restoring the previous mass
    (7, -0.4, 4.6),  # Helium main sequence
])
def test_update_uses_fits_for_the_accepted_mass(stage, mass_change, accepted_mass):
    star = SingleStar(7 if stage == 7 else 1, 0.02, 5.0, max_evolution_steps=4)
    if stage == 2:
        star.age = star.t_ms + 0.4 * (star.tscls[1] - star.t_ms)
        star.StellarProp()
    assert star.type == stage
    star.dt = 1e4
    star.mdot_mt = mass_change / star.dt
    star.update()

    assert star.mass == pytest.approx(5.0 + mass_change)
    assert star.mass0 == pytest.approx(accepted_mass)
    assert star.type == stage
    # A fresh calculation at the final mass must reproduce every stored fit.
    fits = star.t_ms, star.tn, star.tscls.copy(), star.lums.copy(), star.GB.copy()
    star.StellarCal()
    for actual, expected in zip((star.t_ms, star.tn, star.tscls, star.lums, star.GB), fits, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("mass0", [1., 3., 15.])
def test_cheb_mass_loss_updates_nuclear_time_at_fixed_track_mass(mass0):
    star = SingleStar(1, 0.02, mass0, max_evolution_steps=4)
    t_hei, t_he = star.tscls[2:4]
    star.age = t_hei + 0.25 * t_he
    star.StellarProp()
    mc_start, mc_end = star.GB[10:12]
    star.mass = (mc_start + mc_end) / 2
    star.update()
    assert star.mass0 == mass0 and star.type == 4
    assert star.tn == pytest.approx(t_hei + 0.5 * t_he)
    tn = star.tn
    star.StellarCal()
    assert star.tn == tn


@pytest.mark.parametrize("other_type", [7, 10])
def test_return_to_hydrogen_track_rebuilds_overwritten_fits(other_type):
    star = SingleStar(1, 0.02, 3., max_evolution_steps=4)
    fits = star.t_ms, star.t_hook, star.tn, star.lums.copy(), star.tscls.copy(), star.GB.copy()
    star.type = other_type
    star.StellarCal()
    star.type = 1
    star.update()
    for actual, expected in zip((star.t_ms, star.t_hook, star.tn, star.lums, star.tscls, star.GB), fits, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_track_labels_are_preserved():
    star = SingleStar(1, 0.02, 2.0, max_evolution_steps=4)
    other = SingleStar(1, 0.02, 1.0, max_evolution_steps=4)
    binary = BinaryStar(star, other, period=100.0, max_evolution_steps=4)
    for event in ("None", "AIC", "ECSN", "CCSN", "PPISN", "PISN", "Ia"):
        star.event = event
        assert star.event_map() == event.encode()
    for event in ("None", "CE", "RLOF begin", "RLOF end", "merge", "disrupt"):
        binary.event = event
        assert binary.event_map() == event.encode()
    for state in ("detached", "semidetached", "contact", "disrupted"):
        binary.state = state
        assert binary.state_map() == state.encode()


@pytest.mark.parametrize("ratio, expected_cases", [(1.0, (1, 0)), (1.1, (0, 1))])
def test_overflow_selects_the_deeper_donor_and_prefers_star1_on_ties(ratio, expected_cases):
    primary = SingleStar(1, 0.02, 2.0, max_evolution_steps=4)
    secondary = SingleStar(1, 0.02, 1.0, max_evolution_steps=4)
    binary = BinaryStar(primary, secondary, period=100.0, max_evolution_steps=4)
    primary.R_mt = primary.R_rl
    secondary.R_mt = ratio * secondary.R_rl
    binary.check_overfill()
    assert (primary.first_mt_case, secondary.first_mt_case) == expected_cases
    assert binary.data[0]["event"] == b"merge"
