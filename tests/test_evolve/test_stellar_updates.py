"""Regression tests for the per-step calculations and saved track labels."""

import numpy as np
import pytest

from popkin.stars import BinaryStar, SingleStar


@pytest.mark.parametrize("stage, mass_change, accepted_mass", [
    (1, -0.4, 4.6),  # Main sequence
    (2, 0.15, 5.15),  # Hertzsprung gap, accepted mass update
    (2, -0.4, 5.0),  # Smaller trial core requires restoring the previous mass
    (7, -0.4, 4.6),  # Helium main sequence
])
def test_update_uses_fits_for_the_accepted_mass(stage, mass_change, accepted_mass):
    star = SingleStar(7 if stage == 7 else 1, 0.02, 5.0, max_evolution_steps=4)
    if stage == 2:
        star.age = star.tm + 0.4 * (star.tscls[1] - star.tm)
        star.StellarProp()
    assert star.type == stage
    star.dt = 1e4
    star.mdot_mt = mass_change / star.dt
    star.update()

    assert star.mass == pytest.approx(5.0 + mass_change)
    assert star.mass0 == pytest.approx(accepted_mass)
    assert star.type == stage
    # A fresh calculation at the final mass must reproduce every stored fit.
    fits = star.tm, star.tn, star.tscls.copy(), star.lums.copy(), star.GB.copy()
    star.StellarCal()
    for actual, expected in zip((star.tm, star.tn, star.tscls, star.lums, star.GB), fits, strict=True):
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
