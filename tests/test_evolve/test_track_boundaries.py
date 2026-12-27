"""Cross-check stellar phase entry, the shared binary clock and labelled records."""

import numpy as np
import pytest

from popkin.constants import T_eff_sun, aco
from popkin.stars import BinaryStar, SingleStar
from popkin.tracks import evolution_reached_endpoint, process_binary_star_data, process_single_star_data


@pytest.mark.parametrize("stage, mass", [(2, 3.), (3, 3.), (4, 3.), (5, 3.), (6, 3.), (8, 1.), (9, 1.)])
def test_requested_evolved_phase_starts_at_elapsed_time_zero(stage, mass):
    star = SingleStar(stage, 0.02, mass, max_evolution_steps=2000)
    assert star.type == stage
    assert star.age > 0. and star.time == 0.
    assert star.R == star.R_mt > 0.
    assert star.Teff == pytest.approx(T_eff_sun * (star.L / star.R**2)**0.25)
    if stage == 9:
        # The previous representable time is still on the HeHG branch.
        lum = star.l_gb(star.GB[8], np.nextafter(star.age, 0.))
        assert star.r_he_hg(mass, lum, star.r_he_zams(), star.lums[2]) < star.r_he_gb(lum)
    star.evolve()
    row = star.data[0]
    assert row["type"] == stage and row["mass"] == mass and row["time"] == 0.
    assert evolution_reached_endpoint(star)


@pytest.mark.parametrize("stage, mass", [(3, 20.), (6, 50.), (9, 10.)])
def test_unavailable_initial_phase_is_reported(stage, mass):
    with pytest.raises(ValueError, match="absent"):
        SingleStar(stage, 0.02, mass, max_evolution_steps=8)


def test_disrupted_components_cool_all_the_way_to_last_row():
    a, b = [SingleStar(11, 0.02, mass, max_evolution_steps=20) for mass in (0.65, 0.5)]
    binary = BinaryStar(a, b, sep=100., max_evolution_time_myr=100., max_evolution_steps=20)
    binary.process_disrupted_system()
    binary.evolve()
    assert evolution_reached_endpoint(binary)
    for star in (a, b):
        rows = process_single_star_data(star)
        np.testing.assert_array_equal(rows["time"], binary.data["time"])
        assert rows[-1]["L"] < rows[-2]["L"]
        assert rows[-1]["L"] == pytest.approx(star._wd_luminosity(star.mass, 100., aco))
        assert rows[-1]["time"] == 100. and rows[-1]["type"] == "COWD"


def test_disrupted_mass_loss_uses_last_elapsed_interval():
    a = SingleStar(3, 0.02, 3., max_evolution_steps=40)
    b = SingleStar(13, 0.02, 1.4, max_evolution_steps=40)
    binary = BinaryStar(a, b, sep=100., max_evolution_time_myr=0.01, max_evolution_steps=40)
    binary.process_disrupted_system()
    binary.evolve()
    before, after = a.data[-2:]
    assert before["mdot"] < 0. and after["time"] == 0.01
    dt = (after["time"] - before["time"]) * 1.e6
    assert after["mass"] == pytest.approx(before["mass"] + dt * before["mdot"], abs=1.e-13)
    assert binary.totalmass == a.mass + b.mass
    assert binary.data[-1]["m1"] == after["mass"]


def test_terminal_disruption_keeps_one_event_and_the_companion_velocity():
    a = SingleStar(11, 0.02, 1.4, max_evolution_steps=8)
    b = SingleStar(1, 0.02, 1., max_evolution_steps=8)
    binary = BinaryStar(a, b, sep=100., max_evolution_time_myr=0.125, max_evolution_steps=8)
    binary.time = a.time = b.time = 125000.
    a._type_ia()
    binary.check_SN()
    binary.evolve()
    assert len(binary.data) == 1
    row = process_binary_star_data(binary, a, b)[0]
    assert row["event"] == "disrupt" and not row["bound"]
    assert row["time"] == 0.125 and np.isfinite(row["v2_offset_y"])
    assert process_single_star_data(a)[0]["event"] == "Ia"


def test_disrupted_final_update_can_trigger_an_event():
    a = SingleStar(12, 0.02, 1.37, max_evolution_steps=8)
    b = SingleStar(1, 0.02, 1., max_evolution_steps=8)
    binary = BinaryStar(a, b, sep=100., max_evolution_time_myr=0.1, max_evolution_steps=8)
    binary.process_disrupted_system()
    binary.time = a.time = b.time = 1.e5
    a.dt, a.mdot_wind_acc = 1.e4, 1.1e-6
    binary.evolve()
    row = process_binary_star_data(binary, a, b)[-1]
    assert row["type1"] == "NS" and process_single_star_data(a)[-1]["event"] == "AIC"
    for axis in "xyz":
        assert np.isfinite(row["v1_offset_" + axis])
        assert row["v1_offset_" + axis] == row["v1_kick_" + axis]


def test_step_budget_applies_to_all_three_records_even_when_components_were_larger():
    a, b = [SingleStar(1, 0.02, mass, max_evolution_steps=16) for mass in (2., 1.)]
    binary = BinaryStar(a, b, sep=100., max_evolution_time_myr=1.e-9, max_evolution_steps=1)
    binary.evolve()
    assert not evolution_reached_endpoint(binary)
    assert len(a.data) == len(b.data) == len(binary.data) == 1
    row = process_binary_star_data(binary, a, b)[0]
    assert row["time"] == 0. and row["event"] == "" and row["bound"]


def test_nonpositive_extrapolated_radius_is_rejected_at_merger():
    a, b = [SingleStar(1, 0.0001, mass, max_evolution_steps=16) for mass in (150., 120.)]
    binary = BinaryStar(a, b, period=1., max_evolution_steps=16)
    with pytest.raises(ValueError, match="terminal main-sequence radius"):
        binary.evolve()
    assert binary.step == 1 and binary.data[0]["event"] == b"merge"
