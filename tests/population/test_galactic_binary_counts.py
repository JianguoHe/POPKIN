"""Present-day Galactic counts distinguish disruption from complete destruction."""

from queue import SimpleQueue

import numpy as np
import pytest

from popkin import POPBINConfig
from popkin.drivers._environment import BirthSamples
from popkin.drivers._galactic_births import GalacticBirths
from popkin.drivers._population import PopulationBatch
from popkin.drivers.popbin import popbin_main
from popkin.galaxies.MW.birth_sampling import BIRTH_COORDINATE_COLUMNS, PopulationBirthWindow


def _catalogue(age, mass2, target, *, mass1=150., period=1.e6, z=0.0001):
    window = PopulationBirthWindow("low_alpha_disk", age, age + 1., 1., ((age, age + 1., 1.),))
    records = np.zeros(1, dtype=[("window", "u2"), ("Z", "f8")] +
                       [(name, "f8") for name in BIRTH_COORDINATE_COLUMNS])
    records["Z"] = z
    births = BirthSamples(galactic=GalacticBirths(records, (window,), 100.))
    queue = SimpleQueue()
    config = POPBINConfig(jit_enabled=False, simplify_output=False, output_columns={
        "binary": ["type1", "type2", "time", "event", "state", "bound", "dt"], "star1": ["event"],
    })
    batch = PopulationBatch(config, np.array([[mass1, mass2, period, 0., 0.02]]), births, None,
                            (("target", target),), {"target": [queue]})
    result = popbin_main(batch, 0)
    assert result.failure is None
    return None if queue.empty() else queue.get_nowait()


def test_complete_destruction_has_no_later_count():
    rows = _catalogue(0., 150., {})
    gone = (rows["type1"] == "massless") & (rows["type2"] == "massless")
    assert gone.any() and rows["num"][~gone].sum() > 0.
    assert not rows["rate"][gone].any() and not rows["num"][gone].any()
    assert _catalogue(3., 150., {}) is None


@pytest.mark.parametrize("events", [{"star1": ["PISN"]}, {"binary": ["disrupt"]}])
def test_explicit_event_survives_with_zero_present_day_weight(events):
    rows = _catalogue(3., 150., {"events": events})
    assert np.count_nonzero(rows["star1_event"] == "PISN") == 1
    assert not rows["num"].any() and not rows["rate"].any()


def test_one_survivor_keeps_the_system_weight():
    rows = _catalogue(3., 0.5, {"star1": "type == 'MS'", "star2": "type == 'massless'"})
    assert rows["num"].sum() == pytest.approx(2.)
    np.testing.assert_allclose(rows["num"], rows["rate"] * rows["dt"] * 1.e6)


def test_disrupted_pair_can_supply_two_isolated_neutron_stars():
    rows = _catalogue(3., 10.5829472926404, {"binary": "~bound", "star1": "type == 'NS'"},
                      mass1=27.62217762865705, period=2246.4962480987188, z=0.01311026200283954)
    active = rows[rows["num"] > 0.]
    assert len(active) and not active["bound"].any()
    assert (active["state"] == "disrupted").all()
    assert active["num"].sum() == pytest.approx(2.)
    isolated_ns = sum(active["num"][active[name] == "NS"].sum() for name in ("type1", "type2"))
    assert isolated_ns == pytest.approx(4.)
