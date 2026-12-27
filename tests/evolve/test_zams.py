"""Tout et al. (1996) ZAMS fits in solar units."""

import numpy as np
import pytest

from popkin.stars import SingleStar


# Independent evaluation using the SSE zdata.h XZ coefficients, summing
# powers of log10(Z/0.02) and using the fractional mass powers directly.
# These are raw fits, before the low-mass radius floor in StellarProp_H_star.
@pytest.mark.parametrize("z, mass, luminosity, radius", [
    (0.0001, 0.1, 0.00150963069404877, 0.108632528830105),
    (0.0001, 100.0, 1241233.69615471, 9.23828651334553),
    (0.001, 5.0, 654.498293379814, 1.9095413377788),
    (0.004, 0.8, 0.404210708652298, 0.741200682394106),
    (0.01, 1.25, 2.62642952847653, 1.20062928072092),
    (0.02, 1.0, 0.697716569145152, 0.888249450297512),
    (0.02, 50.0, 358397.536989095, 10.782755709461),
    (0.03, 10.0, 5700.02806128439, 4.19681480147324),
    (0.03, 100.0, 1300406.91393497, 18.8045137145273),
])
def test_tout_zams(z, mass, luminosity, radius):
    star = SingleStar(1, z, mass, max_evolution_steps=2)
    np.testing.assert_allclose([star.l_zams(), star.r_zams()], [luminosity, radius], rtol=1e-13)
    assert star.lums[1] == star.l_zams()


def test_zams_uses_effective_mass_and_accepts_a_trial_mass():
    star = SingleStar(1, 0.02, 3., max_evolution_steps=2)
    star.mass0 = 1.
    star.mass = 0.75
    assert star.l_zams() == star.l_zams(1.)
    assert star.r_zams() == star.r_zams(1.)
    # The integer input would overflow if m**19 used fixed-width integers.
    np.testing.assert_allclose([star.l_zams(50), star.r_zams(50)],
                               [358397.536989095, 10.782755709461], rtol=1e-13)
    assert (star.mass_zams, star.mass0, star.mass) == (3., 1., 0.75)
