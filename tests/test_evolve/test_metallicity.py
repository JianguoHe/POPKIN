"""SSE metallicity tables, per-star coefficients and branch transitions."""

import numpy as np
import pytest

from popkin.stars import SingleStar
from popkin.stars.metallicity.zdata import XZ, XT, XL, XR, XG, XH


def test_sse_tables_are_one_based_and_read_only():
    for table, size in zip((XZ, XT, XL, XR, XG, XH), (76, 31, 72, 119, 112, 99), strict=True):
        assert table.shape == (size + 1,)
        assert table[0] == 0.
        assert not table.flags.writeable


@pytest.mark.parametrize("z", [0.0001, 0.0009, 0.001, 0.002, 0.004, 0.01, 0.02, 0.03])
def test_coefficients_depend_only_on_metallicity(z):
    primary = SingleStar(1, z, 8., max_evolution_steps=2)
    secondary = SingleStar(1, z, 1., max_evolution_steps=2)
    for name in ("zpars", "msp", "gbp"):
        a, b = getattr(primary, name), getattr(secondary, name)
        assert not np.shares_memory(a, b)
        np.testing.assert_array_equal(a, b)
    assert primary.zpars[11] + primary.zpars[12] + z == pytest.approx(1.)
    assert primary.msp[97] == (20 if z <= 0.0009 else 10)
    assert primary.gbp[63] == 0.4805428


# Track values from the pre-refactor POPKIN implementation (fc9c3e0).
@pytest.mark.parametrize("z, t_ms, l_bgb, l_hei, l_bagb", [
    (0.0001, 87.77216347613933, 2871.873619375666, 2871.873619375666, 4369.3716592136825),
    (0.001, 91.46356623754934, 1805.464623411334, 2916.873520737537, 4506.130074102089),
    (0.02, 104.01615727071818, 860.660781425838, 3130.8338382230268, 2076.176150407792),
    (0.03, 105.17146480982373, 766.1558214988468, 3177.805528564961, 1879.9942288301008),
])
def test_reference_track_is_replaced_by_stars_own_track(z, t_ms, l_bgb, l_hei, l_bagb):
    star = SingleStar(1, z, 5., max_evolution_steps=2)
    assert (star.type, star.mass0, star.mass) == (1, 5., 5.)
    np.testing.assert_allclose([star.t_ms, star.lums[3], star.lums[4], star.lums[7]],
                               [t_ms, l_bgb, l_hei, l_bagb], rtol=1e-13)
    # The reference track at M_HeF sets the core masses shared by all stars at Z.
    ref = SingleStar(1, z, star.zpars[2], max_evolution_steps=2)
    np.testing.assert_allclose(star.zpars[9:11], ref.GB[9:11], rtol=1e-13)
