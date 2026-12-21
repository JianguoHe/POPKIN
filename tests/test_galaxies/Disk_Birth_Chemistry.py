"""Imig mass-cap and age-rebinning helpers for the calibration diagnostics.

The historical Ratcliffe gradient targets below support the sensitivity scripts.
The adopted model and its runtime copula live in popkin.galaxies.MW.
"""

import numpy as np

from Imig_Disk_SFH import T_MAX, YOUNG_LOW_ALPHA_SFR, native_bin_fractions


# Age-window averages digitized from the black "distmass ages" curve in
# Fig. 5 of Ratcliffe et al. (2025), DOI: 10.1051/0004-6361/202452658.
# The authors linearly extrapolate beyond 9.6 Gyr using their 8.6--9.6 Gyr fit.
TARGET_GRADIENTS = {
    (0, 1): -0.074,
    (1, 3): -0.082,
    (3, 5): -0.091,
    (5, 7): -0.108,
    (7, 9): -0.132,
    (9, 11): -0.133,
    (11, 13): -0.122,
}
RHO_LIMIT = 0.995


def inner_disk_mass_factors(rows):
    """Approximate the Zasowski+ §II.3.2 cap using the published Imig profiles."""
    factors = np.ones(len(rows))
    selected = ((rows["AGE"] > 2) & np.isclose(rows["M_H"], 0.45)
                & np.isfinite(rows["LOG_STELLAR_MASS"]))
    radius = np.linspace(0, 30, 30_001)
    for i in np.flatnonzero(selected):
        row = rows[i]

        def surface_profile(r):
            grid = row["R_GRID"]
            midplane = np.exp(np.interp(r, grid, np.log(row["RADIAL_DENS_PROFILE"])))
            height = np.interp(r, grid, row["HZ_R_PROFILE"])
            return 2 * midplane * height * (-np.expm1(-5 / height))

        before = np.trapezoid(radius * surface_profile(radius), radius)
        after = np.trapezoid(radius * surface_profile(np.maximum(radius, 2.5)), radius)
        factors[i] = after / before
    return factors


def one_gyr_sfr(rows):
    """Report the adopted piecewise-constant 1 Gyr formation rates."""
    keep = np.isfinite(rows["LOG_STELLAR_MASS"])
    cap = inner_disk_mass_factors(rows)[keep]
    rows = rows[keep]
    mass = 10.0 ** rows["LOG_STELLAR_MASS"].astype(float)
    high = rows["ALPHA_M"] == "HIGH"
    low = rows["ALPHA_M"] == "LOW"
    edges = np.arange(T_MAX + 1)
    hi_rate = mass[high, None] * age_fractions(rows[high], edges) / 1e9
    lo_rate = mass[low, None] * age_fractions(rows[low], edges) / 1e9
    for lo in range(T_MAX):
        hi = lo + 1
        young = YOUNG_LOW_ALPHA_SFR if lo == 0 else 0
        yield (lo, hi, hi_rate[:, lo] @ cap[high], lo_rate[:, lo] @ cap[low] + young,
               hi_rate[:, lo].sum(), lo_rate[:, lo].sum() + young)


def age_fractions(rows, edges):
    return native_bin_fractions(rows["MIN_AGE"], rows["MAX_AGE"], edges)
