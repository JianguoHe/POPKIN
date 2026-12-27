"""Evaluate the one-based SSE coefficient tables at a star's metallicity.

The fits use zeta = log10(Z / 0.02). The reference abundance 0.02 belongs
to the fit itself, even when other stellar prescriptions use a different Z.
"""

import numpy as np

from popkin.runtime.jit import conditional_njit

from .zdata import XZ, XT, XL, XR, XG, XH


@conditional_njit
def zcnsts_set(star):
    """Initialize zpars, msp and gbp once, before computing the star's own track."""
    z = star.Z
    zeta = np.log10(z / 0.02)
    log_z = np.log10(z)
    zpars = star.zpars

    # Critical masses in M_sun (Hurley et al. 2000, equations 1–3).
    # M_hook marks the onset of a main-sequence hook. M_HeF separates
    # degenerate and non-degenerate He ignition. Above M_FGB, helium
    # ignites in the Hertzsprung gap.
    zpars[1] = 1.0185 + zeta * (0.16015 + zeta * 0.0892)  # M_hook
    zpars[2] = 1.995 + zeta * (0.25 + zeta * 0.087)       # M_HeF
    zpars[3] = 13.048 * (z / 0.02)**0.06 / (1 + 0.0012 * (0.02 / z)**1.27)  # M_FGB
    m_hef, m_fgb = zpars[2], zpars[3]

    # Original SSE carbon-ignition thresholds.
    zpars[4] = max(6.11044 + 1.02167 * zeta, 5)  # M_up
    zpars[5] = zpars[4] + 1.8                    # M_ec

    # Low-mass giant-branch log D and radius exponent.
    zpars[6] = 5.37 + zeta * 0.135
    zpars[7] = 0.3040581 + zeta * (0.08049509 + zeta * (0.08967485 + zeta * (0.08780198 + zeta * 0.02219170)))

    # Minimum t_MS / t_BGB (Hurley et al. 2000, eq. 6, also used by COMPAS).
    zpars[8] = max(0.95, min(0.95 - 0.03 * (zeta + 0.30103), 0.99))

    _set_zams(star.msp, zeta)
    _set_main_sequence(star, zeta, log_z)
    _set_giant_branch(star.gbp, z, zeta, log_z, m_hef)
    _set_helium_burning(star.gbp, z, zeta, m_hef, m_fgb)
    _set_transition_values(star, m_hef, m_fgb)

    zpars[11] = 0.76 - 3 * z   # Hydrogen mass fraction
    zpars[12] = 0.24 + 2 * z   # Helium mass fraction
    zpars[14] = z**0.4         # White-dwarf cooling factor


@conditional_njit
def _poly(table, first, last, x):
    """Evaluate one row of zdata.h by Horner's rule, including both endpoints."""
    value = table[last]
    for i in range(last - 1, first - 1, -1):
        value = table[i] + x * value
    return value


@conditional_njit
def _set_zams(msp, zeta):
    """Tout et al. (1996) luminosity (1–7) and radius (8–16) coefficients."""
    # Five terms per row except for the constant radius denominator at XZ[61].
    for i in range(1, 13):
        msp[i] = _poly(XZ, 5 * i - 4, 5 * i, zeta)
    msp[13] = XZ[61]
    msp[14] = _poly(XZ, 62, 66, zeta)
    msp[15] = _poly(XZ, 67, 71, zeta)
    msp[16] = _poly(XZ, 72, 76, zeta)


@conditional_njit
def _set_main_sequence(star, zeta, log_z):
    """Lifetimes, luminosities and radii through the end of the main sequence."""
    msp = star.msp
    z = star.Z
    dzeta_dz = 1 / (z * np.log(10))

    # Time to the base of the giant branch (BGB)
    msp[17] = _poly(XT, 1, 4, zeta)
    msp[18] = _poly(XT, 5, 8, zeta)
    msp[19] = _poly(XT, 9, 12, zeta)
    msp[20] = _poly(XT, 13, 16, zeta)
    msp[21] = XT[17]

    # Derivative of the BGB lifetime with respect to Z
    msp[117] = dzeta_dz * (XT[2] + zeta * (2 * XT[3] + 3 * zeta * XT[4]))
    msp[118] = dzeta_dz * (XT[6] + zeta * (2 * XT[7] + 3 * zeta * XT[8]))
    msp[119] = dzeta_dz * (XT[10] + zeta * (2 * XT[11] + 3 * zeta * XT[12]))
    msp[120] = dzeta_dz * (XT[14] + zeta * (2 * XT[15] + 3 * zeta * XT[16]))

    # t_hook / t_BGB
    msp[22] = _poly(XT, 18, 21, zeta)
    msp[23] = XT[22]
    msp[24] = _poly(XT, 23, 26, zeta)
    msp[25] = _poly(XT, 27, 30, zeta)
    msp[26] = XT[31]

    # Terminal main-sequence luminosity
    msp[27] = _poly(XL, 1, 5, zeta)
    msp[28] = _poly(XL, 6, 10, zeta)
    msp[29] = _poly(XL, 11, 14, zeta)
    msp[30] = _poly(XL, 15, 19, zeta)
    msp[27] = msp[27] * msp[30]
    msp[28] = msp[28] * msp[30]
    msp[31] = _poly(XL, 20, 23, zeta)
    msp[32] = _poly(XL, 24, 27, zeta)

    # Lalpha
    m1 = 2
    msp[33] = _poly(XL, 28, 31, zeta)
    msp[34] = _poly(XL, 32, 35, zeta)
    msp[35] = _poly(XL, 36, 39, zeta)
    msp[36] = _poly(XL, 40, 43, zeta)
    msp[37] = max(0.9, 1.1064 + zeta * (0.415 + 0.18 * zeta))
    msp[38] = max(1, 1.19 + zeta * (0.377 + 0.176 * zeta))
    if z > 0.01:
        msp[37] = min(msp[37], 1)
        msp[38] = min(msp[38], 1.1)
    msp[39] = max(0.145, 0.0977 - zeta * (0.231 + 0.0753 * zeta))
    msp[40] = min(0.24 + zeta * (0.18 + 0.595 * zeta), 0.306 + 0.053 * zeta)
    msp[41] = min(0.33 + zeta * (0.132 + 0.218 * zeta), 0.3625 + 0.062 * zeta)
    msp[42] = (msp[33] + msp[34] * m1 ** msp[36]) / (m1 ** 0.4 + msp[35] * m1 ** 1.9)

    # Lbeta
    msp[43] = _poly(XL, 44, 48, zeta)
    msp[44] = _poly(XL, 49, 53, zeta)
    msp[45] = _poly(XL, 54, 56, zeta)
    msp[46] = min(1.4, 1.5135 + 0.3769 * zeta)
    msp[46] = max(0.6355 - 0.4192 * zeta, max(1.25, msp[46]))

    # Lhook
    msp[47] = _poly(XL, 57, 60, zeta)
    msp[48] = _poly(XL, 61, 64, zeta)
    msp[49] = _poly(XL, 65, 68, zeta)
    msp[50] = _poly(XL, 69, 72, zeta)
    msp[51] = msp[46]

    # Terminal main-sequence radius
    msp[52] = _poly(XR, 1, 5, zeta)
    msp[53] = _poly(XR, 6, 10, zeta)
    msp[54] = _poly(XR, 11, 15, zeta)
    msp[55] = _poly(XR, 16, 19, zeta)
    msp[56] = _poly(XR, 20, 23, zeta)
    msp[52] = msp[52] * msp[54]
    msp[53] = msp[53] * msp[54]
    msp[57] = XR[24]
    msp[58] = _poly(XR, 25, 28, zeta)
    msp[59] = _poly(XR, 29, 32, zeta)
    msp[60] = _poly(XR, 33, 36, zeta)
    msp[61] = _poly(XR, 37, 40, zeta)
    msp[62] = max(0.097 - 0.1072 * (log_z + 3), max(0.097, min(0.1461, 0.1461 + 0.1237 * (log_z + 2))))
    msp[62] = 10 ** msp[62]
    # Interpolation endpoints for the 0.1 M_sun transition between the two fits.
    msp[63] = star.r_tms(msp[62])
    msp[64] = star.r_tms(msp[62] + 0.1)

    # Ralpha
    msp[65] = _poly(XR, 41, 44, zeta)
    msp[66] = _poly(XR, 45, 48, zeta)
    msp[67] = _poly(XR, 49, 52, zeta)
    msp[68] = _poly(XR, 53, 56, zeta)
    msp[69] = _poly(XR, 57, 61, zeta)
    msp[70] = max(0.9, min(1, 1.116 + 0.166 * zeta))
    msp[71] = max(1.477 + 0.296 * zeta, min(1.6, -0.308 - 1.046 * zeta))
    msp[71] = max(0.8, min(0.8 - 2 * zeta, msp[71]))
    msp[72] = _poly(XR, 62, 64, zeta)
    msp[73] = max(0.065, 0.0843 - zeta * (0.0475 + 0.0352 * zeta))
    msp[74] = 0.0736 + zeta * (0.0749 + 0.04426 * zeta)
    if z < 0.004:
        msp[74] = min(0.055, msp[74])
    msp[75] = max(0.091, min(0.121, 0.136 + 0.0352 * zeta))
    msp[76] = (msp[65] * msp[71] ** msp[67]) / (msp[66] + msp[71] ** msp[68])
    if msp[70] > msp[71]:
        msp[70] = msp[71]
        msp[75] = msp[76]

    # Rbeta
    msp[77] = _poly(XR, 65, 68, zeta)
    msp[78] = _poly(XR, 69, 72, zeta)
    msp[79] = _poly(XR, 73, 76, zeta)
    msp[80] = _poly(XR, 77, 80, zeta)
    # This fit uses the linear and cubic terms only.
    msp[81] = XR[81] + zeta * (XR[82] + zeta * zeta * XR[83])
    if z > 0.01:
        msp[81] = max(msp[81], 0.95)
    msp[82] = max(1.4, min(1.6, 1.6 + zeta * (0.764 + 0.3322 * zeta)))

    # Rgamma
    msp[83] = max(_poly(XR, 84, 87, zeta), _poly(XR, 96, 98, zeta))
    msp[84] = min(0, _poly(XR, 88, 91, zeta))
    msp[84] = max(msp[84], _poly(XR, 99, 101, zeta))
    msp[85] = _poly(XR, 92, 95, zeta)
    msp[85] = max(0, min(msp[85], 7.454 + 9.046 * zeta))
    msp[86] = min(XR[102] + zeta * XR[103], max(2, -13.3 - 18.6 * zeta))
    msp[87] = min(1.5, max(0.4, 2.493 + 1.1475 * zeta))
    msp[88] = max(1.0, 0.6355 - 0.4192 * zeta, min(1.27, 0.8109 - 0.6282 * zeta))
    msp[89] = max(5.855420e-02, -0.2711 - zeta * (0.5756 + 0.0838 * zeta))

    # Rhook
    msp[90] = _poly(XR, 104, 107, zeta)
    msp[91] = _poly(XR, 108, 111, zeta)
    msp[92] = _poly(XR, 112, 115, zeta)
    msp[93] = _poly(XR, 116, 119, zeta)
    msp[94] = min(1.25, max(1.1, 1.9848 + zeta * (1.1386 + 0.3564 * zeta)))
    msp[95] = 0.063 + zeta * (0.0481 + 0.00984 * zeta)
    msp[96] = min(1.3, max(0.45, 1.2 + 2.45 * zeta))

    # Lneta
    msp[97] = 10 if z > 0.0009 else 20


@conditional_njit
def _set_giant_branch(gbp, z, zeta, log_z, m_hef):
    """Giant-branch luminosity, radius and core-mass fits."""
    # Lbgb
    gbp[1] = _poly(XG, 1, 4, zeta)
    gbp[2] = _poly(XG, 5, 8, zeta)
    gbp[3] = _poly(XG, 9, 12, zeta)
    gbp[4] = _poly(XG, 13, 16, zeta)
    gbp[5] = _poly(XG, 17, 19, zeta)
    gbp[6] = _poly(XG, 20, 22, zeta)
    gbp[3] = gbp[3] ** gbp[6]
    gbp[7] = XG[23]
    gbp[8] = XG[24]

    # Lbagb
    gbp[9] = _poly(XG, 25, 27, zeta)
    gbp[10] = _poly(XG, 28, 30, zeta)
    gbp[11] = 15
    gbp[12] = _poly(XG, 31, 34, zeta)
    gbp[13] = _poly(XG, 35, 38, zeta)
    gbp[14] = _poly(XG, 39, 42, zeta)
    gbp[15] = _poly(XG, 43, 44, zeta)
    gbp[12] = gbp[12] ** gbp[15]
    gbp[14] = gbp[14] ** gbp[15]

    # Radius on the giant branch
    gbp[17] = -4.6739 - 0.9394 * log_z
    gbp[17] = 10 ** gbp[17]
    gbp[17] = max(gbp[17], -0.04167 + 55.67 * z)
    gbp[17] = min(gbp[17], 0.4771 - 9329.21 * z ** 2.94)
    gbp[18] = min(0.54, 0.397 + zeta * (0.28826 + 0.5293 * zeta))
    gbp[19] = max(-0.1451, -2.2794 - log_z * (1.5175 + 0.254 * log_z))
    gbp[19] = 10 ** gbp[19]
    if z > 0.004:
        gbp[19] = max(gbp[19], 0.7307 + 14265.1 * z ** 3.395)
    gbp[20] = _poly(XG, 45, 50, zeta)
    gbp[21] = _poly(XG, 51, 55, zeta)
    gbp[22] = _poly(XG, 56, 61, zeta)
    gbp[23] = _poly(XG, 62, 66, zeta)

    # Ragb
    gbp[24] = min(0.99164 - 743.123 * z ** 2.83, 1.0422 + zeta * (0.13156 + 0.045 * zeta))
    gbp[25] = _poly(XG, 67, 72, zeta)
    gbp[26] = _poly(XG, 73, 77, zeta)
    gbp[27] = _poly(XG, 78, 83, zeta)
    gbp[28] = _poly(XG, 84, 88, zeta)
    gbp[29] = _poly(XG, 89, 94, zeta)
    gbp[30] = _poly(XG, 95, 100, zeta)
    gbp[31] = gbp[29] + gbp[30] * (m_hef - 0.2)
    gbp[32] = min(gbp[25] / m_hef ** gbp[26], gbp[27] / m_hef ** gbp[28])

    # Mchei
    gbp[33] = XG[101] ** 4
    gbp[34] = XG[102] * 4

    # Mcagb
    gbp[35] = _poly(XG, 103, 106, zeta)
    gbp[36] = _poly(XG, 107, 110, zeta)
    gbp[37] = _poly(XG, 111, 112, zeta)
    gbp[35] = gbp[35] ** 4
    gbp[36] = gbp[36] * 4
    gbp[37] = gbp[37] ** 4


@conditional_njit
def _set_helium_burning(gbp, z, zeta, m_hef, m_fgb):
    """Helium ignition, core helium burning, blue loops and the horizontal branch."""
    # Lhei
    gbp[38] = _poly(XH, 1, 2, zeta)
    gbp[39] = _poly(XH, 3, 4, zeta)
    gbp[40] = XH[5]
    gbp[42] = _poly(XH, 6, 8, zeta)
    gbp[43] = _poly(XH, 9, 11, zeta)
    gbp[44] = _poly(XH, 12, 14, zeta)
    gbp[42] = gbp[42] ** 2
    gbp[44] = gbp[44] ** 2

    # Lhe
    gbp[45] = _poly(XH, 15, 17, zeta)
    zeta1 = zeta + 1
    if zeta1 > 0:
        gbp[46] = 1 - XH[19] * zeta1 ** XH[18]
    else:
        gbp[46] = 1
    gbp[47] = _poly(XH, 20, 22, zeta)
    gbp[48] = _poly(XH, 23, 25, zeta)
    gbp[45] = gbp[45] ** gbp[48]
    gbp[47] = gbp[47] ** gbp[48]
    gbp[46] = gbp[46] / m_fgb ** 0.1 + (gbp[46] * gbp[47] - gbp[45]) / m_fgb ** (gbp[48] + 0.1)

    # Rmin
    gbp[49] = _poly(XH, 26, 29, zeta)
    gbp[50] = _poly(XH, 30, 33, zeta)
    gbp[51] = _poly(XH, 34, 37, zeta)
    gbp[52] = 5 + XH[38] * z ** XH[39]
    gbp[53] = _poly(XH, 40, 43, zeta)
    gbp[49] = gbp[49] ** gbp[53]
    gbp[51] = gbp[51] ** (2 * gbp[53])

    # Core helium-burning lifetime
    gbp[54] = _poly(XH, 44, 47, zeta)
    gbp[55] = _poly(XH, 48, 50, zeta)
    gbp[55] = max(gbp[55], 1)
    gbp[56] = XH[51]
    gbp[58] = _poly(XH, 52, 55, zeta)
    gbp[59] = _poly(XH, 56, 59, zeta)
    gbp[60] = _poly(XH, 60, 63, zeta)
    gbp[61] = _poly(XH, 64, 65, zeta)
    gbp[58] = gbp[58] ** gbp[61]
    gbp[60] = gbp[60] ** 5

    # Blue-loop duration. SSE uses XH[68] for the intermediate-mass exponent.
    mass_ratio = m_hef / m_fgb
    gbp[62] = _poly(XH, 66, 67, zeta)
    gbp[62] = -gbp[62] * np.log10(mass_ratio)
    gbp[63] = XH[68]
    if zeta1 > 0:
        gbp[64] = 1 - zeta1 * (XH[69] + zeta1 * (XH[70] + zeta1 * XH[71]))
    else:
        gbp[64] = 1
    gbp[65] = 1 - gbp[64] * mass_ratio ** gbp[63]
    gbp[66] = 1 - zeta1 * (XH[77] + zeta1 * (XH[78] + zeta1 * XH[79]))
    gbp[67] = _poly(XH, 72, 75, zeta)
    gbp[68] = XH[76]

    # Lzahb
    gbp[69] = _poly(XH, 80, 82, zeta)
    gbp[70] = _poly(XH, 83, 85, zeta)
    gbp[71] = 15
    gbp[72] = XH[86]
    gbp[73] = XH[87]

    # Rzahb
    gbp[75] = _poly(XH, 88, 91, zeta)
    gbp[76] = _poly(XH, 92, 95, zeta)
    gbp[77] = _poly(XH, 96, 99, zeta)


@conditional_njit
def _set_transition_values(star, m_hef, m_fgb):
    """Match adjacent mass regimes using the fits at M_HeF and M_FGB."""
    gbp = star.gbp
    zpars = star.zpars

    # Anchor the low-mass branches to the values at non-degenerate He ignition.
    gbp[16] = star.l_bagb(m_hef)
    l_hei = star.l_hei(m_hef)
    gbp[41] = (gbp[38] * m_hef**gbp[39] - l_hei) / (np.exp(m_hef * gbp[40]) * l_hei)

    t_he = star._t_he_ratio(m_hef) * star.t_bgb(m_hef)
    gbp[57] = (t_he - gbp[54]) / (gbp[54] * np.exp(gbp[56] * m_hef))
    r_agb = star.r_agb(m_fgb, star.l_hei(m_fgb))
    radius_factor = max(1 - star.r_min_he(m_fgb) / r_agb, 1.0e-12)
    gbp[66] = gbp[66] / (m_fgb**gbp[67] * radius_factor**gbp[68])
    gbp[74] = l_hei * star.l_he_min_ratio(m_hef)

    # Evaluate a reference track at M_HeF to get the BGB and He-ignition
    # core masses. SingleStar recalculates the track at its own mass next.
    original_type, original_mass0, original_mass = star.type, star.mass0, star.mass
    star.type, star.mass0, star.mass = 1, m_hef, m_hef
    star.StellarCal()
    zpars[9] = star.lum_to_mc_gb(star.lums[3])
    zpars[10] = star.lum_to_mc_gb(star.lums[4])
    star.type, star.mass0, star.mass = original_type, original_mass0, original_mass

    # Minimum radius relative to the giant branch during low-mass core He burning.
    l_zahb = star.l_zahb(m_hef, zpars[9])
    zpars[13] = star.r_min_he(m_hef) / star.r_gb(m_hef, l_zahb)
