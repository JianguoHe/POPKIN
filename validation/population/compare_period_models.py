"""Compare close fractions, inner separation medians and birth-bin predictions.

This diagnostic assumes one effective companion per multiple system. The
observed fractions include higher multiples and refer to main-sequence
surveys. Agreement here alone cannot establish a joint birth distribution.
"""

from math import log10, sqrt
from statistics import NormalDist

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr

from popkin.config import PopulationConfig, model_defaults as model
from popkin.constants import day_per_year
from popkin.population import StellarPopulationModel
from popkin.population.popkin2026 import (
    JointDistribution, SUPPORT, _companion_frequency, _dwarf_parameters,
    _integral, _ratio_parameters, mass_breaks, period_breaks,
)


# Offner et al. (2023), Table 1, arXiv:2203.10066. M1 limits in solar
# masses, multiplicity fraction, close binary fraction (a < 10 au) and
# its quoted uncertainty. All three fractions are in percentage points.
SURVEYS = (
    (0.075, 0.15, 19, 16, 3),
    (0.15, 0.30, 23, 14, 2),
    (0.30, 0.60, 30, 15, 2),
    (0.75, 1.25, 46, 20, 2),
    (1.60, 2.40, 68, 37, 5),
    (3., 5., 81, 46, 7),
    (5., 8., 89, 54, 8),
    (8., 17., 93, 61, 10),
    (17., 50., 96, 70, 11),
)
RAGHAVAN = NormalDist(model.raghavan_log10_period_mean, model.raghavan_log10_period_sigma)
# Table 1, median separation of the inner pair, excluding outer tertiaries.
INNER_AU = (3.1, 6., 14., 29., 13., 8., 6.3, 4.2, 1.7)
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(24)


def sana_cdf(x):
    """Cumulative probability for POPKIN's extended O-star law."""
    lo, hi = model.log10_P_min, model.log10_P_max
    k = 1. + model.log10_P_index
    return (min(hi, max(lo, x))**k - lo**k) / (hi**k - lo**k)


def close_fraction(mass, multiplicity, cdf, *, max_au=10., q_min=None):
    """Average over uniform q using approximate survey limits and Kepler's law."""
    if q_min is None:
        q_min = max(0.08 / mass, 0.1 if mass >= 1.6 else 0.)

    def probability(q):
        period_days = day_per_year * sqrt(max_au**3 / (mass * (1. + q)))
        return cdf(log10(period_days))

    if q_min >= 1.:
        return multiplicity * probability(1.)
    return multiplicity * quad(probability, q_min, 1.)[0] / (1. - q_min)


def _quadrature(lo, hi, cuts):
    """Independent direct integration in linear q and log10 period."""
    edges = np.unique([lo, *(t for t in cuts if lo < t < hi), hi])
    half = np.diff(edges)[:, None] / 2.
    return (edges[:-1, None] + half * (_NODES + 1.)).ravel(), (half * _WEIGHTS).ravel(), edges


def integrate_joint(mass, q_range=(0.1, 1.), window=SUPPORT, max_au=None, mass_min=0.08):
    """Return raw probability and first q moment with optional separation cut."""
    law = JointDistribution(mass, mass_min)
    lo, hi = max(mass_min / mass, 0.1, q_range[0]), min(q_range[1], 1.)
    if lo >= hi:
        return 0., 0.
    return _integrate_density(mass, law.density, (lo, hi), window, max_au, period_breaks(mass))


def _integrate_density(mass, density, q_range, window, max_au, breaks):
    q, weights, _ = _quadrature(*q_range, (0.3, 0.95))
    limits = np.full_like(q, window[1])
    if max_au is not None:
        days = day_per_year * np.sqrt(max_au**3 / (mass * (1. + q)))
        limits = np.minimum(limits, np.log10(days))
    x, dx, edges = _quadrature(*window, breaks)
    # Clip each period panel at the q-dependent Kepler boundary.
    start = np.repeat(edges[:-1], len(_NODES))
    width = np.repeat(np.diff(edges), len(_NODES))
    fraction = np.clip((limits[:, None] - start) / width, 0., 1.)
    xx = start + fraction * (x - start)
    areas = weights * ((density(q[:, None], xx) * fraction) @ dx)
    return areas.sum(), areas @ q


def birth_bin(population, lo, hi):
    """IMF-averaged MF and CBF in percent before catalogue cuts, with fitted MF."""
    imf = population.imf
    lo, hi = max(lo, imf.mass_min), min(hi, imf.mass_max)
    if lo >= hi:
        raise ValueError("Empty primary mass bin")
    cuts = (*imf.breaks, *mass_breaks(SUPPORT), *(imf.mass_min / q for q in (0.1, 0.3, 0.95)))
    mass, dm, _ = _quadrature(lo, hi, cuts)
    # All primaries enter the denominator. The two birth models keep
    # their own full companion support and use no catalogue selection.
    weights = 100. * dm * imf(mass) * population.frac_binary(mass) / imf.integral(lo, hi)
    sana = [close_fraction(m, 1., sana_cdf, q_min=imf.mass_min / m) for m in mass]
    joint = [integrate_joint(m, max_au=10., mass_min=imf.mass_min)[0] for m in mass]
    return weights.sum(), weights @ sana, weights @ joint


def compare_endpoints():
    print("At bin centers, conditioned on having a companion")
    print("M1 [M_sun]     CBF/MF (%)    Sana   POPKIN    Median a_in (au): Offner    Sana   POPKIN")
    for (lo, hi, mf, cbf, _), median in zip(SURVEYS, INNER_AU, strict=True):
        mass = sqrt(lo * hi)

        def sana(a):
            return close_fraction(mass, 1., sana_cdf, max_au=a)

        def popkin_joint(a):
            return integrate_joint(mass, max_au=a)[0]

        medians = [brentq(lambda a: cdf(a) - 0.5, 1.e-3, 1.e4) for cdf in (sana, popkin_joint)]
        print(f"{lo:5g}–{hi:<5g}    {100 * cbf/mf:7.2f}   {100*sana(10.):7.2f}    {100*popkin_joint(10.):7.2f}"
              f"                       {median:5.1f} {medians[0]:7.2f}   {medians[1]:7.2f}")

    print("Birth bins weighted by the Kroupa IMF and fitted Offner multiplicity (% of all primaries)")
    print("M1 [M_sun]     fitted MF    Sana   POPKIN")
    population = StellarPopulationModel(PopulationConfig(imf_scheme="kroupa2001", binary_fraction="offner2023"))
    for lo, hi, *_ in SURVEYS:
        mf, sana, joint = birth_bin(population, lo, hi)
        print(f"{max(lo, population.imf.mass_min):5g}–{hi:<5g}     {mf:7.2f}   {sana:7.2f}    {joint:7.2f}")


def _trial_inner_cdf(mass, coefficient, separation):
    """Reconstruct the pure upper branch with a trial inner selection strength."""
    def density(q, x):
        small, large, twins = _ratio_parameters(mass, x)
        shape = np.where(q < .3, .3**(large - small) * q**small, q**large)
        ratio = (1. - twins) * shape / _integral(.3, 1., large) + (q >= .95) * twins / .05
        inner = np.maximum(0., 1. - coefficient * (mass / 10.)**.56 * np.maximum(x - 1.5, 0.)**1.43)
        return ratio * inner * _companion_frequency(mass, x)

    limit = 1.5 + (coefficient * (mass / 10.)**.56)**(-1. / 1.43) if coefficient else np.inf
    breaks = (*period_breaks(mass), limit)

    def probability(a):
        return _integrate_density(mass, density, (.1, 1.), SUPPORT, a, breaks)[0]

    return probability(separation) / probability(None)


def sensitivity():
    """Explore inner-orbit choices separately from the adopted birth model."""
    print("M dwarfs: trial CBF using the inner median as the lognormal center (%)")
    for (lo, hi, mf, *_), median in zip(SURVEYS[:3], INNER_AU[:3], strict=True):
        mass = sqrt(lo * hi)
        q, w, _ = _quadrature(max(.1, .08 / mass), 1., ())
        gamma, _, sigma = _dwarf_parameters(mass, q)
        mu = np.log10(day_per_year * np.sqrt(median**3 / (mass * (1. + q))))
        cut = np.log10(day_per_year * np.sqrt(10.**3 / (mass * (1. + q))))
        lower = ndtr((SUPPORT[0] - mu) / sigma)
        weights = w * q**gamma
        fraction = (weights @ (ndtr((cut - mu) / sigma) - lower)
                    / (weights @ (ndtr((SUPPORT[1] - mu) / sigma) - lower)))
        print(f"{lo:5g}–{hi:<5g}   {mf * fraction:6.2f}")

    print("O stars: CBF (%) split by separation and sensitivity to inner-orbit selection")
    lo, hi, mf, *_ = SURVEYS[-1]
    mass = sqrt(lo * hi)
    for name, first, total in [
        ("Sana", *(close_fraction(mass, mf, sana_cdf, max_au=a) for a in (1., 10.))),
        ("POPKIN", *(mf * integrate_joint(mass, max_au=a)[0] for a in (1., 10.))),
    ]:
        print(f"{name:10} <1 au {first:6.2f}   1–10 au {total-first:6.2f}   <10 au {total:6.2f}")
    np.testing.assert_allclose(_trial_inner_cdf(mass, .11, 10.), integrate_joint(mass, max_au=10.)[0])
    strength = brentq(lambda k: _trial_inner_cdf(mass, k, INNER_AU[-1]) - .5, 0., .45)
    print(f"Fitting only the {INNER_AU[-1]} au median gives coefficient {strength:.5f},"
          f" CBF {mf * _trial_inner_cdf(mass, strength, 10.):.2f}%")


def main():
    print("Close binary fraction (% of all primaries), a < 10 au")
    print("M1 [M_sun]     Offner    Raghavan    Sana    Trial mix   POPKIN")
    for lo, hi, mf, cbf, error in SURVEYS:
        mass = sqrt(lo * hi)
        # Test a linear transition in log mass between the edges of the
        # solar-type and O-type bins. Use each law's full normalization.
        w = min(1., max(0., log10(mass / 1.25) / log10(17. / 1.25)))
        solar = close_fraction(mass, mf, RAGHAVAN.cdf)
        massive = close_fraction(mass, mf, sana_cdf)
        mix = (1. - w) * solar + w * massive
        popkin_joint = mf * integrate_joint(mass, max_au=10.)[0]
        print(f"{lo:5g}–{hi:<5g}    {cbf:2d}±{error:<2d}    {solar:6.2f}   {massive:6.2f}    {mix:6.2f}     {popkin_joint:6.2f}")
    compare_endpoints()
    sensitivity()
    errors = []
    for mass in (0.1, 0.3, 0.7, 0.8, 1., 2., 3.5, 6., 9., 16., 28., 40., 150.):
        law = JointDistribution(mass, 0.08)
        for bounds, window in [((0.1, 1.), SUPPORT), ((0.18, 0.98), (0.15, 5.5)),
                               ((0.63, 1.), (1.2, 2.2)), ((0.15, 0.4), (4., 7.))]:
            actual = [law.moment(*bounds, window, order=order) for order in (0, 1)]
            direct = integrate_joint(mass, bounds, window)
            np.testing.assert_allclose(actual, direct, atol=2.e-9, rtol=0.)
            errors.append(np.max(np.abs(np.subtract(actual, direct))))
    print(f"Maximum absolute error in probability or first q moment = {max(errors):.3g}")


if __name__ == "__main__":
    main()
