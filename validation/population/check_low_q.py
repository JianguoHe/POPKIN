"""Sensitivity of the companion census to a flat extension in linear q.

Keep the multiplicity fixed. Add density at the q=0.1 boundary down to the
stellar floor and renormalize the entire distribution at each M1. These are
trial fractions among binaries, before any catalogue cuts. They are neither
survey estimates nor new defaults. No period law is assumed for the added pairs.
"""

import numpy as np
from scipy.integrate import quad

from popkin.config import PopulationConfig
from popkin.population import StellarPopulationModel
from popkin.population.popkin2026 import JointDistribution, SUPPORT


def flat_tail(model, mass):
    """Return the trial fraction below 0.1 and the original and trial mean q."""
    binary = model.binary
    boundary = binary.q_min
    floor = model.imf.mass_min / mass
    mean = binary.mean_companion_mass(mass) / mass
    if floor >= boundary:
        return 0., mean, mean

    if binary.popkin_ratio:
        law = JointDistribution(mass, model.imf.mass_min)
        density = float(law.q_density(boundary, SUPPORT))
        original = lambda q: float(law.q_density(q, SUPPORT))
    else:
        k = binary.mass_ratio.power
        original = lambda q: k * q**(k - 1.) / (1. - boundary**k)
        density = original(boundary)

    added = density * (boundary - floor)
    fraction = added / (1. + added)
    trial_mean = (mean + added * .5 * (boundary + floor)) / (1. + added)

    # Independently integrate the piecewise density and its first moment.
    def trial(q):
        return (density if q < boundary else original(q)) / (1. + added)
    points = [boundary, .3, .95]
    np.testing.assert_allclose(quad(trial, floor, 1., points=points)[0], 1., atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(quad(lambda q: q * trial(q), floor, 1., points=points)[0],
                               trial_mean, atol=1.e-10, rtol=0.)
    return fraction, mean, trial_mean


if __name__ == "__main__":
    print("M1 [M_sun]  ratio model  q<0.1 [%]  mean q before  mean q after")
    for scheme in ("sana2012", "popkin2026"):
        model = StellarPopulationModel(PopulationConfig(binary_mass_ratio_scheme=scheme))
        for mass in (.3, .8, 1., 2., 5., 10., 20., 40.):
            fraction, before, after = flat_tail(model, mass)
            print(f"{mass:10g}  {scheme:11}  {100*fraction:9.3f}  {before:13.6f}  {after:12.6f}")
