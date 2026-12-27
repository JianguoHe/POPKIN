"""Check population grid weights against independent integration in linear mass."""

from collections import defaultdict
from statistics import NormalDist

import numpy as np
from scipy.integrate import quad

from popkin.config import PopulationConfig
from popkin.population import StellarPopulationModel


def reference(model, primary, ratios):
    """Integrate the companion cut over all primaries, independently of the grid."""
    imf = model.imf
    low, high = ratios
    sana = model.config.binary_mass_ratio_scheme == "sana2012"
    slope = -0.1 if sana else 0.
    floor = 0.1 if sana else 0.

    def integrate(function, bounds):
        a, b = bounds
        cuts = [0.5, 1., 100., *(imf.mass_min / q for q in ratios if q > 0.)]
        if sana:
            cuts.append(imf.mass_min / floor)
        breaks = [m for m in cuts if a < m < b]
        return quad(function, a, b, points=breaks, epsabs=1.e-14, epsrel=1.e-12)[0]

    def moment(m, order=0, selected=False):
        q0, q1 = max(floor, imf.mass_min / m), 1.
        if selected:
            q0, q1 = max(q0, low), min(q1, high)
        if q0 >= q1:
            return 0.
        return quad(lambda q: q**(slope + order), q0, q1, epsabs=1.e-13, epsrel=1.e-12)[0]

    def binary(m):
        return imf(m) * model.frac_binary(m) * moment(m, selected=True) / moment(m)

    def formed(m):
        single = model.frac_single(m) * m
        pair = model.frac_binary(m) * m * (1. + moment(m, order=1) / moment(m))
        return imf(m) * (single + pair)

    support = (imf.mass_min, imf.mass_max)
    normalization = integrate(imf, support)
    np.testing.assert_allclose(normalization, 1., atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(model.average_system_mass(), integrate(formed, support), rtol=1.e-10)
    probability = integrate(binary, primary)
    if model.config.binary_orbit_scheme == "raghavan2010":
        probability *= quad(NormalDist(5.03, 2.28).pdf, 0.15, 5.5)[0]
    return integrate(lambda m: imf(m) * model.frac_single(m), primary), probability


def check(model, name, primary, ratios):
    expected = reference(model, primary, ratios)
    errors = defaultdict(list)
    for n in (1, 3, 10, 32):
        for method, seed in [("grid", 1), *(("jitter", s) for s in range(1, 5))]:
            options = dict(n_grid=n, sampling_method=method, random_seed=seed)
            single = model.create_single_star_parameter_space(primary, **options)
            binary = model.create_binary_star_parameter_space(primary, ratios, **options)
            sums = np.array([single[:, 1].sum(), binary[:, 4].sum()])
            np.testing.assert_allclose(sums, expected, rtol=1.e-10, atol=1.e-14)
            errors[method].append(np.max(np.abs(sums - expected)))
    law = model.config
    print(f"{model.imf.scheme:12} {law.binary_mass_ratio_scheme:9} {law.binary_orbit_scheme:12} {name:10}"
          f" {expected[0]:.10f} {expected[1]:.10f}"
          f" {max(errors['grid']):.3e} {max(errors['jitter']):.3e}")


if __name__ == "__main__":
    print("IMF          mass ratio orbit        selection  P(single)    P(binary)    grid err  jitter err")
    for scheme in ("kroupa2001", "kroupa1993", "weisz2015"):
        for ratio in ("uniform", "sana2012"):
            model = StellarPopulationModel(PopulationConfig(imf_scheme=scheme, binary_mass_ratio_scheme=ratio))
            bounds = (model.imf.mass_min, model.imf.mass_max)
            check(model, "full", bounds, (0., 1.))
            check(model, "benchmark", (1., 50.), (.1, 1.))
            check(model, "restricted", (.1, 50.), (.2, .8))
            config = PopulationConfig(imf_scheme=scheme, binary_mass_ratio_scheme=ratio,
                                      binary_orbit_scheme="raghavan2010")
            check(StellarPopulationModel(config), "solar", (0.75, 1.25), (0.1, 1.))
