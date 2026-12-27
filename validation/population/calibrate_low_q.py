"""Rebuild the experimental low-q calibration and its sensitivity checks.

Input: CDS/VizieR J/A+A/678/A93 tables E.1, E.3 and E.4 in one ASU TSV
(Gratton et al. 2023). See docs/low_q.md for the query and assumptions.
No catalogue is fetched by a population run. This diagnostic does not
write or change model parameters.
"""

import argparse
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import ndtr
from scipy.stats import binomtest, norm

from popkin.config import PopulationConfig
from popkin.population import StellarPopulationModel, low_q
from popkin.population.popkin2026 import JointDistribution, SUPPORT, inner_limit

NODES, WEIGHTS = np.polynomial.legendre.leggauss(40)
Q0 = .08  # Minimum companion mass in solar masses for the reference calibration.


def read_catalogue(path):
    text = path.read_text(encoding="utf-8")

    def read(number):
        table = text.split(f"#Name: J/A+A/678/A93/tablee{number}\n")[1].split("#Table")[0]
        table = table[table.index("recno\tHIP"):]
        return pd.read_csv(StringIO(table), sep="\t", skiprows=[1, 2], skipinitialspace=True)

    targets, orbits, masses = (read(i) for i in (1, 3, 4))
    assert (len(targets), len(orbits), len(masses)) == (181, 247, 246)
    # E.3 numbers both HIP 82514 entries 1. E.4 identifies the wider one as row 2.
    orbits.loc[(orbits.HIP == 82514) & (orbits.a > 1000.), "Line"] = 2
    stars = masses.merge(orbits[["HIP", "Line", "a"]], on=["HIP", "Line"], validate="one_to_one")
    assert len(stars) == len(masses) and set(targets.HIP) - set(stars.HIP) == {77909}
    stars = stars.sort_values(["HIP", "Line"])
    # Catalogue MassA can include interior companions on the outer rows.
    stars["M1"] = stars.groupby("HIP").MassA.transform("first")
    stars["M2"] = stars.MassB.fillna(stars.MassBdyn)
    stars["ratio"] = stars.M2 / stars.M1
    primaries = stars.drop_duplicates("HIP").merge(targets[["HIP", "Pmemb"]], on="HIP")
    unknown = primaries[primaries.a.notna() & primaries.M2.isna()]
    assert set(unknown.HIP) == {73266, 80062}
    primaries = primaries[~primaries.HIP.isin(unknown.HIP)]
    stellar = stars[stars.M2 >= Q0].sort_values("a")
    inner = stellar.drop_duplicates("HIP")
    high = stellar[stellar.ratio >= .1].HIP.unique()
    low = inner[~inner.HIP.isin(high)].copy()
    low["x"] = np.log10(365.25) + 1.5*np.log10(low.a) - .5*np.log10(low.M1 + low.M2)
    other = primaries[~primaries.HIP.isin(high)][["HIP", "M1", "Pmemb"]].copy()
    other["detected"] = other.HIP.isin(low.HIP)
    other["indirect"] = other.HIP.isin(low[low.MassBdyn.notna()].HIP)
    print("Classified, any high, low only, no measured stellar companion, low innermost, indirect low only")
    print(len(primaries), len(high), len(low), len(other)-len(low), sum(inner.ratio < .1), other.indirect.sum())
    for label, frame in (("all", other), ("M1 <= 3.5", other[other.M1 <= 3.5]),
                         ("M1 > 3.5", other[other.M1 > 3.5])):
        k, n = frame.detected.sum(), len(frame)
        ci = binomtest(k, n).proportion_ci(method="wilson")
        print(f"{label} detected low only | no high {k}/{n} = {k/n:.3f} (Wilson 95% {ci.low:.3f}–{ci.high:.3f})")
    return other, low


def fit_shape(low):
    # A power law per dq with each primary's own lower endpoint.
    floor = 10.*Q0 / low.M1.to_numpy()
    q = 10.*low.ratio.to_numpy()

    def likelihood(k):
        return np.sum((k-1.)*np.log(q) + np.log(k / -np.expm1(k*np.log(floor))))

    k = minimize_scalar(lambda k: -likelihood(k), bounds=(.001, 10.), method="bounded").x
    target = lambda v: likelihood(k) - likelihood(v) - 1.92
    limits = brentq(target, .001, k)-1., brentq(target, k, 12.)-1.
    print(f"Detected low-only slope per dq {k-1:.3f}, approximate profile interval {limits}")
    # Fit only the broad component above 10 days. Truncate the likelihood.
    x = low.x[(low.x >= 1.) & (low.x <= 8.)].to_numpy()

    def loss(theta):
        mu, sigma = theta
        width = ndtr((8.-mu)/sigma) - ndtr((1.-mu)/sigma)
        return np.sum(.5*((x-mu)/sigma)**2 + np.log(sigma*width))

    fit = minimize(loss, [3.8, 1.6], bounds=[(-5., 10.), (.1, 5.)])
    if not fit.success:
        raise RuntimeError(fit.message)
    print("Broad log-period fit, n, mu, sigma", len(x), *fit.x)
    return tuple(fit.x.round(2))


def fit_a_stars(wide):
    # Murphy et al. 2018, sections 5.2.2 and 5.2.4. Apply their eccentricity cut.
    m = 1.85 + .45*NODES
    dm = WEIGHTS * norm.pdf(m, 1.8, .3)
    q = .175 + .075*NODES
    high = low_q.offner_fraction(m)
    edges = (2., np.log10(1500.))

    def clean(x):
        exponent = 1.6 - .7/(x-.5)
        ceiling = 1. - (10.**x/2.)**(-2./3.)
        y = max(0., .55*x - 1.21) / ceiling
        assert y < .8
        return 1. - .8/(.8 + .1*exponent) * (y/.8)**exponent

    def integrate(density):
        return quad(lambda x: clean(x)*density(x), *edges, points=[2.2, 2.5, 3.])[0]

    def acceptance(mass):
        law = JointDistribution(mass, Q0)
        return integrate(lambda x: .075*WEIGHTS @ law.density(q, x))

    high_clean = dm @ (high * [acceptance(v) for v in m])
    low_clean = integrate(lambda x: norm.pdf(x, *wide)) / np.diff(norm.cdf(SUPPORT, *wide))[0]

    def solve(ratio):
        def residual(rate):
            low = (1.-high) * -np.expm1(-rate*(.1-Q0/m))
            return ratio * (dm @ low) * low_clean - high_clean
        return brentq(residual, 0., 10.)

    print("A-star rates for ratios 9.2, 7.2 and 5.2", *[solve(r) for r in (9.2, 7.2, 5.2)])
    return round(solve(7.2), 3)


def fit_b_stars(other, rate_a):
    m = other.M1.to_numpy()
    detected = other.detected.to_numpy()
    blend = np.clip(np.log(m / 2.3) / np.log(3.5 / 2.3), 0., 1.)

    def likelihood(rate):
        tau = (.1 - Q0 / m) * (rate_a + blend*(rate-rate_a))
        return np.log(-np.expm1(-tau[detected])).sum() - tau[~detected].sum()

    best = minimize_scalar(lambda rate: -likelihood(rate), bounds=(.001, 40.), method="bounded").x
    target = lambda v: likelihood(best) - likelihood(v) - 1.92
    bounds = brentq(target, .001, best), brentq(target, best, 100.)
    return best, bounds


def short_period_fit(wide, rate, mass_min=6., target=.0077):
    # Approximate the B-star sample by a Kroupa-weighted mass interval.
    # Use only the first mass-ratio bin of Moe & Di Stefano (2015), Table 5.
    m = mass_min + (.5+.5*NODES)*(16.-mass_min)
    dm = WEIGHTS * m**-2.3
    dm /= dm.sum()
    width = .1-Q0/m
    low = (1.-low_q.offner_fraction(m)) * -np.expm1(-rate*width)
    window = np.log10([3., 8.5])
    xmax = np.minimum(8., inner_limit(m))

    def accepted(params):
        a, b = norm.cdf(window, *params)
        return dm @ (low * .04/width * (b-a) / (norm.cdf(xmax, *params)-norm.cdf(.15, *params)))

    broad, close = accepted(wide), accepted((.70, .23))
    return (target-broad)/(close-broad)


def compare():
    print("Independent direct grid integrals for the B-star period window (% of all primaries)")
    for ratio in ("sana2012", "popkin2026"):
        for orbit in ("sana2012", "popkin2026"):
            config = PopulationConfig(binary_mass_ratio_scheme=ratio, binary_orbit_scheme=orbit,
                                      binary_ecc_scheme="moe2017", binary_low_q_scheme="survey")
            model = StellarPopulationModel(config)
            def fraction(a, b):
                grid = model.create_binary_star_parameter_space((6., 16.), (a, b), (3., 8.5), n_grid=8)
                return 100.*grid[:, 4].sum()/model.imf.integral(6., 16.)
            print(ratio, orbit, *[round(fraction(a, b), 4) for a,b in
                                  ((.06, .1), (.1, .16), (.16, .25), (.06, .25))])
            if ratio == orbit == "popkin2026":
                def o_stars(upper):
                    grid = model.create_binary_star_parameter_space(
                        (17., 50.), (.05, upper), (10.**.15, 1000.), n_grid=8,
                    )
                    return grid[:, 4].sum()
                print("O-star proxy, conditional share [0.05, 0.10) among q >= 0.05",
                      o_stars(.1) / o_stars(1.))
                print("Shenar et al. 2022 fitted power law, kappa = 0, 0.2, 0.4",
                      *[(.1**k - .05**k)/(1.-.05**k) for k in (1., 1.2, 1.4)])
    print("M1, q>=0.1, low-only, all pairs, low share among pairs, singles (percent)")
    for m in (1., 1.8, 3., 3.5, 5., 8., 10., 15., 20., 40.):
        h, l = low_q.components(m, Q0)
        print(f"{m:5g}", *np.round(100.*np.array([h, l, h+l, l/(h+l), 1.-h-l]), 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, help="VizieR ASU TSV for J/A+A/678/A93")
    args = parser.parse_args()
    if args.catalogue:
        other, low = read_catalogue(args.catalogue)
        wide = fit_shape(low)
        rate_a = fit_a_stars(wide)
        rate_b, limits = fit_b_stars(other, rate_a)
        print(f"B-star rate {rate_b:.3f}, conditional profile 95% {limits}")
        def low_at_ten(coefficient):
            return (1.-low_q.offner_fraction(10.)) * -np.expm1(-coefficient*(.1-Q0/10.))
        print("10 solar masses, fraction of all primaries at profile endpoints",
              *map(low_at_ten, limits))
        rate = round(rate_b, 2)
        mix = short_period_fit(wide, rate)
        print("Close share, observed central and ±1 sigma",
              *[short_period_fit(wide, rate, target=y) for y in (.0077, .0043, .0111)])
        print("Lower primary mass 5 instead of 6", short_period_fit(wide, rate, mass_min=5.))
        for label, sub in (("membership >= 50", other[other.Pmemb >= 50]),
                           ("membership >= 80", other[other.Pmemb >= 80]),
                           ("omit dynamical-only low candidates", other[~other.indirect])):
            trial, _ = fit_b_stars(sub, rate_a)
            print(label, "rate", trial, "low at 10", low_at_ten(trial),
                  "implied close share", short_period_fit(wide, trial))
        admitted = low_q.period_probability(low.M1.to_numpy(), np.log10([3., 8.5]),
                                          close_allowed=low.ratio.to_numpy() >= .06)
        print("Sco-Cen 3–8.5 d observed and expected at catalogue M1, q",
              low.x.between(*np.log10([3., 8.5])).sum(), admitted.sum())
        np.testing.assert_allclose(wide, low_q._WIDE)
        np.testing.assert_allclose([rate_a, rate, round(mix, 3)],
                                   [low_q._RATE_A, low_q._RATE_B, low_q._CLOSE_SHARE])
    compare()


if __name__ == "__main__":
    main()
