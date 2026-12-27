"""Audit synchronized binary and component records through 13 Gyr using JIT."""

from collections import Counter
from itertools import product

import numpy as np

from popkin.config.stellar import StellarSettings, bind_stellar
from popkin.constants import day_per_year, period_to_sep


# Each pair is (type1, mass1, type2, mass2). Include mass reversal, very
# unequal MS stars, naked helium stars and compact binaries.
PAIRS = (
    (1, 0.1, 1, 0.1), (1, 0.8, 1, 0.1), (1, 2., 1, 1.99), (1, 5., 1, 0.25),
    (1, 12., 1, 7.), (1, 30., 1, 1.), (1, 60., 1, 50.), (1, 100., 1, 8.), (1, 150., 1, 120.),
    (7, 0.5, 1, 1.), (7, 2., 1, 3.), (7, 10., 7, 4.), (7, 45., 1, 12.),
    (7, 70., 7, 70.), (7, 135., 1, 0.5), (10, 0.2, 11, 0.85), (11, 0.7, 12, 1.3),
    (12, 1.375, 1, 3.), (13, 1.4, 13, 1.4), (14, 8., 13, 1.4), (14, 10., 14, 8.),
    (1, 1., 14, 20.), (11, 1.43, 1, 0.15),
)


def cases():
    return product((0.0001, 0.001, 0.02, 0.03), PAIRS,
                   (0.005, 0.15, 1., 10., 500., 5000., 1.e6), (0., 0.45, 0.8, 0.97, 0.9999))


def check_component(rows, star, number):
    for key, field in (("time", "time"), ("type", f"type{number}"), ("mass", f"m{number}"),
                       ("M_core", f"mc{number}")):
        if not np.array_equal(star[key], rows[field]):
            raise ValueError(f"Component {number} disagrees with binary {field}")
    for name in star.dtype.names:
        if name != "event" and not name.startswith("v_kick") and not np.isfinite(star[name]).all():
            raise ValueError(f"Nonfinite component {number} {name}")
    if ((star["spin_ratio"] < 0.) | (star["spin_ratio"] > 1.) | (star["spin"] < 0.)).any():
        raise ValueError("Spin outside the physical range")
    for total, core, layer in (("mass", "M_core", "M_conv_env"), ("R", "R_core", "R_conv_env")):
        if ((star[core] < 0.) | (star[layer] < 0.) | (star[total] + 1.e-8 < star[core] + star[layer])).any():
            raise ValueError(f"Invalid core or convective layer in {total}")
    gone = star["type"] == 15
    if any(np.any(star[name][gone] != 0.) for name in ("mass", "M_core", "mdot", "spin")):
        raise ValueError("Massless component retains mass, mass flux or spin")

    # A disrupted track has one last independent update after its last
    # positive dt. Check the mass balance and the cooling clock.
    if rows["state"][-2] == b"disrupted":
        a, b = star[-2:]
        dt = b["time"] - a["time"]
        if a["type"] == b["type"] and b["event"] == b"None":
            expected = a["mass"] + a["mdot"] * dt * 1.e6
            if abs(expected - b["mass"]) > 1.e-9:
                raise ValueError("Missed final mass update after disruption")
            if 10 <= a["type"] <= 13 and dt > 1. and a["L"] == b["L"]:
                raise ValueError("Stale compact-object luminosity after disruption")


def check_binary(binary, initial_mass):
    rows = binary.data
    time = rows["time"]
    if (time[0] != 0. or time[-1] != 13000. or np.any(np.diff(time) < 0.)
            or not np.isin(np.arange(0., 13001., 1000.), time).all()):
        raise ValueError("Invalid clock, missing age window or incomplete track")
    if (rows["m1"] + rows["m2"] > initial_mass + 1.e-7).any():
        raise ValueError("Total mass exceeds the initial mass")
    check_component(rows, binary.star1.data, 1)
    check_component(rows, binary.star2.data, 2)
    bound = rows["state"] != b"disrupted"
    if np.any(np.diff(bound.astype(int)) > 0):
        raise ValueError("Disrupted system returned to a bound orbit")
    if any((rows[key][~bound] != value).any() for key, value in
           (("sep", 0.), ("period", 0.), ("jorb", 0.), ("ecc", -1.))):
        raise ValueError("A disrupted system retained orbital elements")
    orbit = rows[bound]
    if ((orbit["ecc"] < 0.) | (orbit["ecc"] >= 1.) | (orbit["sep"] <= 0.)).any():
        raise ValueError("Invalid bound orbit")
    mass = orbit["m1"] + orbit["m2"]
    period = np.sqrt((orbit["sep"] / period_to_sep)**3 / mass)
    angular = orbit["m1"] * orbit["m2"] / mass * 2. * np.pi / period
    angular *= orbit["sep"]**2 * np.sqrt(1. - orbit["ecc"]**2)
    for field, expected in (("period", period * day_per_year), ("jorb", angular)):
        if not np.isfinite(orbit[field]).all() or not np.allclose(orbit[field], expected, rtol=1.e-10, atol=0.):
            raise ValueError(f"Inconsistent {field}")


def validate():
    bind_stellar(StellarSettings(jit_enabled=True))
    from popkin.stars import BinaryStar, SingleStar

    completed = 0
    unsupported = Counter()
    for index, (z, pair, period, ecc) in enumerate(cases(), 100001):
        k1, m1, k2, m2 = pair
        try:
            a = SingleStar(k1, z, m1, index, 13000., 20000)
            b = SingleStar(k2, z, m2, index, 13000., 20000)
            binary = BinaryStar(a, b, ecc, 0., period, index, 13000., 20000)
            try:
                binary.evolve()
            except ValueError as exc:
                # The metal-poor 150+120 MS mergers can exceed the domain
                # of the terminal radius fit. Report these separately.
                if (z == 0.0001 and pair == (1, 150., 1, 120.)
                        and "Invalid terminal main-sequence radius" in str(exc)):
                    unsupported[(z, pair)] += 1
                    continue
                raise
            check_binary(binary, m1 + m2)
        except Exception as exc:
            raise RuntimeError(f"Failed at {index}, Z={z}, pair={pair}, period={period}, ecc={ecc}") from exc
        completed += 1
    print(f"{completed} complete binary tracks, {sum(unsupported.values())} outside the radius fit")
    for (z, pair), count in unsupported.items():
        print(f"Z={z}, pair={pair}, rejected={count}")


if __name__ == "__main__":
    validate()
