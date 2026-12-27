"""Check complete single-star tracks or time the warmed JIT kernel on one process."""

import argparse
from collections import Counter
from statistics import median
from time import perf_counter

import numpy as np

from popkin.config.stellar import StellarSettings, bind_stellar
from popkin.constants import period_to_sep


def cases(star_class):
    """Include both floating-point neighbours of each metallicity-dependent threshold."""
    for z in [*np.geomspace(0.0001, 0.03, 13).tolist(), 0.02, 0.004, 0.001]:
        critical = star_class(1, z, 1., 42, 13000., 4).zpars[1:6]
        hydrogen = np.unique(np.r_[
            np.geomspace(0.1, 150., 165), critical, np.nextafter(critical, 0.),
            np.nextafter(critical, np.inf), 0.35, 1., 1.25, 2.5, 8., 12., 20., 35., 55., 90., 100.,
        ])
        helium = np.unique(np.r_[
            np.geomspace(0.32, 100., 43), 0.35, 1., 2.25, 2.3, 3., 10., 35., 60., 65., 90., 135., 150.,
        ])
        for stage, masses in ((1, hydrogen), (7, helium)):
            for mass in masses.tolist():
                yield stage, z, mass
        for stage, mass in ((10, 0.25), (11, 0.7), (12, 1.2), (13, 1.4), (14, 7.)):
            yield stage, z, mass


def check_track(data):
    """Check numerical invariants without assuming continuity across physical events."""
    for name in data.dtype.names:
        if name != "event" and not name.startswith("v_kick") and not np.isfinite(data[name]).all():
            raise ValueError(f"Nonfinite {name}")
    time, mass, radius = data["time"], data["mass"], data["R"]
    if time[0] != 0. or time[-1] != 13000. or not np.isin(np.arange(0., 13001., 1000.), time).all():
        raise ValueError("Missing endpoint or Galactic age-window boundary")
    dt = np.diff(time)
    if (dt < 0.).any() or ((dt == 0.) & (data["event"][:-1] == b"None")).any():
        raise ValueError("Time reversed or stopped outside an event")
    if (mass < 0.).any() or (np.diff(mass) > 1.e-9).any():
        raise ValueError("Invalid mass evolution for an isolated star")
    if (radius <= 0.).any() or (data["L"] <= 0.).any():
        raise ValueError("Nonpositive radius or luminosity")
    for total, core, envelope in ((mass, data["M_core"], data["M_conv_env"]),
                                  (radius, data["R_core"], data["R_conv_env"])):
        if (core < 0.).any() or (envelope < 0.).any() or (core + envelope > total + 1.e-9).any():
            raise ValueError("Invalid core or convective layer")
    critical = 2. * np.pi * np.sqrt(mass * (period_to_sep / radius)**3)
    ratio = np.divide(data["spin"], critical, out=np.zeros_like(mass), where=critical > 0.)
    if (ratio < 0.).any() or (ratio > 1. + 1.e-12).any():
        raise ValueError("Spin outside the physical range")
    np.testing.assert_allclose(data["spin_ratio"], ratio, rtol=1.e-12, atol=1.e-14)


def validate(star_class):
    phases = Counter()
    rows = 0
    for count, (stage, z, mass) in enumerate(cases(star_class), 1):
        try:
            star = star_class(stage, z, mass, 42, 13000., 20000)
            star.evolve()
            check_track(star.data)
        except Exception as exc:
            raise RuntimeError(f"Failed at type={stage}, Z={z!r}, mass={mass!r}") from exc
        types = star.data["type"]
        changes = np.flatnonzero(np.diff(types))
        phases.update(zip(types[changes].tolist(), types[changes + 1].tolist()))
        rows += len(types)
    print(f"{count} tracks, {rows} rows, {len(phases)} distinct phase transitions")
    for (left, right), n in sorted(phases.items()):
        print(f"{left:2} -> {right:2}   {n:5}")


def benchmark(star_class, repeats):
    masses = np.geomspace(0.1, 150., 1024).tolist()
    z = (0.0001, 0.001, 0.004, 0.01, 0.02, 0.03)
    grid = [(1, z[i % len(z)], mass, i, 13000., 20000) for i, mass in enumerate(masses)]
    rates = []
    for _ in range(repeats):
        start = perf_counter()
        rows = 0
        for args in grid:
            star = star_class(*args)
            star.evolve()
            if star.data["time"][-1] != 13000.:
                raise RuntimeError(f"Truncated track for {args}")
            rows += len(star.data)
        elapsed = perf_counter() - start
        rates.append(len(grid) / elapsed)
        print(f"{rates[-1]:.1f} stars/s, {elapsed:.3f} s, {rows} rows")
    print(f"Median {median(rates):.1f} stars/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="Time evolution instead of checking the grid")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    bind_stellar(StellarSettings(jit_enabled=True))
    from popkin.stars import SingleStar

    start = perf_counter()
    SingleStar(1, 0.02, 1., 42, 13000., 20000).evolve()
    print(f"JIT warm-up {perf_counter() - start:.2f} s")
    if args.benchmark:
        benchmark(SingleStar, args.repeats)
    else:
        validate(SingleStar)
