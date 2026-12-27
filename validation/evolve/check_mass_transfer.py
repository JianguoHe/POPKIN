"""Probe the timestep sensitivity of the AIC channel in POPBIN system 8324."""

import argparse

import numpy as np

from popkin.stars import BinaryStar, SingleStar
from popkin.stars._parameters import ecsn_core_mass_threshold


def check_track(factor):
    """Tighten three step proposals without changing the fitted physics or event rules."""
    class Star(SingleStar):
        def _phase_timestep_myr(self):
            dt = super()._phase_timestep_myr()
            return dt / factor if self.type < 10 else dt

    class Binary(BinaryStar):
        def _limit_orbital_change(self):
            if self.jdot_gr < 0.:
                self.dt = min(self.dt, (0.002 / factor) * self.jorb / -self.jdot_gr)
            if self.state == "semidetached":
                for star in (self.star1, self.star2):
                    if star.mdot != 0.:
                        self.dt = min(self.dt, (0.005 / factor) * star.mass / abs(star.mdot))
            super()._limit_orbital_change()

    z = 0.019124753240980726
    limits = dict(index=8324, max_evolution_time_myr=6000., max_evolution_steps=20000 * factor)
    primary = Star(1, z, 9.257050616570917, **limits)
    secondary = Star(1, z, 4.230681629687624, **limits)
    binary = Binary(primary, secondary, period=6.689126884576987, **limits)
    binary.evolve()
    rows = binary.data
    if rows[-1]["time"] != 6000. or (primary.type, secondary.type) != (13, 11):
        raise ValueError(f"Unexpected endpoint at refinement {factor}")
    collapse, = np.flatnonzero(primary.data["event"] == b"AIC")
    transfer = (rows["state"] == b"semidetached") & (rows["type1"] == 12) & (rows["type2"] == 11)
    start = rows[np.flatnonzero(transfer)[0]]
    last = primary.data[collapse - 1]
    dt = (rows[collapse]["time"] - last["time"]) * 1.e6
    excess = last["mass"] + last["mdot"] * dt - ecsn_core_mass_threshold
    print(f"{factor:6d} {len(rows):8d} {start['m1']:13.8f} {start['time']:13.3f}"
          f" {rows[collapse]['time']:12.3f} {excess:12.3e} {rows[-1]['ecc']:10.6f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", nargs="+", type=int, default=[1, 2, 4, 8])
    args = parser.parse_args()
    if min(args.factors) < 1:
        parser.error("Each refinement factor must be a positive integer")
    print("factor     rows    M_ONe (Msun)    start (Myr)    AIC (Myr)   dM (Msun)    final e")
    for factor in args.factors:
        check_track(factor)
