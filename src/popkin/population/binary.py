"""Initial distribution settings for binary systems."""

from ..config import POPBINConfig


class BinaryInitialConditions:
    """Distribution models used to generate initial binary parameters.

    Sampling ranges, grid sizes, and random seeds are supplied to the
    parameter-space builder rather than stored in this object.
    """

    def __init__(
            self,
            mass_ratio_scheme: str = POPBINConfig.binary_mass_ratio_scheme,
            orbit_scheme: str = POPBINConfig.binary_orbit_scheme,
            ecc_scheme: str = POPBINConfig.binary_ecc_scheme,
    ):
        if mass_ratio_scheme != "uniform":
            raise ValueError("mass_ratio_scheme currently supports only 'uniform'")
        if orbit_scheme not in {"sana2012", "hurley2002"}:
            raise ValueError("orbit_scheme must be 'sana2012' or 'hurley2002'")
        if ecc_scheme not in {"zero", "uniform", "thermal"}:
            raise ValueError("ecc_scheme must be 'zero', 'uniform', or 'thermal'")

        self.mass_ratio_scheme = mass_ratio_scheme
        self.orbit_scheme = orbit_scheme
        self.ecc_scheme = ecc_scheme


__all__ = ["BinaryInitialConditions"]
