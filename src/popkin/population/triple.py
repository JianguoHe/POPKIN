"""Reserved initial-condition configuration for triple systems."""


class TripleInitialConditions:
    """Reserved distribution settings for hierarchical triple systems.

    Scheme names are stored for future use. None means that no distribution
    has been selected. Triple sampling and stability selection are not yet
    implemented; no orbital or mass-ratio model is inferred from these fields.
    """

    def __init__(
            self,
            *,
            inner_mass_ratio_scheme: str | None = None,
            outer_mass_ratio_scheme: str | None = None,
            inner_orbit_scheme: str | None = None,
            outer_orbit_scheme: str | None = None,
            inner_ecc_scheme: str | None = None,
            outer_ecc_scheme: str | None = None,
            inclination_scheme: str | None = None,
    ):
        self.inner_mass_ratio_scheme = inner_mass_ratio_scheme
        self.outer_mass_ratio_scheme = outer_mass_ratio_scheme
        self.inner_orbit_scheme = inner_orbit_scheme
        self.outer_orbit_scheme = outer_orbit_scheme
        self.inner_ecc_scheme = inner_ecc_scheme
        self.outer_ecc_scheme = outer_ecc_scheme
        self.inclination_scheme = inclination_scheme


__all__ = ["TripleInitialConditions"]
