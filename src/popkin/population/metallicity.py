"""Metallicity batches, catalogue names and stellar fit limits."""

from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np

from popkin.config.model_defaults import (
    metallicity_range_for_pop, population_evolution_Z_min, population_evolution_Z_max,
)


def get_metallicity_str(z):
    """Convert metallicity value to filename suffix

    Examples:
        0.02  -> 'Z002'
        0.009 -> 'Z0009'
        0.0001 -> 'Z00001'
    """
    s = f"{z:.9f}".rstrip('0')
    num = s[2:]
    return f"Z0{num}"


def population_output_name(filename, environment, Z):
    """Use a suffix for discrete metallicity batches only."""
    if environment in {"milky_way", "cosmos"} and Z is None:
        return filename
    return f"{filename}_{get_metallicity_str(Z)}"


def _valid_metallicity(z):
    return isinstance(z, Real) and not isinstance(z, (bool, np.bool_)) and 0 < z < 1


@dataclass(frozen=True)
class PopulationMetallicityBatch:
    """One population-synthesis run at continuous or fixed metallicity."""

    mode: Literal["continuous", "fixed", "discrete"]
    value: float | None = None
    bounds: tuple[float, float] | None = None

    def __post_init__(self):
        if self.mode == "continuous":
            if self.value is not None or self.bounds is None:
                raise ValueError("continuous batches require bounds and no fixed value")
        elif self.mode in {"fixed", "discrete"}:
            if self.value is None or self.bounds is not None:
                raise ValueError(f"{self.mode} batches require one value and no bounds")
        else:
            raise ValueError(f"unsupported metallicity batch mode: {self.mode}")

    @property
    def label(self):
        if self.mode == "continuous":
            return "continuous Z"
        return f"Z={self.value}"


@dataclass(frozen=True)
class PopulationMetallicityPlan:
    """Validated metallicity mode and its batches for POPSIN/POPBIN."""

    mode: Literal["continuous", "fixed", "discrete"]
    bounds: tuple[float, float] | None = None
    values: tuple[float, ...] = ()

    def __post_init__(self):
        if self.mode == "continuous":
            if self.bounds is None or self.values:
                raise ValueError("continuous plans require bounds and no fixed values")
        elif self.mode == "fixed":
            if self.bounds is not None or len(self.values) != 1:
                raise ValueError("fixed plans require exactly one value and no bounds")
        elif self.mode == "discrete":
            if self.bounds is not None or not self.values:
                raise ValueError("discrete plans require one or more values and no bounds")
        else:
            raise ValueError(f"unsupported population metallicity mode: {self.mode}")

    @property
    def setting(self):
        """Bounds for continuous sampling, or the value of a single fixed batch."""
        if self.mode == "continuous":
            return self.bounds
        if self.mode == "fixed":
            return self.values[0]
        return None

    @property
    def batches(self):
        """Return explicit run descriptors, with no None-as-mode sentinel."""
        if self.mode == "continuous":
            return (PopulationMetallicityBatch("continuous", bounds=self.bounds),)
        return tuple(
            PopulationMetallicityBatch(self.mode, value=value)
            for value in self.values
        )

    @property
    def description(self):
        if self.mode == "continuous":
            return f"continuous Z in {self.bounds}"
        if self.mode == "fixed":
            return f"fixed Z={self.values[0]}"
        return f"discrete Z tracks={self.values}"


def population_metallicity_setup(environment, metallicity=None):
    """Resolve the selected environment's Z values into evolution batches."""
    if environment not in metallicity_range_for_pop:
        raise ValueError(f"Unknown population environment: {environment!r}")
    setting = metallicity_range_for_pop[environment] if metallicity is None else metallicity
    config_key = f"metallicity for environment={environment!r}"
    if environment in ("milky_way", "cosmos"):
        if (isinstance(setting, tuple) and len(setting) == 2
                and all(map(_valid_metallicity, setting)) and setting[0] < setting[1]):
            return PopulationMetallicityPlan(
                mode="continuous", bounds=tuple(map(float, setting)),
            )
        raise ValueError(f"{config_key} must give an increasing (Z_min, Z_max) tuple in (0, 1)")

    values = setting if isinstance(setting, list) else [setting]
    if not values or not all(map(_valid_metallicity, values)):
        raise ValueError(f"{config_key} must give a fixed Z or a nonempty list of Z values in (0, 1)")
    values = [float(z) for z in values]
    if len({get_metallicity_str(z) for z in values}) != len(values):
        raise ValueError(f"Metallicities in {config_key} must have distinct output file suffixes")
    if isinstance(setting, list):
        return PopulationMetallicityPlan(mode="discrete", values=tuple(values))
    return PopulationMetallicityPlan(mode="fixed", values=(values[0],))


def population_track_metallicities(index, fixed_Z, enrichment_samples):
    """Resolve one track's birth/evolution Z and its sampling density.

    ``enrichment_samples`` is ``(Z_birth_by_system, proposal_pdf_by_system)``;
    when absent, every system uses the batch's ``fixed_Z``.
    """
    if enrichment_samples is None:
        Z_birth, proposal_pdf = fixed_Z, None
    else:
        Z_birth = float(enrichment_samples[0][index])
        proposal_pdf = float(enrichment_samples[1][index])

    evolution_Z = min(max(Z_birth, population_evolution_Z_min), population_evolution_Z_max)
    return Z_birth, evolution_Z, proposal_pdf


def calculate_metallicity_from_feh(fe_h):
    """Calculate metallicity Z from [Fe/H] following Bertelli et al. (1994)."""
    return 10 ** (0.977 * fe_h - 1.699)
