"""Milky Way stellar birth components and their formation histories.

The disk components describe low- and high-alpha populations. Their age
histories may overlap; their kinematics and birth-radius distributions are
configured separately in ``model_defaults.milky_way_disk_qdf_parameters`` and
``model_defaults.milky_way_birth_radial_fractions``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from popkin.config import model_defaults


class StellarComponent:
    """A Galactic stellar population with a star-formation history."""

    def __init__(self, name: str, *, tau_min: float, tau_max: float,
                 present_mass: float | None = None):
        self.name = name
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.present_mass = None if present_mass is None else float(present_mass)

    @property
    def formed_mass(self) -> float:
        """Total initial stellar mass formed in this component [Msun]."""
        raise NotImplementedError

    def sfr(self, tau: float | np.ndarray) -> float | np.ndarray:
        """Return the star-formation rate [Msun/yr] at lookback time ``tau``."""
        raise NotImplementedError

    @property
    def info(self) -> dict[str, Any]:
        details = {
            "name": self.name,
            "formed_mass": f"{self.formed_mass:.3e} Msun",
            "formation_time_range": f"{self.tau_min:.2f}-{self.tau_max:.2f} Gyr",
            "type": self.__class__.__name__,
        }
        if self.present_mass is not None:
            details["present_mass"] = f"{self.present_mass:.3e} Msun"
        return details


BULGE_DONOR_AGES_GYR = (12.0, 13.0)
BULGE_DONOR_SEQUENCE = "high_alpha_disk"
BULGE_DONOR_DISK_EPOCH = (11.0, 13.0)


class _BinnedPopulation(StellarComponent):
    """A piecewise constant formation history in lookback time."""

    def __init__(self, name, edges, rates):
        self._set_history(name, edges, rates)

    def _set_history(self, name, edges, rates):
        edges = np.asarray(edges, dtype=float)
        rates = np.asarray(rates, dtype=float)
        if (edges.ndim != 1 or len(edges) < 2 or rates.shape != (len(edges) - 1,)
                or np.any(~np.isfinite(edges)) or np.any(np.diff(edges) <= 0)
                or np.any(~np.isfinite(rates)) or np.any(rates < 0)):
            raise ValueError(f"Invalid SFR table for {name}")
        self._tau_edges = edges.copy()
        self._sfr_bins = rates.copy()
        nonzero = np.flatnonzero(rates > 0)
        tau_min = edges[nonzero[0]] if nonzero.size else edges[0]
        tau_max = edges[nonzero[-1] + 1] if nonzero.size else edges[-1]
        super().__init__(name, tau_min=tau_min, tau_max=tau_max)
        self._formed_mass = float(np.dot(rates, np.diff(edges)) * 1e9)

    @property
    def formed_mass(self) -> float:
        return self._formed_mass

    @property
    def tau_edges(self) -> np.ndarray:
        return self._tau_edges.copy()

    @property
    def sfr_bins(self) -> np.ndarray:
        return self._sfr_bins.copy()

    def sfr(self, tau: float | np.ndarray) -> float | np.ndarray:
        """Return the SFR in Msun/yr; interior edges belong to the older bin."""
        values = np.asarray(tau, dtype=float)
        result = np.zeros(values.shape, dtype=float)
        valid = np.isfinite(values) & (values >= self._tau_edges[0]) & (values <= self._tau_edges[-1])
        if np.any(valid):
            indices = np.searchsorted(self._tau_edges, values[valid], side="right") - 1
            result[valid] = self._sfr_bins[np.minimum(indices, len(self._sfr_bins) - 1)]
        return float(result) if result.ndim == 0 else result


class DiskPopulation(_BinnedPopulation):
    """A low- or high-alpha disk sequence with the tabulated birth history."""

    def __init__(self, sequence: str, sfr_bins=None):
        if sequence not in ("low_alpha_disk", "high_alpha_disk"):
            raise ValueError("sequence must be 'low_alpha_disk' or 'high_alpha_disk'")
        self.sequence = sequence
        if sfr_bins is None:
            sfr_bins = model_defaults.milky_way_disk_sfr_msun_per_year[sequence]
        super().__init__(sequence, model_defaults.milky_way_sfh_edges_gyr, sfr_bins)

    def _transfer_to_bulge(self, mass_fraction):
        """Remove a fraction of the donor bin and return its central population."""
        lo, hi = BULGE_DONOR_AGES_GYR
        interior = self._tau_edges[(self._tau_edges > lo) & (self._tau_edges < hi)]
        bulge_edges = np.r_[lo, interior, hi]
        if mass_fraction == 0:
            return Bulge(bulge_edges, np.zeros(len(bulge_edges) - 1))
        if self.sequence != BULGE_DONOR_SEQUENCE or not self._tau_edges[0] <= lo < hi <= self._tau_edges[-1]:
            raise ValueError("The bulge transfer requires high-alpha SFH coverage from 12 to 13 Gyr")
        edges = np.union1d(self._tau_edges, bulge_edges)
        rates = self.sfr(edges[:-1])
        inside = (edges[:-1] >= lo) & (edges[1:] <= hi)
        removed = rates[inside] * mass_fraction
        rates[inside] -= removed
        self._set_history(self.sequence, edges, rates)
        return Bulge(bulge_edges, removed)


class Bulge(_BinnedPopulation):
    """Old, hot central tracer with formation mass transferred from the disk."""

    sequence = BULGE_DONOR_SEQUENCE

    def __init__(self, edges, rates):
        super().__init__("bulge", edges, rates)
