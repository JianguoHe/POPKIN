"""Basic physical relations for stellar remnants."""

import numpy as np

from popkin.config import EvolutionConfig


def estimate_white_dwarf_radius(m):
    """Estimate the white-dwarf radius with a simple mass-radius relation."""
    chandrasekhar_mass = EvolutionConfig.chandrasekhar_mass
    return 0.0115 * np.sqrt((chandrasekhar_mass / m) ** (2 / 3) - (m / chandrasekhar_mass) ** (2 / 3))


__all__ = ["estimate_white_dwarf_radius"]
