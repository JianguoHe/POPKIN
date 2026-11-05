"""Stellar population models and initial parameter-space generation."""

from .stellarpop import StellarPopulationModel
from .binary import BinaryInitialConditions
from .triple import TripleInitialConditions
from .imf import (
    InitialMassFunction,
    imf_kroupa2002,
    imf_kroupa1993,
    imf_weisz2015,
)
from .parameter_space import (
    create_binary_star_parameter_space,
    create_single_star_parameter_space,
    create_triple_star_parameter_space,
)

__all__ = [
    "StellarPopulationModel",
    "BinaryInitialConditions",
    "TripleInitialConditions",
    "InitialMassFunction",
    "imf_kroupa2002",
    "imf_kroupa1993",
    "imf_weisz2015",
    "create_single_star_parameter_space",
    "create_binary_star_parameter_space",
    "create_triple_star_parameter_space",
]
