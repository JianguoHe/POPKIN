"""Public POPKIN simulation API. Stellar kernels load when a run starts."""

from .config import BSEConfig, EvolutionConfig, MilkyWayConfig, POPBINConfig, POPSINConfig, SSEConfig
from .config.reference import describe, search
from .drivers.workspace import run

__version__ = "1.0.0"
__all__ = ["run", "describe", "search", "SSEConfig", "BSEConfig", "POPSINConfig", "POPBINConfig", "EvolutionConfig", "MilkyWayConfig"]
