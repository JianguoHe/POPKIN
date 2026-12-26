"""Bind physics and compilation together before any stellar kernels load."""

from dataclasses import dataclass, field

from .controls_default import EvolutionConfig


@dataclass(frozen=True)
class StellarSettings:
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    jit_enabled: bool = False


_bound: StellarSettings | None = None


def check_stellar(requested: StellarSettings) -> None:
    """Reject a conflict without binding a run that may still fail preflight."""
    if _bound is not None and requested != _bound:
        change = (f"jit_enabled is already {_bound.jit_enabled}, requested {requested.jit_enabled}"
                  if requested.jit_enabled != _bound.jit_enabled else "Stellar physics is already bound")
        raise RuntimeError(
            f"{change} in this process. "
            "Start a fresh Python process and call run() before importing the stellar models."
        )


def bind_stellar(requested: StellarSettings | None = None) -> StellarSettings:
    """Use the run's settings, or uncompiled defaults on a direct model import."""
    global _bound
    if _bound is None:
        _bound = requested if requested is not None else StellarSettings()
    elif requested is not None:
        check_stellar(requested)
    return _bound
