"""Numba decorators selected once before the evolution classes are defined."""

from numba import njit
from numba.experimental import jitclass

from popkin.config.stellar import bind_stellar

jit_enabled = bind_stellar().jit_enabled


def conditional_njit(func):
    """Apply njit only when jit_enabled is true."""
    return njit(func) if jit_enabled else func


def conditional_jitclass(spec):
    """Apply jitclass only when jit_enabled is true."""
    def decorator(cls):
        return jitclass(spec)(cls) if jit_enabled else cls

    return decorator
