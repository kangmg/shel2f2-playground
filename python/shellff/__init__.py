"""Convenience top-level namespace for ShellFF (`from shellff import ShellffCalculator, ShellffEngine, fit_solid_overlay`)."""
from __future__ import annotations

from microsolvation_playground import (
    ShellffCalculator,
    ShellffEngine,
    __version__,
    make_ase_calculator,
)
from .solid_fit import SolidFrame, fit_solid_overlay, save_overlay

__all__ = [
    "__version__",
    "ShellffCalculator",
    "ShellffEngine",
    "SolidFrame",
    "fit_solid_overlay",
    "make_ase_calculator",
    "save_overlay",
]
