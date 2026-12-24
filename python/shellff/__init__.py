"""Convenience top-level namespace for ShellFF (`from shellff import ShellffCalculator, ShellffEngine, fit_solid_overlay`)."""
from __future__ import annotations

from microsolvation_playground import (
    ShellffCalculator,
    ShellffEngine,
    __version__,
    make_ase_calculator,
)
from .solid_fit import SolidFrame, build_interface_overlay_template, fit_solid_overlay, save_overlay

__all__ = [
    "__version__",
    "ShellffCalculator",
    "ShellffEngine",
    "SolidFrame",
    "build_interface_overlay_template",
    "fit_solid_overlay",
    "make_ase_calculator",
    "save_overlay",
]
