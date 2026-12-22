"""Convenience top-level namespace for ShellFF (`from shellff import ShellffCalculator, ShellffEngine`)."""
from __future__ import annotations

from microsolvation_playground import (
    ShellffCalculator,
    ShellffEngine,
    __version__,
    make_ase_calculator,
)

__all__ = [
    "__version__",
    "ShellffCalculator",
    "ShellffEngine",
    "make_ase_calculator",
]
