"""Convenience top-level namespace for ShellFF.

Provides the unified public API:
``ShellffCalculator``, ``ShellffEngine``, ``ShellffMD``, ``ShellffConfig``,
``cuda_is_available``, ``cuda_device_count``, and solid-interface overlay tools.
"""
from __future__ import annotations

from microsolvation_playground import (
    ShellffCalculator,
    ShellffConfig,
    ShellffEngine,
    __version__,
    cuda_device_count,
    cuda_is_available,
    make_ase_calculator,
)
from .md import ShellffCudaMD, ShellffMD, ShellffRESPA
from .solid_fit import SolidFrame, build_interface_overlay_template, fit_solid_overlay, save_overlay

__all__ = [
    "__version__",
    "ShellffCalculator",
    "ShellffConfig",
    "ShellffCudaMD",
    "ShellffEngine",
    "ShellffMD",
    "ShellffRESPA",
    "SolidFrame",
    "build_interface_overlay_template",
    "cuda_device_count",
    "cuda_is_available",
    "fit_solid_overlay",
    "make_ase_calculator",
    "save_overlay",
]
