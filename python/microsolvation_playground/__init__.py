"""ShellFF universal polarizable force field & local microsolvation playground."""
__version__ = "0.3.0"
__all__ = [
    "__version__",
    "ShellffCalculator",
    "ShellffConfig",
    "ShellffEngine",
    "ShellffMD",
    "cuda_device_count",
    "cuda_is_available",
    "make_ase_calculator",
]


def __getattr__(name: str):
    if name in (
        "ShellffCalculator",
        "ShellffConfig",
        "ShellffEngine",
        "cuda_device_count",
        "cuda_is_available",
        "make_ase_calculator",
    ):
        from .engines import shellff as _sf

        return getattr(_sf, name)
    if name == "ShellffMD":
        from shellff.md import ShellffMD

        return ShellffMD
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
