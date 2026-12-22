"""ShellFF universal polarizable force field & local microsolvation playground."""
__version__ = "0.3.0"
__all__ = ["__version__", "ShellffCalculator", "ShellffEngine", "make_ase_calculator"]


def __getattr__(name: str):
    if name in ("ShellffCalculator", "ShellffEngine", "make_ase_calculator"):
        from .engines import shellff as _sf

        return getattr(_sf, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
