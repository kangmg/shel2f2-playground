"""Unified configuration, device resolution, and mode presets for ShellFF."""
from __future__ import annotations

import difflib
import math
import warnings
from dataclasses import asdict, dataclass, fields
from operator import index as _op_index
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# CUDA device inspection helpers
# ---------------------------------------------------------------------------

def cuda_device_count() -> int:
    """Return the number of visible CUDA devices (0 on CPU-only builds or without GPUs)."""
    try:
        import msp_core
    except ImportError:
        return 0
    fn = getattr(msp_core, "cuda_device_count", None)
    if fn is None:
        return 0
    return int(fn())


def cuda_is_available() -> bool:
    """Return True if ShellFF was built with CUDA support and at least one GPU is visible."""
    try:
        import msp_core
    except ImportError:
        return False
    fn = getattr(msp_core, "cuda_is_available", None)
    if fn is None:
        return False
    return bool(fn())


# ---------------------------------------------------------------------------
# Normalization & validation helpers
# ---------------------------------------------------------------------------

VALID_MODES = ("accurate", "default", "standard", "fast", "turbo")
CANONICAL_MODES = ("accurate", "default", "fast", "turbo")
VALID_PRECISIONS = ("fp64", "mixed")
VALID_PBC_METHODS = ("direct", "spme")
VALID_FAR_FIELDS = ("exact", "fmm", "cutoff")

_ASE_FS = 0.09822694788464063  # fallback if ASE is not installed
_BOHR_TO_ANGSTROM = 0.529177210903
_RC_18_BOHR = 18.0 * _BOHR_TO_ANGSTROM  # ~9.525 A
_RC_24_BOHR = 24.0 * _BOHR_TO_ANGSTROM  # ~12.70 A
_RC_16_BOHR = 16.0 * _BOHR_TO_ANGSTROM  # ~8.47 A
_RC_22_BOHR = 22.0 * _BOHR_TO_ANGSTROM  # ~11.64 A
_RC_12_BOHR = 12.0 * _BOHR_TO_ANGSTROM  # ~6.35 A


def _ase_fs() -> float:
    try:
        from ase import units

        return float(units.fs)
    except ImportError:
        return _ASE_FS


def _suggest(name: str, allowed: tuple[str, ...] | list[str] | set[str]) -> str:
    matches = difflib.get_close_matches(name, list(allowed), n=1, cutoff=0.5)
    return f"; did you mean {matches[0]!r}?" if matches else ""


def reject_unknown_kwargs(kwargs: dict[str, Any], allowed: set[str] | tuple[str, ...], owner: str) -> None:
    allowed_set = set(allowed)
    for bad in kwargs:
        if bad not in allowed_set:
            hint = _suggest(bad, allowed_set)
            raise TypeError(f"{owner} got an unexpected keyword argument {bad!r}{hint}")


def normalize_mode(mode: str) -> str:
    if not isinstance(mode, str):
        raise ValueError(f"mode must be a string in {VALID_MODES}, got {type(mode).__name__}")
    key = mode.strip().lower()
    if key == "standard":
        return "default"
    if key not in CANONICAL_MODES:
        hint = _suggest(key, VALID_MODES)
        raise ValueError(f"unknown mode {mode!r} (expected one of 'accurate', 'default', 'fast', 'turbo'){hint}")
    return key


def parse_device(device: str) -> tuple[str, int | None]:
    """Parse ``'auto' | 'cpu' | 'cuda' | 'cuda:N'`` into ``(kind, index_or_none)``."""
    if not isinstance(device, str):
        raise ValueError(f"device must be a string ('auto', 'cpu', 'cuda', or 'cuda:N'), got {type(device).__name__}")
    s = device.strip().lower()
    if s == "auto":
        return ("auto", None)
    if s == "cpu":
        return ("cpu", None)
    if s == "cuda":
        return ("cuda", 0)
    if s.startswith("cuda:"):
        idx_str = s[5:]
        if not idx_str.isdigit():
            raise ValueError(
                f"invalid device {device!r}; expected 'cuda:N' with a non-negative integer N"
            )
        return ("cuda", int(idx_str))
    hint = _suggest(s, ("auto", "cpu", "cuda", "cuda:0"))
    raise ValueError(
        f"invalid device {device!r}; expected 'auto', 'cpu', 'cuda', or 'cuda:N'{hint}"
    )


def canonical_device(device: str) -> str:
    kind, idx = parse_device(device)
    if kind == "cuda":
        return f"cuda:{idx}"
    return kind


def validate_cuda_index(idx: int) -> None:
    count = cuda_device_count()
    if count <= 0:
        raise ValueError(
            f"CUDA device 'cuda:{idx}' requested, but no CUDA device is available "
            "(build with cuda-skip-miri and ensure a GPU is visible)"
        )
    if idx < 0 or idx >= count:
        raise ValueError(
            f"CUDA device 'cuda:{idx}' is out of range (available devices: 0..{count - 1})"
        )


def normalize_precision(precision: str | None) -> str | None:
    if precision is None:
        return None
    if not isinstance(precision, str):
        raise ValueError(f"precision must be 'fp64', 'mixed', or None, got {type(precision).__name__}")
    key = precision.strip().lower()
    if key in ("fp64", "double", "float64"):
        return "fp64"
    if key in ("mixed", "fp32", "float32"):
        return "mixed"
    hint = _suggest(key, VALID_PRECISIONS)
    raise ValueError(f"unknown precision {precision!r}; expected 'fp64' or 'mixed'{hint}")


def normalize_pbc_method(pbc_method: str | None) -> str | None:
    if pbc_method is None:
        return None
    if not isinstance(pbc_method, str):
        raise ValueError(f"pbc_method must be 'direct', 'spme', or None, got {type(pbc_method).__name__}")
    key = pbc_method.strip().lower()
    if key in ("direct", "exact"):
        return "direct"
    if key in ("spme", "pme"):
        return "spme"
    hint = _suggest(key, VALID_PBC_METHODS)
    raise ValueError(f"unknown pbc_method {pbc_method!r}; expected 'direct' or 'spme'{hint}")


def normalize_far_field(far_field: str | None) -> str | None:
    if far_field is None:
        return None
    if not isinstance(far_field, str):
        raise ValueError(f"far_field must be 'exact', 'fmm', 'cutoff', or None, got {type(far_field).__name__}")
    key = far_field.strip().lower()
    if key == "exact":
        return "exact"
    if key in ("fmm", "tree"):
        return "fmm"
    if key in ("cutoff", "wolf"):
        return "cutoff"
    hint = _suggest(key, VALID_FAR_FIELDS)
    raise ValueError(f"unknown far_field {far_field!r}; expected 'exact', 'fmm', or 'cutoff'{hint}")


def normalize_slab_axis(slab_axis: int | str | None) -> int | None:
    if slab_axis is None:
        return None
    if isinstance(slab_axis, bool):
        raise ValueError("slab_axis must be None, 0/1/2, or 'x'/'y'/'z' (not bool)")
    if isinstance(slab_axis, (int, np.integer)):
        iv = int(slab_axis)
        if iv in (0, 1, 2):
            return iv
        raise ValueError(f"slab_axis integer must be 0, 1, or 2, got {iv}")
    if isinstance(slab_axis, str):
        key = slab_axis.strip().lower()
        mapping = {"x": 0, "a": 0, "0": 0, "y": 1, "b": 1, "1": 1, "z": 2, "c": 2, "2": 2}
        if key in mapping:
            return mapping[key]
        raise ValueError(f"unknown slab_axis {slab_axis!r}; expected 0/1/2 or 'x'/'y'/'z'")
    raise ValueError("slab_axis must be None, 0/1/2, or 'x'/'y'/'z'")


def normalize_electric_field(electric_field: Any) -> tuple[float, float, float] | None:
    if electric_field is None:
        return None
    arr = np.asarray(electric_field, dtype=np.float64).reshape(-1)
    if arr.size != 3 or not np.all(np.isfinite(arr)):
        raise ValueError("electric_field must be a finite 3-vector in V/A")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _check_pos_float(name: str, val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a positive number, not bool")
    f = float(val)
    if not (math.isfinite(f) and f > 0.0):
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return f


def _check_nonneg_float(name: str, val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a nonnegative number, not bool")
    f = float(val)
    if not (math.isfinite(f) and f >= 0.0):
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return f


def _check_bool(name: str, val: Any) -> bool | None:
    if val is None:
        return None
    if not isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool or None, got {type(val).__name__}")
    return bool(val)


def _check_int(name: str, val: Any, *, lo: int | None = None, hi: int | None = None) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"{name} must be an integer, not bool")
    iv = _op_index(val)
    if lo is not None and iv < lo:
        raise ValueError(f"{name} must be >= {lo}, got {iv}")
    if hi is not None and iv > hi:
        raise ValueError(f"{name} must be <= {hi}, got {iv}")
    return iv


def normalize_hmr_mass(val: Any) -> float | bool | None:
    """Normalize ``hmr_mass``: ``None`` = inherit, ``False``/``0`` = disable, ``>0`` = target H mass (amu)."""
    if val is None:
        return None
    if isinstance(val, bool):
        if val is False:
            return False
        raise ValueError("hmr_mass must be a positive float (amu), False/0 to disable, or None to inherit")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"hmr_mass must be finite and >= 0 (or False to disable), got {val!r}")
    if f == 0.0:
        return False
    return f


def parse_legacy_pbc_backend(pbc_backend: str) -> tuple[str, str]:
    """Parse deprecated ``pbc_backend`` into ``(device_str, precision_str)``."""
    if not isinstance(pbc_backend, str):
        raise ValueError("pbc_backend must be 'cpu', 'cuda', 'cuda:N', 'cuda-mixed', or 'cuda-mixed:N'")
    s = pbc_backend.strip().lower()
    if s == "cpu":
        return ("cpu", "fp64")
    if s == "cuda":
        return ("cuda:0", "fp64")
    if s == "cuda-mixed":
        return ("cuda:0", "mixed")
    if s.startswith("cuda:"):
        idx_str = s[5:]
        if not idx_str.isdigit():
            raise ValueError(f"invalid pbc_backend {pbc_backend!r}")
        return (f"cuda:{int(idx_str)}", "fp64")
    if s.startswith("cuda-mixed:"):
        idx_str = s[11:]
        if not idx_str.isdigit():
            raise ValueError(f"invalid pbc_backend {pbc_backend!r}")
        return (f"cuda:{int(idx_str)}", "mixed")
    raise ValueError(
        f"pbc_backend must be 'cpu', 'cuda', 'cuda:N', 'cuda-mixed', or 'cuda-mixed:N' (got {pbc_backend!r})"
    )


def format_rust_pbc_backend(resolved_device: str, precision: str) -> str:
    """Map resolved ``(device, precision)`` to the Rust ``msp_core`` ``pbc_backend`` string."""
    if resolved_device == "cpu":
        return "cpu"
    kind, idx = parse_device(resolved_device)
    assert kind == "cuda" and idx is not None
    if precision == "mixed":
        return f"cuda-mixed:{idx}"
    return f"cuda:{idx}"


def short_backend_label(resolved_device: str, precision: str) -> str:
    if resolved_device == "cpu":
        return "cpu"
    return "cuda-mixed" if precision == "mixed" else "cuda"


# ---------------------------------------------------------------------------
# Immutable ShellffConfig
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ShellffConfig:
    """Immutable configuration object for :class:`ShellffCalculator`, :class:`ShellffEngine`,
    and :class:`ShellffMD`.

    Fields left as ``None`` inherit from the selected ``mode`` preset when passed to a
    calculator, engine, or MD runner. The ``.config`` attribute on an initialized object
    returns a fully resolved ``ShellffConfig``.
    """

    device: str = "auto"
    mode: str = "default"
    precision: str | None = None

    # 3D PBC electrostatics & cutoffs
    pbc_method: str | None = None
    spme_order: int | None = None
    spme_grid_spacing: float | None = None
    ewald_tol: float | None = None
    r_cut_ewald: float | None = None
    r_cut_disp: float | None = None
    slab_axis: int | None = None
    electric_field: tuple[float, float, float] | None = None

    # Solver & 0D far-field
    pcg_tol: float | None = None
    warm_start_order: int | None = None
    tcg_steps: int | None = None
    far_field: str | None = None
    fmm_theta: float | None = None
    fmm_leaf_size: int | None = None
    cutoff_rcut: float | None = None
    cutoff_alpha: float | None = None
    charge_predict_tol: float | None = None

    # Extended-Lagrangian & MD
    xl_charge_tol: float | None = None
    xl_kappa: float | None = None
    timestep: float | None = None
    inner_steps: int | None = None
    water_predictor: bool | None = None
    fast_reciprocal: bool | None = None
    constrain_xh: bool | None = None
    hmr_mass: float | bool | None = None
    corrector_steps: int | None = None
    temperature_K: float | None = None
    friction: float | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "device", canonical_device(self.device))
        object.__setattr__(self, "mode", normalize_mode(self.mode))
        object.__setattr__(self, "precision", normalize_precision(self.precision))
        object.__setattr__(self, "pbc_method", normalize_pbc_method(self.pbc_method))
        spme_ord = _check_int("spme_order", self.spme_order)
        if spme_ord is not None and spme_ord not in (4, 6):
            raise ValueError(f"spme_order must be 4 or 6, got {spme_ord}")
        object.__setattr__(self, "spme_order", spme_ord)
        object.__setattr__(self, "spme_grid_spacing", _check_pos_float("spme_grid_spacing", self.spme_grid_spacing))
        etol = _check_pos_float("ewald_tol", self.ewald_tol)
        if etol is not None and etol >= 1.0:
            raise ValueError(f"ewald_tol must be in (0, 1), got {etol}")
        object.__setattr__(self, "ewald_tol", etol)
        object.__setattr__(self, "r_cut_ewald", _check_pos_float("r_cut_ewald", self.r_cut_ewald))
        object.__setattr__(self, "r_cut_disp", _check_pos_float("r_cut_disp", self.r_cut_disp))
        object.__setattr__(self, "slab_axis", normalize_slab_axis(self.slab_axis))
        object.__setattr__(self, "electric_field", normalize_electric_field(self.electric_field))

        object.__setattr__(self, "pcg_tol", _check_pos_float("pcg_tol", self.pcg_tol))
        object.__setattr__(self, "warm_start_order", _check_int("warm_start_order", self.warm_start_order, lo=1, hi=6))
        object.__setattr__(self, "tcg_steps", _check_int("tcg_steps", self.tcg_steps, lo=0))
        object.__setattr__(self, "far_field", normalize_far_field(self.far_field))
        theta = _check_pos_float("fmm_theta", self.fmm_theta)
        if theta is not None and theta >= 1.0:
            raise ValueError(f"fmm_theta must be in (0, 1), got {theta}")
        object.__setattr__(self, "fmm_theta", theta)
        object.__setattr__(self, "fmm_leaf_size", _check_int("fmm_leaf_size", self.fmm_leaf_size, lo=1))
        object.__setattr__(self, "cutoff_rcut", _check_pos_float("cutoff_rcut", self.cutoff_rcut))
        object.__setattr__(self, "cutoff_alpha", _check_nonneg_float("cutoff_alpha", self.cutoff_alpha))
        object.__setattr__(self, "charge_predict_tol", _check_pos_float("charge_predict_tol", self.charge_predict_tol))

        object.__setattr__(self, "xl_charge_tol", _check_pos_float("xl_charge_tol", self.xl_charge_tol))
        object.__setattr__(self, "xl_kappa", _check_pos_float("xl_kappa", self.xl_kappa))
        object.__setattr__(self, "timestep", _check_pos_float("timestep", self.timestep))
        object.__setattr__(self, "inner_steps", _check_int("inner_steps", self.inner_steps, lo=1))
        object.__setattr__(self, "water_predictor", _check_bool("water_predictor", self.water_predictor))
        object.__setattr__(self, "fast_reciprocal", _check_bool("fast_reciprocal", self.fast_reciprocal))
        object.__setattr__(self, "constrain_xh", _check_bool("constrain_xh", self.constrain_xh))
        object.__setattr__(self, "hmr_mass", normalize_hmr_mass(self.hmr_mass))
        object.__setattr__(self, "corrector_steps", _check_int("corrector_steps", self.corrector_steps, lo=0))
        object.__setattr__(self, "temperature_K", _check_nonneg_float("temperature_K", self.temperature_K))
        object.__setattr__(self, "friction", _check_nonneg_float("friction", self.friction))
        object.__setattr__(self, "seed", _check_int("seed", self.seed, lo=0))

        # Cross-field invariants valid even before preset resolution
        if self.device == "cpu" and self.precision == "mixed":
            raise ValueError("precision='mixed' is only supported on CUDA devices, not 'cpu'")
        if self.charge_predict_tol is not None and self.xl_charge_tol is not None:
            raise ValueError("choose either charge_predict_tol or xl_charge_tol, not both")
        if self.constrain_xh is True and self.inner_steps is not None and self.inner_steps > 1:
            raise ValueError("constrain_xh=True cannot be combined with inner_steps > 1")
        if self.water_predictor is True and self.inner_steps == 1:
            raise ValueError("water_predictor=True requires inner_steps > 1")

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary representation of all configuration fields."""
        return asdict(self)

    def replace(self, **overrides: Any) -> "ShellffConfig":
        """Return a new :class:`ShellffConfig` with selected fields replaced and validated."""
        reject_unknown_kwargs(overrides, CONFIG_FIELD_NAMES, "ShellffConfig.replace()")
        data = self.to_dict()
        data.update(overrides)
        return ShellffConfig(**data)

    @classmethod
    def from_mode(
        cls,
        mode: str = "default",
        *,
        device: str = "auto",
        target: str = "calculator",
        system_kind: str = "water",
        **overrides: Any,
    ) -> "ShellffConfig":
        """Build a resolved :class:`ShellffConfig` for a given ``mode`` preset.

        Parameters
        ----------
        mode:
            One of ``'accurate'``, ``'default'`` (alias ``'standard'``), ``'fast'``, ``'turbo'``.
        device:
            One of ``'auto'``, ``'cpu'``, ``'cuda'``, ``'cuda:N'``.
        target:
            ``'calculator'`` (also used for :class:`ShellffEngine`) or ``'md'``.
        system_kind:
            Used only when ``target='md'``: ``'water'``, ``'organic'``, or ``'pure_solid'``.
        """
        reject_unknown_kwargs(overrides, CONFIG_FIELD_NAMES - {"mode", "device"}, "ShellffConfig.from_mode()")
        m = normalize_mode(mode)
        dev = canonical_device(device)
        on_cuda = dev.startswith("cuda") or (dev == "auto" and cuda_is_available())
        resolved_dev = ("cuda:0" if on_cuda else "cpu") if dev == "auto" else dev
        if target in ("calculator", "engine"):
            base = calculator_preset(m, on_cuda=on_cuda)
            if m == "accurate" and not on_cuda and normalize_pbc_method(overrides.get("pbc_method")) == "spme":
                base = {
                    **base,
                    "ewald_tol": 1e-8,
                    "r_cut_ewald": _RC_16_BOHR,
                    "r_cut_disp": _RC_22_BOHR,
                }
            merged = {**base, "device": resolved_dev, "mode": m}
            for k, v in overrides.items():
                if v is not None:
                    merged[k] = v
            if merged.get("hmr_mass") is False:
                merged["hmr_mass"] = None
            return cls(**merged)
        if target == "md":
            base = md_preset(m, system_kind=system_kind, use_cuda_md=on_cuda, on_cuda=on_cuda, can_respa=True)
            merged = {**base, "device": resolved_dev, "mode": m}
            for k, v in overrides.items():
                if v is not None:
                    merged[k] = v
            if merged.get("hmr_mass") is False:
                merged["hmr_mass"] = None
            if merged.get("inner_steps") == 1 and merged.get("water_predictor") is True:
                if overrides.get("water_predictor") is not True:
                    merged["water_predictor"] = False
            return cls(**merged)
        raise ValueError(f"target must be 'calculator', 'engine', or 'md', got {target!r}")


CONFIG_FIELD_NAMES: set[str] = {f.name for f in fields(ShellffConfig)}

CALCULATOR_OVERRIDE_KEYS: set[str] = {
    "precision",
    "pbc_method",
    "spme_order",
    "spme_grid_spacing",
    "ewald_tol",
    "r_cut_ewald",
    "r_cut_disp",
    "slab_axis",
    "electric_field",
    "pcg_tol",
    "warm_start_order",
    "tcg_steps",
    "far_field",
    "fmm_theta",
    "fmm_leaf_size",
    "cutoff_rcut",
    "cutoff_alpha",
    "charge_predict_tol",
    "xl_charge_tol",
    "xl_kappa",
}

MD_OVERRIDE_KEYS: set[str] = {
    "precision",
    "pbc_method",
    "spme_order",
    "spme_grid_spacing",
    "ewald_tol",
    "r_cut_ewald",
    "r_cut_disp",
    "slab_axis",
    "electric_field",
    "pcg_tol",
    "warm_start_order",
    "tcg_steps",
    "far_field",
    "fmm_theta",
    "fmm_leaf_size",
    "cutoff_rcut",
    "cutoff_alpha",
    "xl_charge_tol",
    "xl_kappa",
    "timestep",
    "inner_steps",
    "water_predictor",
    "fast_reciprocal",
    "constrain_xh",
    "hmr_mass",
    "corrector_steps",
    "temperature_K",
    "friction",
    "seed",
}


# ---------------------------------------------------------------------------
# Preset tables
# ---------------------------------------------------------------------------

def calculator_preset(mode: str, *, on_cuda: bool) -> dict[str, Any]:
    """Return concrete preset parameters for single-point / optimization evaluation."""
    m = normalize_mode(mode)
    if m == "accurate":
        if on_cuda:
            return {
                "precision": "fp64",
                "pbc_method": "spme",
                "spme_order": 6,
                "spme_grid_spacing": 0.45,
                "ewald_tol": 1e-8,
                "r_cut_ewald": _RC_16_BOHR,
                "r_cut_disp": _RC_22_BOHR,
                "pcg_tol": 1e-10,
                "warm_start_order": 1,
                "tcg_steps": 0,
                "far_field": "exact",
            }
        return {
            "precision": "fp64",
            "pbc_method": "direct",
            "spme_order": 6,
            "spme_grid_spacing": 0.45,
            "ewald_tol": 1e-10,
            "r_cut_ewald": _RC_18_BOHR,
            "r_cut_disp": _RC_24_BOHR,
            "pcg_tol": 1e-12,
            "warm_start_order": 1,
            "tcg_steps": 0,
            "far_field": "exact",
        }
    if m == "default":
        return {
            "precision": "mixed" if on_cuda else "fp64",
            "pbc_method": "spme",
            "spme_order": 6,
            "spme_grid_spacing": 0.65,
            "ewald_tol": 1e-8,
            "r_cut_ewald": _RC_16_BOHR,
            "r_cut_disp": _RC_22_BOHR,
            "pcg_tol": 1e-10,
            "warm_start_order": 4,
            "tcg_steps": 0,
            "far_field": "exact",
        }
    if m == "fast":
        return {
            "precision": "mixed" if on_cuda else "fp64",
            "pbc_method": "spme",
            "spme_order": 4,
            "spme_grid_spacing": 0.65,
            "ewald_tol": 1e-8,
            "r_cut_ewald": _RC_12_BOHR,
            "r_cut_disp": _RC_16_BOHR,
            "pcg_tol": 1e-9,
            "warm_start_order": 4,
            "tcg_steps": 0,
            "far_field": "fmm",
            "fmm_theta": 0.45,
            "fmm_leaf_size": 32,
        }
    if m == "turbo":
        return {
            "precision": "mixed" if on_cuda else "fp64",
            "pbc_method": "spme",
            "spme_order": 4,
            "spme_grid_spacing": 0.80,
            "ewald_tol": 1e-8,
            "r_cut_ewald": _RC_12_BOHR,
            "r_cut_disp": _RC_12_BOHR,
            "pcg_tol": 1e-7,
            "warm_start_order": 4,
            "tcg_steps": 0,
            "far_field": "cutoff",
            "cutoff_rcut": 12.0,
            "cutoff_alpha": 0.25,
        }
    raise AssertionError(f"unhandled mode {m!r}")


def md_preset(
    mode: str,
    *,
    system_kind: str,
    use_cuda_md: bool,
    on_cuda: bool,
    can_respa: bool,
    hmr_safe: bool = True,
) -> dict[str, Any]:
    """Return concrete preset parameters for :class:`ShellffMD`.

    ``system_kind`` is one of ``'water'`` (water / ions / solid+water), ``'organic'``
    (general covalent organic molecules / mixtures), or ``'pure_solid'`` (bond-free
    monatomic solids / ions with no molecules).
    """
    m = normalize_mode(mode)
    fs = _ase_fs()
    if system_kind not in ("water", "organic", "pure_solid"):
        raise ValueError(f"unknown system_kind {system_kind!r}")

    if use_cuda_md:
        # Exact GPU-resident presets
        if m == "accurate":
            return {
                "precision": "fp64",
                "pbc_method": "spme",
                "spme_order": 6,
                "spme_grid_spacing": 0.45,
                "ewald_tol": 1e-8,
                "r_cut_ewald": _RC_16_BOHR,
                "r_cut_disp": _RC_22_BOHR,
                "pcg_tol": 1e-10,
                "xl_charge_tol": 1e-3,
                "xl_kappa": 0.8,
                "timestep": 0.25 * fs,
                "inner_steps": 1,
                "water_predictor": False,
                "fast_reciprocal": False,
                "constrain_xh": False,
                "hmr_mass": None,
                "corrector_steps": 0,
                "seed": 0,
            }
        if m == "default":
            base = {
                "precision": "mixed",
                "pbc_method": "spme",
                "spme_order": 6,
                "spme_grid_spacing": 0.65,
                "ewald_tol": 1e-8,
                "r_cut_ewald": _RC_16_BOHR,
                "r_cut_disp": _RC_22_BOHR,
                "pcg_tol": 1e-10,
                "xl_kappa": 0.8,
                "fast_reciprocal": False,
                "constrain_xh": False,
                "hmr_mass": None,
                "seed": 0,
            }
            if system_kind == "water":
                base.update(
                    timestep=0.50 * fs,
                    inner_steps=2,
                    water_predictor=True,
                    xl_charge_tol=1e-3,
                    corrector_steps=0,
                )
            elif system_kind == "organic":
                base.update(
                    timestep=0.75 * fs,
                    inner_steps=3,
                    water_predictor=False,
                    xl_charge_tol=3e-3,
                    corrector_steps=2,
                )
            else:  # pure_solid
                base.update(
                    timestep=0.50 * fs,
                    inner_steps=1,
                    water_predictor=False,
                    xl_charge_tol=1e-3,
                    corrector_steps=0,
                )
            return base
        if m == "fast":
            base = {
                "precision": "mixed",
                "pbc_method": "spme",
                "spme_order": 4,
                "spme_grid_spacing": 0.65,
                "ewald_tol": 1e-8,
                "r_cut_ewald": _RC_12_BOHR,
                "r_cut_disp": _RC_16_BOHR,
                "pcg_tol": 1e-10,
                "xl_kappa": 0.8,
                "fast_reciprocal": False,
                "hmr_mass": None,
                "seed": 0,
            }
            if system_kind == "water":
                base.update(
                    timestep=0.75 * fs,
                    inner_steps=3,
                    water_predictor=True,
                    constrain_xh=False,
                    xl_charge_tol=1e-3,
                    corrector_steps=0,
                )
            elif system_kind == "organic":
                base.update(
                    timestep=1.50 * fs,
                    inner_steps=1,
                    water_predictor=False,
                    constrain_xh=True,
                    xl_charge_tol=5e-3,
                    corrector_steps=2,
                )
            else:  # pure_solid
                base.update(
                    timestep=0.75 * fs,
                    inner_steps=1,
                    water_predictor=False,
                    constrain_xh=False,
                    xl_charge_tol=1e-3,
                    corrector_steps=0,
                )
            return base
        if m == "turbo":
            base = {
                "precision": "mixed",
                "pbc_method": "spme",
                "spme_order": 4,
                "spme_grid_spacing": 0.65,
                "ewald_tol": 1e-8,
                "r_cut_ewald": _RC_12_BOHR,
                "r_cut_disp": _RC_12_BOHR,
                "pcg_tol": 1e-10,
                "xl_kappa": 0.8,
                "fast_reciprocal": True,
                "seed": 0,
            }
            if system_kind == "water":
                base.update(
                    timestep=0.75 * fs,
                    inner_steps=3,
                    water_predictor=True,
                    constrain_xh=False,
                    hmr_mass=None,
                    xl_charge_tol=1e-3,
                    corrector_steps=0,
                )
            elif system_kind == "organic":
                base.update(
                    timestep=2.00 * fs,
                    inner_steps=1,
                    water_predictor=False,
                    constrain_xh=True,
                    hmr_mass=3.0 if hmr_safe else None,
                    xl_charge_tol=6e-3,
                    corrector_steps=2,
                )
            else:  # pure_solid
                base.update(
                    timestep=0.75 * fs,
                    inner_steps=1,
                    water_predictor=False,
                    constrain_xh=False,
                    hmr_mass=None,
                    xl_charge_tol=1e-3,
                    corrector_steps=0,
                )
            return base

    # CPU / ASE / ShellffRESPA fallback presets (no GPU-resident SHAKE/HMR/corrector)
    calc_base = calculator_preset(m, on_cuda=on_cuda)
    if m == "accurate":
        dt_fs, inner = 0.25, 1
    elif can_respa and system_kind != "pure_solid":
        if m == "default":
            dt_fs, inner = (0.50, 2) if system_kind == "water" else (0.75, 3)
        else:  # fast / turbo on RESPA: keep inner_dt = 0.25 fs stable without SHAKE
            dt_fs, inner = 0.75, 3
    else:
        dt_fs, inner = 0.50, 1
    calc_base.update(
        timestep=dt_fs * fs,
        inner_steps=inner,
        xl_charge_tol=None,
        xl_kappa=None,
        water_predictor=False,
        fast_reciprocal=False,
        constrain_xh=False,
        hmr_mass=None,
        corrector_steps=0,
        seed=0,
    )
    return calc_base


# ---------------------------------------------------------------------------
# Resolution engine for Calculator / Engine
# ---------------------------------------------------------------------------

class CalculatorConfigSpec:
    """Stores the user's unresolved inputs so device/preset can resolve accurately
    for both 0D and 3D PBC geometries while validating all knobs eagerly in ``__init__``."""

    def __init__(
        self,
        *,
        device: str | None = None,
        mode: str | None = None,
        config: ShellffConfig | None = None,
        pbc_backend: str | None = None,
        overrides: dict[str, Any] | None = None,
        owner: str = "ShellffCalculator",
    ) -> None:
        overrides = dict(overrides or {})
        reject_unknown_kwargs(overrides, CALCULATOR_OVERRIDE_KEYS, owner)

        if mode is not None and config is not None:
            raise ValueError("cannot specify both 'mode' and 'config'")
        if config is not None and not isinstance(config, ShellffConfig):
            raise TypeError(f"config must be a ShellffConfig instance, got {type(config).__name__}")

        # Legacy pbc_backend deprecation & mapping
        self.used_legacy_backend = False
        legacy_device: str | None = None
        legacy_precision: str | None = None
        if pbc_backend is not None:
            warnings.warn(
                "`pbc_backend` is deprecated and will be removed in a future release; "
                "use `device='cpu' | 'cuda' | 'cuda:N'` and `precision='fp64' | 'mixed'` instead.",
                DeprecationWarning,
                stacklevel=3,
            )
            legacy_device, legacy_precision = parse_legacy_pbc_backend(pbc_backend)
            if device is not None:
                raise ValueError("cannot specify both 'device' and deprecated 'pbc_backend'")
            if overrides.get("precision") is not None:
                raise ValueError("cannot specify both 'precision' and deprecated 'pbc_backend'")
            self.used_legacy_backend = True

        # Determine requested device & mode (explicit kwarg > config > default)
        if legacy_device is not None:
            req_device = legacy_device
        elif device is not None:
            req_device = canonical_device(device)
        elif config is not None:
            req_device = config.device
        else:
            req_device = "auto"

        if config is not None:
            req_mode = config.mode
        elif mode is not None:
            req_mode = normalize_mode(mode)
        else:
            req_mode = "default"

        self.requested_device = req_device
        self.mode = req_mode

        # Validate explicit overrides via a temporary ShellffConfig
        cfg_fields: dict[str, Any] = {"device": req_device, "mode": req_mode}
        if config is not None:
            for k in CALCULATOR_OVERRIDE_KEYS:
                v = getattr(config, k)
                if v is not None:
                    cfg_fields[k] = v
        if legacy_precision is not None:
            cfg_fields["precision"] = legacy_precision
        for k, v in overrides.items():
            if v is not None:
                cfg_fields[k] = v

        # Keep track of which keys were explicitly supplied (via config or kwargs)
        self.explicit: dict[str, Any] = {}
        validated = ShellffConfig(**cfg_fields)
        for k in CALCULATOR_OVERRIDE_KEYS:
            if k in cfg_fields:
                self.explicit[k] = getattr(validated, k)

        # Eager validation of explicit CUDA device availability (skip only for legacy pbc_backend
        # so CPU-only tests of 0D periodicity rejection continue to raise ValueError on calculate)
        dev_kind, dev_idx = parse_device(req_device)
        if dev_kind == "cuda" and not self.used_legacy_backend:
            assert dev_idx is not None
            validate_cuda_index(dev_idx)

        # Eager cross-parameter checks for calculator/engine
        if self.explicit.get("xl_kappa") is not None and self.explicit.get("xl_charge_tol") is None:
            raise ValueError("xl_kappa requires xl_charge_tol")
        if dev_kind == "cuda" and self.explicit.get("slab_axis") is not None:
            raise ValueError(
                "slab_axis 2D dipole correction is not yet supported on CUDA single-point evaluation; "
                "use device='cpu' or device='auto' (or ShellffMD for GPU-resident slab dynamics)"
            )
        if (
            dev_kind == "auto"
            and self.explicit.get("precision") == "mixed"
            and not cuda_is_available()
        ):
            raise ValueError("precision='mixed' requires a CUDA device, but no CUDA device is available")

    def resolve(
        self,
        *,
        is_pbc: bool | None,
        call_overrides: dict[str, Any] | None = None,
    ) -> tuple[ShellffConfig, str, str, dict[str, Any]]:
        """Resolve config, device, backend label, and ``msp_core`` eval kwargs.

        ``is_pbc`` is ``True`` (3D PBC), ``False`` (0D), or ``None`` (provisional before geometry).
        """
        extra = dict(call_overrides or {})
        call_legacy_dev: str | None = None
        call_legacy_prec: str | None = None
        if "pbc_backend" in extra:
            pb = extra.pop("pbc_backend")
            if pb is not None:
                warnings.warn(
                    "`pbc_backend` is deprecated; use `device` and `precision` instead.",
                    DeprecationWarning,
                    stacklevel=3,
                )
                call_legacy_dev, call_legacy_prec = parse_legacy_pbc_backend(pb)
        call_device = extra.pop("device", None)
        if call_device is not None and call_legacy_dev is not None:
            raise ValueError("cannot specify both 'device' and deprecated 'pbc_backend'")
        reject_unknown_kwargs(extra, CALCULATOR_OVERRIDE_KEYS, "compute()")

        eff_explicit = dict(self.explicit)
        if call_legacy_prec is not None:
            eff_explicit["precision"] = call_legacy_prec
        if extra:
            tmp = ShellffConfig(
                device="auto",
                mode=self.mode,
                **{k: v for k, v in extra.items() if v is not None},
            )
            for k, v in extra.items():
                if v is not None:
                    eff_explicit[k] = getattr(tmp, k)
                elif k in eff_explicit:
                    # Explicitly passing None at call time clears an earlier optional value (e.g. slab_axis=None)
                    eff_explicit.pop(k, None)

        req_dev = (
            call_legacy_dev
            if call_legacy_dev is not None
            else (canonical_device(call_device) if call_device is not None else self.requested_device)
        )
        dev_kind, dev_idx = parse_device(req_dev)

        # Resolve concrete device
        if dev_kind == "cpu":
            resolved_dev = "cpu"
        elif dev_kind == "cuda":
            if is_pbc is False:
                raise ValueError(
                    "a CUDA device/pbc_backend requires a periodic cell (3D PBC); "
                    "use device='auto' or device='cpu' for 0D systems"
                )
            assert dev_idx is not None
            if not self.used_legacy_backend and call_legacy_dev is None:
                validate_cuda_index(dev_idx)
            resolved_dev = f"cuda:{dev_idx}"
        else:  # "auto"
            use_cuda = (
                cuda_is_available()
                and is_pbc is not False
                and eff_explicit.get("slab_axis") is None
                and eff_explicit.get("pbc_method") != "direct"
            )
            resolved_dev = "cuda:0" if use_cuda else "cpu"

        on_cuda = resolved_dev.startswith("cuda")
        if on_cuda and eff_explicit.get("slab_axis") is not None:
            raise ValueError(
                "slab_axis 2D dipole correction currently requires CPU single-point evaluation "
                "(use device='cpu' or device='auto')"
            )

        preset = calculator_preset(self.mode, on_cuda=on_cuda)
        # In accurate mode on CPU, if the caller explicitly selects SPME, align Ewald cutoffs
        # and tolerance with CUDA SPME so CPU/GPU SPME runs are directly comparable.
        if self.mode == "accurate" and not on_cuda and eff_explicit.get("pbc_method") == "spme":
            preset = {
                **preset,
                "ewald_tol": 1e-8,
                "r_cut_ewald": _RC_16_BOHR,
                "r_cut_disp": _RC_22_BOHR,
            }
        merged: dict[str, Any] = {**preset, "device": resolved_dev, "mode": self.mode}
        for k, v in eff_explicit.items():
            merged[k] = v
        # Match Rust msp_core default: charge_predict_tol defaults warm_start_order to 4 unless overridden.
        if merged.get("charge_predict_tol") is not None and "warm_start_order" not in eff_explicit:
            merged["warm_start_order"] = 4

        # When precision was explicitly set to mixed, disallow CPU fallback silently hiding it
        if not on_cuda and merged.get("precision") == "mixed":
            raise ValueError(
                "precision='mixed' is only supported on CUDA devices "
                f"(resolved device is {resolved_dev!r})"
            )
        if merged.get("xl_kappa") is not None and merged.get("xl_charge_tol") is None:
            raise ValueError("xl_kappa requires xl_charge_tol")
        if merged.get("charge_predict_tol") is not None and merged.get("xl_charge_tol") is not None:
            raise ValueError("choose either charge_predict_tol or xl_charge_tol, not both")

        # Fill 0D far_field defaults if user overrode far_field explicitly
        ff = merged.get("far_field")
        if ff == "fmm":
            merged.setdefault("fmm_theta", 0.45)
            merged.setdefault("fmm_leaf_size", 32)
        elif ff == "cutoff":
            merged.setdefault("cutoff_rcut", 12.0)
            merged.setdefault("cutoff_alpha", 0.25)

        resolved_cfg = ShellffConfig(**merged)
        backend_label = short_backend_label(resolved_dev, resolved_cfg.precision or "fp64")
        rust_backend = format_rust_pbc_backend(resolved_dev, resolved_cfg.precision or "fp64")

        # Build kwargs for msp_core ShellffModel.eval / optimize
        eval_kwargs: dict[str, Any] = {
            "pbc_backend": rust_backend,
            "warm_start_order": resolved_cfg.warm_start_order,
            "pcg_tol": resolved_cfg.pcg_tol,
            "tcg_steps": resolved_cfg.tcg_steps,
        }
        if is_pbc is not False:
            eval_kwargs["pbc_method"] = resolved_cfg.pbc_method
            eval_kwargs["r_cut_ewald"] = resolved_cfg.r_cut_ewald
            eval_kwargs["r_cut_disp"] = resolved_cfg.r_cut_disp
            eval_kwargs["ewald_tol"] = resolved_cfg.ewald_tol
            if resolved_cfg.pbc_method == "spme":
                eval_kwargs["spme_grid_spacing"] = resolved_cfg.spme_grid_spacing
                eval_kwargs["spme_order"] = resolved_cfg.spme_order
            if resolved_cfg.slab_axis is not None:
                eval_kwargs["slab_axis"] = resolved_cfg.slab_axis
            if resolved_cfg.electric_field is not None:
                eval_kwargs["electric_field"] = list(resolved_cfg.electric_field)
            if resolved_cfg.charge_predict_tol is not None:
                eval_kwargs["charge_predict_tol"] = resolved_cfg.charge_predict_tol
            if resolved_cfg.xl_charge_tol is not None:
                eval_kwargs["xl_charge_tol"] = resolved_cfg.xl_charge_tol
                if resolved_cfg.xl_kappa is not None:
                    eval_kwargs["xl_kappa"] = resolved_cfg.xl_kappa
        else:
            eval_kwargs["far_field"] = resolved_cfg.far_field
            if resolved_cfg.far_field == "fmm":
                eval_kwargs["fmm_theta"] = resolved_cfg.fmm_theta
                eval_kwargs["fmm_leaf_size"] = resolved_cfg.fmm_leaf_size
            elif resolved_cfg.far_field == "cutoff":
                eval_kwargs["cutoff_rcut"] = resolved_cfg.cutoff_rcut
                eval_kwargs["cutoff_alpha"] = resolved_cfg.cutoff_alpha
            # Forward explicit PBC-only error-triggering knobs so 0D validation raises cleanly
            if "slab_axis" in eff_explicit and eff_explicit["slab_axis"] is not None:
                eval_kwargs["slab_axis"] = eff_explicit["slab_axis"]
            if "electric_field" in eff_explicit and eff_explicit["electric_field"] is not None:
                eval_kwargs["electric_field"] = list(eff_explicit["electric_field"])
            if "charge_predict_tol" in eff_explicit and eff_explicit["charge_predict_tol"] is not None:
                eval_kwargs["charge_predict_tol"] = eff_explicit["charge_predict_tol"]
            if "xl_charge_tol" in eff_explicit and eff_explicit["xl_charge_tol"] is not None:
                eval_kwargs["xl_charge_tol"] = eff_explicit["xl_charge_tol"]

        return resolved_cfg, resolved_dev, backend_label, eval_kwargs


# ---------------------------------------------------------------------------
# System classification & MD resolution
# ---------------------------------------------------------------------------

def classify_md_system(z: np.ndarray, frag: np.ndarray) -> str:
    """Classify a system into ``'pure_solid'``, ``'water'``, or ``'organic'``."""
    z_arr = np.asarray(z, dtype=np.int64)
    frag_arr = np.asarray(frag, dtype=np.int64)
    if len(z_arr) == 0:
        return "pure_solid"
    by_frag: dict[int, list[int]] = {}
    for zi, fi in zip(z_arr.tolist(), frag_arr.tolist(), strict=True):
        by_frag.setdefault(fi, []).append(zi)
    has_water = False
    has_organic = False
    for zs in by_frag.values():
        if len(zs) == 1:
            continue
        if len(zs) == 3 and sorted(zs) == [1, 1, 8]:
            has_water = True
        else:
            has_organic = True
    if has_organic:
        return "organic"
    if has_water:
        return "water"
    return "pure_solid"


def is_hmr_safe(z: np.ndarray, masses: np.ndarray, frag: np.ndarray, target_h: float = 3.0) -> bool:
    """Check whether preset HMR (default 3.0 amu) leaves every H-bearing heavy atom > 1.5 amu."""
    z_arr = np.asarray(z, dtype=np.int64)
    m_arr = np.asarray(masses, dtype=np.float64)
    frag_arr = np.asarray(frag, dtype=np.int64)
    by_frag: dict[int, list[int]] = {}
    for idx, fi in enumerate(frag_arr.tolist()):
        by_frag.setdefault(fi, []).append(idx)
    for idxs in by_frag.values():
        if len(idxs) <= 1:
            continue
        hs = [i for i in idxs if z_arr[i] == 1]
        heavies = [i for i in idxs if z_arr[i] > 1]
        if not hs:
            continue
        if not heavies:
            return False  # e.g. H2 molecule
        # Conservative bound: ensure light heavy atoms (e.g. Li/Be/B) keep > 1.5 amu under HMR
        min_heavy_mass = min(float(m_arr[i]) for i in heavies)
        min_allowed = max(11.5, 4.0 * max(float(target_h) - 1.0, 0.0) + 1.5)
        if min_heavy_mass < min_allowed:
            return False
    return True


def is_cuda_md_cell_compatible(cell: np.ndarray, r_off_ang: float = 4.5) -> bool:
    """Return True if ``cell`` is positive diagonal with each side > 2 * r_off (9.0 A)."""
    c = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(c)):
        return False
    diag = np.diag(c)
    off = c - np.diag(diag)
    return bool(np.all(diag > 2.0 * r_off_ang) and np.all(np.abs(off) == 0.0))
