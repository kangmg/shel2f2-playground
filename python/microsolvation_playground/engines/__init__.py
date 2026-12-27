"""Engine registry. Engines are imported lazily: torch is never imported by the server itself."""
from __future__ import annotations

import importlib
import importlib.util
import os

from .base import Engine, EngineUnavailable

ENGINES = {
    "shellff": {
        "module": "shellff", "class": "ShellffEngine", "requires": ["msp_core"],
        "label": "shellff 2026.12.10 (Rust)", "devices": ["cpu", "cuda"],
        "charges": "re-solved charges + induced dipoles; dipole = sum q r + sum mu",
    },
    "mena": {
        "module": "mena", "class": "MenaEngine", "requires": ["mena_app", "torch", "ase"],
        "label": "Mena-LAM-s (mena-lab, lam5-v1)", "devices": ["cpu", "cuda"],
        "charges": "model partial charges; dipole from the model's dipole head",
        "license": "code Apache-2.0, weights CC-BY-4.0",
    },
    "orbmol": {
        "module": "orbmol", "class": "OrbMolEngine", "requires": ["orb_models", "torch", "ase"],
        "label": "OrbMol v2 (orb-models)", "devices": ["cpu", "cuda"],
        "charges": "latent charges head; dipole = sum q r",
        "license": "orb-models Apache-2.0 (check the weights' terms)",
    },
    "aimnet2": {
        "module": "aimnet2", "class": "AIMNet2Engine", "requires": ["aimnet", "torch"],
        "label": "AIMNet2 wB97M-D3 (ensemble)", "devices": ["cpu", "cuda"],
        "charges": "ensemble-mean atomic charges; dipole = sum q (r - R_com)",
        "license": "aimnet MIT (check the weights' terms)",
        "elements": "H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I; closed shell (multiplicity 1)",
    },
}
TOY = {
    "module": "toy", "class": "ToyEngine", "requires": [], "label": "harmonic toy (tests)",
    "devices": ["cpu"], "charges": "fixed electronegativity charges; dipole = sum q r",
}


def registry() -> dict:
    reg = dict(ENGINES)
    if os.environ.get("MSP_TOY_ENGINE") == "1":
        reg["toy"] = TOY
    return reg


def unsupported_elements(name: str, z) -> list[str]:
    """Element symbols in ``z`` that engine ``name`` cannot treat (empty when unknown or all fine).

    Only needs numpy: the server uses it to fail an engine before starting its worker."""
    if name == "aimnet2":
        from .aimnet2 import unsupported
        return unsupported(z)
    if name == "shellff":
        from .. import chem
        from .shellff import SUPPORTED_Z
        return [chem.SYMBOLS[k] if 0 <= k < len(chem.SYMBOLS) else f"Z={k}"
                for k in sorted({int(x) for x in z} - SUPPORTED_Z)]
    return []


def get_engine(name: str, device: str = "cpu", **options) -> Engine:
    reg = registry()
    if name not in reg:
        raise EngineUnavailable(f"unknown engine {name!r}; known: {', '.join(reg)}")
    info = reg[name]
    missing = [m for m in info["requires"] if importlib.util.find_spec(m) is None]
    if missing:
        raise EngineUnavailable(f"engine {name!r} needs {', '.join(missing)} (not importable in this Python)")
    mod = importlib.import_module(f".{info['module']}", __name__)
    return getattr(mod, info["class"])(device=device, **options)


def probe(check_cuda: bool = True) -> dict:
    """Which engines import in *this* interpreter, and whether CUDA is usable (imports torch)."""
    out = {}
    cuda = None
    for name, info in registry().items():
        missing = [m for m in info["requires"] if importlib.util.find_spec(m) is None]
        out[name] = {"importable": not missing, "missing": missing}
        if not missing and "torch" in info["requires"] and check_cuda and cuda is None:
            try:
                import torch
                cuda = bool(torch.cuda.is_available())
            except Exception:  # noqa: BLE001
                cuda = False
    return {"engines": out, "cuda": bool(cuda)}


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(probe(check_cuda="--no-cuda" not in sys.argv)))
