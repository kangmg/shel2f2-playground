"""Structure-only aseview pages (optional dependency, built in the server process).

aseview is the user's package, installed from git (github.com/kangmg/aseview, main; tested at
commit 88837f2, version 1.0.0-beta.1, which has ``chrome="minimal"``). When it is missing,
``version()`` returns None and the page falls back to its 3Dmol viewer.

Both viewers use the same look: no sidebar/toolbar (``chrome="minimal"``), no axis, no cell,
``style="cinematic"`` on a black canvas.
"""
from __future__ import annotations

import importlib.util

import numpy as np

from . import chem

LOOK = {"chrome": "minimal", "show_axis": False, "show_cell": False, "style": "cinematic",
        "backgroundColor": "#000000"}
INPUT_COLOR = "#9c9c9c"     # neutral grey for the optional input-structure frame
INPUT_OPACITY = 0.35


def version() -> str | None:
    if importlib.util.find_spec("aseview") is None:
        return None
    try:
        from importlib.metadata import version as _v

        return _v("aseview")
    except Exception:  # noqa: BLE001
        return "unknown"


def _atoms(symbols, pos):
    from ase import Atoms

    return Atoms(symbols=list(symbols), positions=np.asarray(pos, dtype=np.float64).reshape(-1, 3))


def overlay_html(frames: list[dict], title: str = "overlay") -> str:
    """frames: [{"symbols", "pos", "color", "opacity"(optional)}] -> self-contained HTML.

    Every structure is visible and Kabsch-aligned on the first one.
    """
    from aseview import OverlayViewer

    if not frames:
        raise ValueError("no structures to overlay")
    atoms = [_atoms(f["symbols"], f["pos"]) for f in frames]
    colors = {i: f["color"] for i, f in enumerate(frames)}
    opac = {i: float(f["opacity"]) for i, f in enumerate(frames) if f.get("opacity") is not None}
    kw = dict(LOOK)
    if opac:
        kw["structure_opacities"] = opac
    v = OverlayViewer(atoms, all_visible=True, align_structures=True, structure_colors=colors, **kw)
    return v.get_html(title)


def aseview_frequencies(freqs) -> list:
    """Our convention (imaginary as negative cm^-1) -> aseview's (imaginary as complex 1j*|f|)."""
    return [complex(0.0, -float(f)) if float(f) < 0 else complex(float(f), 0.0) for f in freqs]


def max_normalise(displacements) -> np.ndarray:
    """Scale each mode so its largest atomic displacement is 1 (aseview: amplitude = that many A)."""
    d = np.asarray(displacements, dtype=np.float64)
    s = np.linalg.norm(d, axis=2).max(axis=1)
    return d / np.where(s > 0, s, 1.0)[:, None, None]


def normal_modes_html(symbols, pos, displacements, frequencies, mode_index: int = 0,
                      title: str = "normal modes") -> str:
    """NormalViewer page: atoms = the geometry the Hessian was taken at (all atoms, fixed ones
    with zero displacement for a partial Hessian); one entry per vibrational mode."""
    from aseview import NormalViewer

    modes = max_normalise(displacements)
    n = len(modes)
    mode_index = int(min(max(0, mode_index), max(0, n - 1)))
    v = NormalViewer(_atoms(symbols, pos), mode_vectors=modes, frequencies=aseview_frequencies(frequencies),
                     mode_index=mode_index, amplitude=0.6, **LOOK)
    return v.get_html(title)
