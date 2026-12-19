"""shellff force field through the Rust extension ``msp_core`` (released table 2026.12.5)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import chem
from .base import Engine

TABLE_VERSION = "2026.12.5"
TABLE_PATH = Path(__file__).resolve().parents[1] / "data" / f"shellff_table_{TABLE_VERSION}.json"
SUPPORTED_Z = {1, 3, 5, 6, 7, 8, 9, 11, 12, 14, 15, 16, 17, 19, 20, 30, 34, 35, 37, 53, 55}


def check_elements(z) -> None:
    bad = sorted({int(k) for k in z} - SUPPORTED_Z)
    if bad:
        names = ", ".join(chem.SYMBOLS[k] if k < len(chem.SYMBOLS) else str(k) for k in bad)
        raise ValueError(
            f"shellff does not support {names}; supported elements: "
            "H, Li, B, C, N, O, F, Na, Mg, Si, P, S, Cl, K, Ca, Zn, Se, Br, Rb, I, Cs"
        )


@lru_cache(maxsize=1)
def load_table():
    import msp_core

    return msp_core.ShellffTable.from_json(TABLE_PATH.read_text())


def prepare_topology(z, pos, charge=0, fragment_ids=None, formal_charges=None):
    """Fragment ids and per-atom formal charges; missing ones come from msp_core's shellff rules
    (``detect_fragments`` / ``formal_charges``), or the Python heuristic when those are absent."""
    z = np.asarray(z, dtype=np.int64)
    pos = np.asarray(pos, dtype=np.float64)
    try:
        import msp_core
    except ImportError:
        msp_core = None
    if fragment_ids is not None:
        frag = np.asarray(fragment_ids, dtype=np.int64)
    elif msp_core is not None and hasattr(msp_core, "detect_fragments"):
        frag = np.asarray(msp_core.detect_fragments(z, pos), dtype=np.int64)
    else:
        frag = chem.fragments(z, pos)
    if formal_charges is not None:
        fc = np.asarray(formal_charges, dtype=np.float64)
    elif msp_core is not None and hasattr(msp_core, "formal_charges"):
        fc = np.asarray(msp_core.formal_charges(z, pos, float(charge), frag), dtype=np.float64)
    else:
        fc, _ = chem.guess_formal_charges(z, pos, charge)
    if len(frag) != len(z) or len(fc) != len(z):
        raise ValueError("fragment_ids and formal_charges must have one entry per atom")
    if abs(fc.sum() - charge) > 1e-6:
        raise ValueError(f"formal charges sum to {fc.sum():+g} but the total charge is {charge:+d}")
    return frag, fc


class ShellffEngine(Engine):
    name = "shellff"

    def __init__(self, device: str = "cpu"):
        import msp_core  # noqa: F401  (fail early when the extension is missing)

        self.device = "cpu"
        self.table = load_table()

    @classmethod
    def from_xyz(cls, xyz_text_or_path: str | Path, charge: int | None = None, spin: int | None = None) -> "ShellffEngine":
        """Zero-topology constructor: give only raw ``.xyz`` text or file path (+ optional total
        charge) and automatically perceive covalent fragments, valence-safe bonds, per-atom formal
        charges, isolated equilibrium ``ref_pos``, and universal ``shellff`` parameters."""
        if isinstance(xyz_text_or_path, Path) or (
            isinstance(xyz_text_or_path, str) and "\n" not in xyz_text_or_path and Path(xyz_text_or_path).is_file()
        ):
            text = Path(xyz_text_or_path).read_text(encoding="utf-8")
        else:
            text = str(xyz_text_or_path)
        parsed = chem.parse_xyz(text)
        q = int(parsed.get("charge", 0)) if charge is None else int(charge)
        spn = int(parsed.get("spin", 1)) if spin is None else int(spin)
        return cls().setup(parsed["z"], parsed["pos"], charge=q, spin=spn)

    def setup(
        self,
        z,
        pos,
        charge=0,
        spin=1,
        fragment_ids=None,
        formal_charges=None,
        ref_pos=None,
        graph_bonds=None,
        graph_angles=None,
        **_ignored,
    ):
        """``ref_pos``: the intramolecular reference geometry (resolved per covalent fragment when
        omitted). For clusters from ``microsolvate`` it must be the cluster's ``ref_pos`` to
        reproduce its energy."""
        import msp_core

        from .. import refgeom

        check_elements(z)
        pos_a = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
        if len(pos_a) != len(z):
            raise ValueError("pos must have one row per atom")
        if ref_pos is None:
            frag, fc = prepare_topology(z, pos_a, charge, fragment_ids, formal_charges)
            ref, gb, ga = refgeom.resolve_model_reference(z, pos_a, frag, fc)
            if graph_bonds is None and graph_angles is None and (gb or ga):
                graph_bonds, graph_angles = gb, ga
        else:
            ref = np.asarray(ref_pos, dtype=np.float64).reshape(-1, 3)
            if len(ref) != len(z):
                raise ValueError("ref_pos must have one row per atom")
            frag, fc = prepare_topology(z, ref, charge, fragment_ids, formal_charges)
        super().setup(z, pos_a, charge, spin, frag, fc)
        self.pos = pos_a.copy()
        self.ref_pos = ref
        self.graph_bonds = graph_bonds
        self.graph_angles = graph_angles
        self.model = msp_core.ShellffModel(
            self.table,
            self.z,
            ref,
            frag,
            fc,
            graph_bonds=graph_bonds,
            graph_angles=graph_angles,
        )
        return self

    def compute(self, pos) -> dict:
        r = self.model.eval(np.ascontiguousarray(pos, dtype=np.float64).reshape(-1, 3))
        return {
            "energy": float(r["energy"]),
            "forces": np.asarray(r["forces"], dtype=np.float64),
            "charges": np.asarray(r["charges"], dtype=np.float64),
            "dipole": np.asarray(r["dipole"], dtype=np.float64),
            "induced_dipoles": np.asarray(r["dipoles"], dtype=np.float64) if r.get("dipoles") is not None else None,
        }

    def optimize(self, pos, fmax=0.05, max_steps=500, callback=None):
        import msp_core

        return msp_core.optimize(self.model, np.ascontiguousarray(pos, dtype=np.float64), fmax=fmax,
                                 max_steps=max_steps, report_every=1, callback=callback)
