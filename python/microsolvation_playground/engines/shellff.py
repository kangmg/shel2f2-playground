"""shellff force field through the Rust extension ``msp_core`` (released table 2026.12.10)."""
from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import chem
from .base import Engine
from .shellff_config import (
    CalculatorConfigSpec,
    ShellffConfig,
    cuda_device_count,
    cuda_is_available,
)

TABLE_VERSION = "2026.12.10"
TABLE_PATH = Path(__file__).resolve().parents[1] / "data" / f"shellff_table_{TABLE_VERSION}.json"
SUPPORTED_Z = set(range(1, 87))


def check_elements(z) -> None:
    bad = sorted({int(k) for k in z} - SUPPORTED_Z)
    if bad:
        names = ", ".join(chem.SYMBOLS[k] if k < len(chem.SYMBOLS) else f"Z={k}" for k in bad)
        raise ValueError(
            f"shellff does not support {names}; supported elements: Z = 1..86 (H..Rn)"
        )


@lru_cache(maxsize=1)
def load_table():
    import msp_core

    return msp_core.ShellffTable.from_json(TABLE_PATH.read_text())


_PBC_COV_R = dict(chem._COV)


def _unwrap_fragments_pbc(z, pos, frag, cell):
    """Unwrap each covalent fragment across periodic boundaries so bond-length / reference-geometry
    perception sees intact molecules even when atoms straddle cell faces (exact triclinic MIC +
    valence-safe covalent bonds)."""
    pos = np.ascontiguousarray(pos, dtype=np.float64).reshape(-1, 3)
    h = np.ascontiguousarray(cell, dtype=np.float64).reshape(3, 3)
    try:
        import msp_core
        if hasattr(msp_core, "unwrap_fragments"):
            return np.asarray(
                msp_core.unwrap_fragments(
                    np.asarray(z, dtype=np.int64),
                    pos,
                    np.asarray(frag, dtype=np.int64),
                    h,
                ),
                dtype=np.float64,
            )
    except ImportError:
        pass
    h_inv = np.linalg.inv(h)
    recip = 2.0 * np.pi * h_inv.T
    perp = np.array([2.0 * np.pi / np.linalg.norm(recip[k]) for k in range(3)], dtype=np.float64)
    min_pw = float(perp.min())

    def _mic(d):
        s = d @ h_inv
        d0 = d - np.round(s) @ h
        best_r2 = float(np.dot(d0, d0))
        if best_r2 <= 0.25 * min_pw * min_pw:
            return d0
        r0 = float(np.sqrt(best_r2))
        m = np.ceil(r0 / perp + 0.5).astype(int)
        best = d0
        for n0 in range(-m[0], m[0] + 1):
            for n1 in range(-m[1], m[1] + 1):
                for n2 in range(-m[2], m[2] + 1):
                    if n0 == 0 and n1 == 0 and n2 == 0:
                        continue
                    cand = d0 - (n0 * h[0] + n1 * h[1] + n2 * h[2])
                    r2 = float(np.dot(cand, cand))
                    if r2 < best_r2:
                        best_r2 = r2
                        best = cand
        return best

    out = pos.copy()
    from collections import deque
    for fid in np.unique(frag):
        idx = np.where(frag == fid)[0]
        if len(idx) <= 1:
            continue
        m = len(idx)
        adj = [[] for _ in range(m)]
        for a in range(m):
            za = int(z[idx[a]])
            ra = _PBC_COV_R.get(za, 1.50)
            for b in range(a + 1, m):
                zb = int(z[idx[b]])
                rb = _PBC_COV_R.get(zb, 1.50)
                d_mic = _mic(pos[idx[b]] - pos[idx[a]])
                r = float(np.linalg.norm(d_mic))
                if 0.3 < r <= 1.3 * (ra + rb):
                    adj[a].append((b, d_mic))
                    adj[b].append((a, -d_mic))
        vis = [False] * m
        for root in range(m):
            if vis[root]:
                continue
            vis[root] = True
            q = deque([root])
            while q:
                u = q.popleft()
                for v, d_uv in adj[u]:
                    if not vis[v]:
                        vis[v] = True
                        out[idx[v]] = out[idx[u]] + d_uv
                        q.append(v)
    return out


def prepare_topology(z, pos, charge=0, fragment_ids=None, formal_charges=None, cell=None):
    """Fragment ids and per-atom formal charges; missing ones come from msp_core's shellff rules
    (``detect_fragments`` / ``formal_charges``), or the Python heuristic when those are absent.
    When ``cell`` (3x3 Angstrom) is provided, detects fragments and unwraps molecules across PBC."""
    z = np.asarray(z, dtype=np.int64)
    pos = np.asarray(pos, dtype=np.float64)
    try:
        import msp_core
    except ImportError:
        msp_core = None
    if fragment_ids is not None:
        frag = np.asarray(fragment_ids, dtype=np.int64)
    elif msp_core is not None and hasattr(msp_core, "detect_fragments"):
        frag = np.asarray(
            msp_core.detect_fragments(z, pos, cell=cell) if cell is not None else msp_core.detect_fragments(z, pos),
            dtype=np.int64,
        )
    else:
        frag = chem.fragments(z, pos)
    pos_topo = _unwrap_fragments_pbc(z, pos, frag, cell) if cell is not None else pos
    if formal_charges is not None:
        fc = np.asarray(formal_charges, dtype=np.float64)
    elif msp_core is not None and hasattr(msp_core, "formal_charges"):
        fc = np.asarray(msp_core.formal_charges(z, pos_topo, float(charge), frag), dtype=np.float64)
    else:
        fc, _ = chem.guess_formal_charges(z, pos_topo, charge)
    if len(frag) != len(z) or len(fc) != len(z):
        raise ValueError("fragment_ids and formal_charges must have one entry per atom")
    if abs(fc.sum() - charge) > 1e-6:
        raise ValueError(f"formal charges sum to {fc.sum():+g} but the total charge is {charge:+d}")
    return frag, fc


def _load_overlay_spec(overlay) -> tuple[str, dict] | None:
    """Normalize an overlay argument (path, JSON text, or dict) into `(json_text, parsed_dict)`."""
    import json

    if overlay is None:
        return None
    if isinstance(overlay, dict):
        return json.dumps(overlay), overlay
    if isinstance(overlay, Path) or (isinstance(overlay, str) and "\n" not in overlay and Path(overlay).is_file()):
        text = Path(overlay).read_text(encoding="utf-8")
        return text, json.loads(text)
    text = str(overlay)
    return text, json.loads(text)


def _prepare_mixed_solid_topology(z, pos, charge, fragment_ids, formal_charges, cell, overlay_dict, atom_solid_types):
    """Build fragment_ids, formal_charges, and resolved `atom_solid_types` for pure solids and
    mixed solid+liquid interfaces. Bond-free solid atoms become individual 1-atom fragments
    carrying their overlay `q_formal`, while molecular/solvent atoms use the exact existing
    covalent perception untouched."""
    z_arr = np.asarray(z, dtype=np.int64)
    pos_arr = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    n = len(z_arr)
    st_map = overlay_dict.get("solid_types", {}) if overlay_dict else {}
    el_map = {int(k): str(v) for k, v in (overlay_dict.get("element_map", {}) if overlay_dict else {}).items()}

    if atom_solid_types is not None:
        resolved = [None if (x is None or str(x).strip() in ("", "_", "None")) else str(x) for x in atom_solid_types]
        if len(resolved) != n:
            raise ValueError(f"atom_solid_types length {len(resolved)} != n_atoms {n}")
    else:
        resolved = [el_map.get(int(zi)) for zi in z_arr]

    bond_free_mask = np.array(
        [bool(r is not None and r in st_map and st_map[r].get("bond_free", True)) for r in resolved],
        dtype=bool,
    )
    if fragment_ids is not None and formal_charges is not None:
        frag = np.asarray(fragment_ids, dtype=np.int64)
        fc = np.asarray(formal_charges, dtype=np.float64)
        return frag, fc, resolved, bond_free_mask

    if not np.any(bond_free_mask):
        frag, fc = prepare_topology(z_arr, pos_arr, charge, fragment_ids, formal_charges, cell=cell)
        return frag, fc, resolved, bond_free_mask

    solid_idx = np.flatnonzero(bond_free_mask)
    mol_idx = np.flatnonzero(~bond_free_mask)
    frag = np.empty(n, dtype=np.int64)
    fc = np.empty(n, dtype=np.float64)
    for k, i in enumerate(solid_idx):
        frag[i] = k
        fc[i] = float(st_map[resolved[i]].get("q_formal", 0.0))
    solid_q = float(fc[solid_idx].sum()) if len(solid_idx) else 0.0

    if len(mol_idx) > 0:
        mol_charge = int(round(float(charge) - solid_q))
        m_frag_in = None if fragment_ids is None else np.asarray(fragment_ids, dtype=np.int64)[mol_idx]
        m_fc_in = None if formal_charges is None else np.asarray(formal_charges, dtype=np.float64)[mol_idx]
        m_frag, m_fc = prepare_topology(z_arr[mol_idx], pos_arr[mol_idx], mol_charge, m_frag_in, m_fc_in, cell=cell)
        # Re-index molecular fragments strictly after solid fragments
        uniq = {int(u): idx for idx, u in enumerate(dict.fromkeys(m_frag.tolist()))}
        offset = len(solid_idx)
        for pos_k, i in enumerate(mol_idx):
            frag[i] = offset + uniq[int(m_frag[pos_k])]
            fc[i] = float(m_fc[pos_k])
    if formal_charges is not None:
        fc = np.asarray(formal_charges, dtype=np.float64)
    if fragment_ids is not None:
        frag = np.asarray(fragment_ids, dtype=np.int64)
    return frag, fc, resolved, bond_free_mask


class ShellffEngine(Engine):
    name = "shellff"

    def __init__(
        self,
        device: str | None = None,
        overlay=None,
        *,
        mode: str | None = None,
        config: ShellffConfig | None = None,
        precision: str | None = None,
        pbc_method: str | None = None,
        spme_order: int | None = None,
        spme_grid_spacing: float | None = None,
        ewald_tol: float | None = None,
        r_cut_ewald: float | None = None,
        r_cut_disp: float | None = None,
        slab_axis: int | str | None = None,
        electric_field=None,
        pcg_tol: float | None = None,
        warm_start_order: int | None = None,
        tcg_steps: int | None = None,
        far_field: str | None = None,
        fmm_theta: float | None = None,
        fmm_leaf_size: int | None = None,
        cutoff_rcut: float | None = None,
        cutoff_alpha: float | None = None,
        charge_predict_tol: float | None = None,
        xl_charge_tol: float | None = None,
        xl_kappa: float | None = None,
        pbc_backend: str | None = None,
        **extra_kwargs,
    ):
        import msp_core  # noqa: F401  (fail early when the extension is missing)

        overrides = {
            "precision": precision,
            "pbc_method": pbc_method,
            "spme_order": spme_order,
            "spme_grid_spacing": spme_grid_spacing,
            "ewald_tol": ewald_tol,
            "r_cut_ewald": r_cut_ewald,
            "r_cut_disp": r_cut_disp,
            "slab_axis": slab_axis,
            "electric_field": electric_field,
            "pcg_tol": pcg_tol,
            "warm_start_order": warm_start_order,
            "tcg_steps": tcg_steps,
            "far_field": far_field,
            "fmm_theta": fmm_theta,
            "fmm_leaf_size": fmm_leaf_size,
            "cutoff_rcut": cutoff_rcut,
            "cutoff_alpha": cutoff_alpha,
            "charge_predict_tol": charge_predict_tol,
            "xl_charge_tol": xl_charge_tol,
            "xl_kappa": xl_kappa,
            **extra_kwargs,
        }
        self._config_spec = CalculatorConfigSpec(
            device=device,
            mode=mode,
            config=config,
            pbc_backend=pbc_backend,
            overrides=overrides,
            owner="ShellffEngine()",
        )
        cfg, resolved_dev, backend, _ = self._config_spec.resolve(is_pbc=None)
        self._config: ShellffConfig = cfg
        self._resolved_device: str = resolved_dev
        self._backend: str = backend
        self.device: str = resolved_dev

        self.table = load_table()
        self._overlay_dict = None
        if overlay is not None:
            ov_text, ov_dict = _load_overlay_spec(overlay)
            self.table = self.table.with_solid_overlay(ov_text)
            self._overlay_dict = ov_dict

    @property
    def config(self) -> ShellffConfig:
        """Resolved immutable :class:`ShellffConfig` for this engine."""
        return self._config

    @property
    def resolved_device(self) -> str:
        """Resolved execution device (``'cpu'`` or ``'cuda:N'``)."""
        return self._resolved_device

    @property
    def backend(self) -> str:
        """Resolved evaluation backend label (``'cpu'``, ``'cuda'``, or ``'cuda-mixed'``)."""
        return self._backend

    @classmethod
    def from_xyz(
        cls,
        xyz_text_or_path: str | Path,
        charge: int | None = None,
        spin: int | None = None,
        *,
        device: str | None = None,
        mode: str | None = None,
        config: ShellffConfig | None = None,
        overlay=None,
        **kwargs,
    ) -> "ShellffEngine":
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
        return cls(device=device, mode=mode, config=config, overlay=overlay, **kwargs).setup(
            parsed["z"], parsed["pos"], charge=q, spin=spn
        )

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
        cell=None,
        atom_solid_types=None,
        **_ignored,
    ):
        """``ref_pos``: the intramolecular reference geometry (resolved per covalent fragment when
        omitted). ``cell``: optional (3, 3) triclinic lattice matrix in Angstrom (rows = a, b, c)
        enabling 3D Periodic Boundary Conditions (Ewald + multi-image short-range + exact stress).
        ``atom_solid_types``: optional per-atom solid overlay type names (``None`` keeps built-in
        molecular ShellFF typing for that atom)."""
        import msp_core

        from .. import refgeom

        check_elements(z)
        pos_a = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
        if len(pos_a) != len(z):
            raise ValueError("pos must have one row per atom")
        cell_a = None if cell is None else np.asarray(cell, dtype=np.float64).reshape(3, 3)

        # Resolve device/config for this geometry (raises cleanly on explicit CUDA + 0D)
        cfg, resolved_dev, backend, _ = self._config_spec.resolve(is_pbc=(cell_a is not None))
        self._config = cfg
        self._resolved_device = resolved_dev
        self._backend = backend
        self.device = resolved_dev

        resolved_solid = None
        if self._overlay_dict is not None or atom_solid_types is not None:
            frag, fc, resolved_solid, bf_mask = _prepare_mixed_solid_topology(
                z, pos_a if ref_pos is None else ref_pos, charge, fragment_ids, formal_charges,
                cell=cell_a if ref_pos is None else None,
                overlay_dict=self._overlay_dict,
                atom_solid_types=atom_solid_types,
            )
            if ref_pos is None:
                pos_ref_in = _unwrap_fragments_pbc(z, pos_a, frag, cell_a) if cell_a is not None else pos_a
                ref = pos_ref_in.copy()
                # Only resolve molecular refgeom for non-bond-free fragments
                mol_idx = np.flatnonzero(~bf_mask)
                if len(mol_idx) > 0:
                    m_ref, gb, ga = refgeom.resolve_model_reference(
                        np.asarray(z, dtype=np.int64)[mol_idx], pos_ref_in[mol_idx], frag[mol_idx], fc[mol_idx]
                    )
                    ref[mol_idx] = m_ref
                    if graph_bonds is None and graph_angles is None and (gb or ga):
                        graph_bonds = [(int(mol_idx[a]), int(mol_idx[b]), float(r0)) for a, b, r0 in gb]
                        graph_angles = [(int(mol_idx[a]), int(mol_idx[b]), int(mol_idx[c]), float(th)) for a, b, c, th in ga]
            else:
                ref = np.asarray(ref_pos, dtype=np.float64).reshape(-1, 3)
                if len(ref) != len(z):
                    raise ValueError("ref_pos must have one row per atom")
        elif ref_pos is None:
            frag, fc = prepare_topology(z, pos_a, charge, fragment_ids, formal_charges, cell=cell_a)
            pos_ref_in = _unwrap_fragments_pbc(z, pos_a, frag, cell_a) if cell_a is not None else pos_a
            ref, gb, ga = refgeom.resolve_model_reference(z, pos_ref_in, frag, fc)
            if graph_bonds is None and graph_angles is None and (gb or ga):
                graph_bonds, graph_angles = gb, ga
        else:
            ref = np.asarray(ref_pos, dtype=np.float64).reshape(-1, 3)
            if len(ref) != len(z):
                raise ValueError("ref_pos must have one row per atom")
            frag, fc = prepare_topology(z, ref, charge, fragment_ids, formal_charges, cell=None)
        super().setup(z, pos_a, charge, spin, frag, fc)
        self.pos = pos_a.copy()
        self.ref_pos = ref
        self.cell = cell_a
        self.graph_bonds = graph_bonds
        self.graph_angles = graph_angles
        self.atom_solid_types = resolved_solid
        self.model = msp_core.ShellffModel(
            self.table,
            self.z,
            ref,
            frag,
            fc,
            graph_bonds=graph_bonds,
            graph_angles=graph_angles,
            atom_solid_types=resolved_solid,
        )
        return self

    def _compute_resolved(self, pos, cell, msp_kwargs: dict) -> dict:
        pos_a = np.ascontiguousarray(pos, dtype=np.float64).reshape(-1, 3)
        if cell is not None:
            r = self.model.eval(pos_a, cell=np.ascontiguousarray(cell, dtype=np.float64), **msp_kwargs)
            return {
                "energy": float(r["energy"]),
                "forces": np.asarray(r["forces"], dtype=np.float64),
                "virial": np.asarray(r["virial"], dtype=np.float64),
                "stress": np.asarray(r["stress"], dtype=np.float64),
                "charges": np.asarray(r["charges"], dtype=np.float64),
                "induced_dipoles": np.asarray(r["dipoles"], dtype=np.float64) if r.get("dipoles") is not None else None,
                "pcg_iters": int(r.get("pcg_iters", 0)),
                **{k: r[k] for k in ("charge_prediction", "charge_residual") if k in r},
            }
        r = self.model.eval(pos_a, **msp_kwargs)
        return {
            "energy": float(r["energy"]),
            "forces": np.asarray(r["forces"], dtype=np.float64),
            "charges": np.asarray(r["charges"], dtype=np.float64),
            "dipole": np.asarray(r["dipole"], dtype=np.float64),
            "induced_dipoles": np.asarray(r["dipoles"], dtype=np.float64) if r.get("dipoles") is not None else None,
            "pcg_iters": int(r.get("pcg_iters", 0)),
        }

    def compute(self, pos, cell=None, **eval_kwargs) -> dict:
        eff_cell = self.cell if cell is None else np.asarray(cell, dtype=np.float64).reshape(3, 3)
        cfg, resolved_dev, backend, msp_kwargs = self._config_spec.resolve(
            is_pbc=(eff_cell is not None),
            call_overrides=eval_kwargs,
        )
        if not eval_kwargs:
            self._config = cfg
            self._resolved_device = resolved_dev
            self._backend = backend
            self.device = resolved_dev
        return self._compute_resolved(pos, eff_cell, msp_kwargs)

    @classmethod
    def from_atoms(
        cls,
        z,
        pos,
        *,
        charge: int = 0,
        spin: int = 1,
        cell=None,
        fragment_ids=None,
        formal_charges=None,
        ref_pos=None,
        atom_solid_types=None,
        device: str | None = None,
        mode: str | None = None,
        config: ShellffConfig | None = None,
        overlay=None,
        **kwargs,
    ) -> "ShellffEngine":
        """Zero-topology constructor from atomic numbers and coordinates (Angstrom)."""
        return cls(device=device, mode=mode, config=config, overlay=overlay, **kwargs).setup(
            z,
            pos,
            charge=charge,
            spin=spin,
            cell=cell,
            fragment_ids=fragment_ids,
            formal_charges=formal_charges,
            ref_pos=ref_pos,
            atom_solid_types=atom_solid_types,
        )

    def reset_warm_start(self) -> None:
        """Clear PCG and auxiliary dynamics history between independent trajectories."""
        if getattr(self, "model", None) is not None and hasattr(self.model, "reset_warm_start"):
            self.model.reset_warm_start()

    def optimize(self, pos, fmax=0.05, max_steps=500, callback=None, cell=None, **eval_kwargs):
        import msp_core

        eff_cell = self.cell if cell is None else np.asarray(cell, dtype=np.float64).reshape(3, 3)
        pos_a = np.ascontiguousarray(pos, dtype=np.float64).reshape(-1, 3)
        cfg, resolved_dev, backend, msp_kwargs = self._config_spec.resolve(
            is_pbc=(eff_cell is not None),
            call_overrides=eval_kwargs,
        )
        if not eval_kwargs:
            self._config = cfg
            self._resolved_device = resolved_dev
            self._backend = backend
            self.device = resolved_dev
        # optimize does not accept MD charge-dynamics keywords
        for dyn_key in ("charge_predict_tol", "xl_charge_tol", "xl_kappa"):
            if dyn_key in eval_kwargs and eval_kwargs[dyn_key] is not None:
                raise ValueError(f"{dyn_key!r} is not supported in optimize()")
            msp_kwargs.pop(dyn_key, None)
        if eff_cell is not None:
            return msp_core.optimize(
                self.model,
                pos_a,
                fmax=fmax,
                max_steps=max_steps,
                report_every=1,
                callback=callback,
                cell=np.ascontiguousarray(eff_cell, dtype=np.float64),
                **msp_kwargs,
            )
        return msp_core.optimize(
            self.model,
            pos_a,
            fmax=fmax,
            max_steps=max_steps,
            report_every=1,
            callback=callback,
            **msp_kwargs,
        )


try:
    from ase.calculators.calculator import Calculator as _ASECalculator
    from ase.calculators.calculator import all_changes as _ase_all_changes
except ImportError:  # pragma: no cover - optional ASE dependency
    _ASECalculator = object
    _ase_all_changes = ()


class ShellffCalculator(_ASECalculator):
    """ASE ``Calculator`` backed by :class:`ShellffEngine`.

    Supports both 0D molecules/clusters (``energy``, ``forces``, ``charges``, ``dipole``)
    and 3D periodic cells (``energy``, ``forces``, exact analytical Voigt-6 ``stress`` in
    ``eV/A^3``, ``charges``).

    Parameters
    ----------
    charge:
        Optional total integer charge. Falls back to ``atoms.info["charge"]``, then
        the sum of ``formal_charges`` / ``atoms.arrays["formal_q"]``, then ``0``.
    device:
        ``'auto'`` (default), ``'cpu'``, ``'cuda'``, or ``'cuda:N'``.
    mode:
        Accuracy/speed preset: ``'accurate'``, ``'default'`` (alias ``'standard'``),
        ``'fast'``, or ``'turbo'``. Mutually exclusive with ``config``.
    config:
        Optional :class:`ShellffConfig`. Precedence: explicit kwarg > ``config`` > ``mode`` preset.
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress", "charges", "dipole"]

    def __init__(
        self,
        charge: int | None = None,
        fragment_ids=None,
        formal_charges=None,
        overlay=None,
        atom_solid_types=None,
        *,
        device: str | None = None,
        mode: str | None = None,
        config: ShellffConfig | None = None,
        precision: str | None = None,
        pbc_method: str | None = None,
        spme_order: int | None = None,
        spme_grid_spacing: float | None = None,
        ewald_tol: float | None = None,
        r_cut_ewald: float | None = None,
        r_cut_disp: float | None = None,
        slab_axis: int | str | None = None,
        electric_field=None,
        pcg_tol: float | None = None,
        warm_start_order: int | None = None,
        tcg_steps: int | None = None,
        far_field: str | None = None,
        fmm_theta: float | None = None,
        fmm_leaf_size: int | None = None,
        cutoff_rcut: float | None = None,
        cutoff_alpha: float | None = None,
        charge_predict_tol: float | None = None,
        xl_charge_tol: float | None = None,
        xl_kappa: float | None = None,
        pbc_backend: str | None = None,
        **extra_kwargs,
    ):
        if _ASECalculator is object:
            raise ImportError("ShellffCalculator requires ASE (`pip install ase`)")
        ase_keys = {k: extra_kwargs.pop(k) for k in ("restart", "label", "atoms", "directory") if k in extra_kwargs}
        overrides = {
            "precision": precision,
            "pbc_method": pbc_method,
            "spme_order": spme_order,
            "spme_grid_spacing": spme_grid_spacing,
            "ewald_tol": ewald_tol,
            "r_cut_ewald": r_cut_ewald,
            "r_cut_disp": r_cut_disp,
            "slab_axis": slab_axis,
            "electric_field": electric_field,
            "pcg_tol": pcg_tol,
            "warm_start_order": warm_start_order,
            "tcg_steps": tcg_steps,
            "far_field": far_field,
            "fmm_theta": fmm_theta,
            "fmm_leaf_size": fmm_leaf_size,
            "cutoff_rcut": cutoff_rcut,
            "cutoff_alpha": cutoff_alpha,
            "charge_predict_tol": charge_predict_tol,
            "xl_charge_tol": xl_charge_tol,
            "xl_kappa": xl_kappa,
            **extra_kwargs,
        }
        self._config_spec = CalculatorConfigSpec(
            device=device,
            mode=mode,
            config=config,
            pbc_backend=pbc_backend,
            overrides=overrides,
            owner="ShellffCalculator()",
        )
        init_atoms = ase_keys.get("atoms")
        init_is_pbc = None
        if init_atoms is not None:
            pbc_a = np.asarray(init_atoms.get_pbc(), dtype=bool)
            if pbc_a.any() and not pbc_a.all():
                raise ValueError("ShellFF PBC requires either all-True (3D) or all-False (0D) pbc")
            init_is_pbc = bool(pbc_a.all())
        cfg, resolved_dev, backend, eval_kwargs = self._config_spec.resolve(is_pbc=init_is_pbc)
        self._config: ShellffConfig = cfg
        self._resolved_device: str = resolved_dev
        self._backend: str = backend
        self._eval_kwargs: dict = eval_kwargs

        super().__init__(**ase_keys)
        self._charge_explicit = charge is not None
        self._charge = 0 if charge is None else int(charge)
        self._fragment_ids = fragment_ids
        self._formal_charges = formal_charges
        self._overlay = overlay
        self._atom_solid_types = atom_solid_types
        self._engine: ShellffEngine | None = None
        self._sig: tuple | None = None
        self._atoms_ref = None

    @property
    def config(self) -> ShellffConfig:
        """Resolved immutable :class:`ShellffConfig` for this calculator."""
        return self._config

    @property
    def resolved_device(self) -> str:
        """Resolved execution device (``'cpu'`` or ``'cuda:N'``)."""
        return self._resolved_device

    @property
    def backend(self) -> str:
        """Resolved evaluation backend label (``'cpu'``, ``'cuda'``, or ``'cuda-mixed'``)."""
        return self._backend

    def reset_warm_start(self) -> None:
        """Clear solver history and invalidate any cached extended-dynamics frame."""
        if self._engine is not None:
            self._engine.reset_warm_start()
        if self._config.xl_charge_tol is not None or self._eval_kwargs.get("xl_charge_tol") is not None:
            self.results.clear()

    def _resolve_atoms_metadata(self, atoms, is_pbc: bool):
        z = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
        frag = self._fragment_ids
        if frag is None and "fragment_id" in atoms.arrays:
            frag = atoms.arrays["fragment_id"]
        fc = self._formal_charges
        if fc is None and "formal_q" in atoms.arrays:
            fc = atoms.arrays["formal_q"]
        if self._charge_explicit:
            q = self._charge
        elif "charge" in atoms.info:
            q = int(atoms.info["charge"])
        elif fc is not None:
            q = int(round(float(np.asarray(fc, dtype=np.float64).sum())))
        else:
            q = 0

        ast = self._atom_solid_types
        if ast is None and "shellff_type" in atoms.arrays:
            ast = [
                None if (x is None or str(x).strip() in ("", "_", "None")) else str(x)
                for x in atoms.arrays["shellff_type"]
            ]

        frag_sig = None if frag is None else np.asarray(frag, dtype=np.int64).tobytes()
        fc_sig = None if fc is None else np.asarray(fc, dtype=np.float64).tobytes()
        sig = (z.tobytes(), q, is_pbc, tuple(ast) if ast is not None else None, frag_sig, fc_sig)
        return z, q, frag, fc, ast, sig

    def check_state(self, atoms, tol=1e-15):
        changes = super().check_state(atoms, tol=tol)
        if not changes and self._sig is not None and atoms is not None:
            pbc = np.asarray(atoms.get_pbc(), dtype=bool)
            if not (pbc.any() and not pbc.all()):
                _, _, _, _, _, sig = self._resolve_atoms_metadata(atoms, bool(pbc.all()))
                if sig != self._sig:
                    changes.append("shellff_metadata")
        return changes

    def calculate(self, atoms=None, properties=("energy",), system_changes=_ase_all_changes):
        import weakref

        same_atoms = (
            atoms is not None
            and self._atoms_ref is not None
            and self._atoms_ref() is atoms
        )
        super().calculate(atoms, properties, system_changes)
        pos = np.asarray(self.atoms.get_positions(), dtype=np.float64)
        pbc = np.asarray(self.atoms.get_pbc(), dtype=bool)
        if pbc.any() and not pbc.all():
            raise ValueError("ShellFF PBC requires either all-True (3D) or all-False (0D) pbc")
        is_pbc = bool(pbc.all())
        cell = np.asarray(self.atoms.get_cell().array, dtype=np.float64) if is_pbc else None

        cfg, resolved_dev, backend, msp_kwargs = self._config_spec.resolve(is_pbc=is_pbc)
        self._config = cfg
        self._resolved_device = resolved_dev
        self._backend = backend
        self._eval_kwargs = msp_kwargs

        z, q, frag, fc, ast, sig = self._resolve_atoms_metadata(self.atoms, is_pbc)
        if (
            self._engine is None
            or self._sig != sig
            or "numbers" in system_changes
            or not same_atoms
        ):
            self._engine = ShellffEngine(device="cpu", mode="accurate", overlay=self._overlay).setup(
                z,
                pos,
                charge=q,
                fragment_ids=frag,
                formal_charges=fc,
                cell=cell,
                atom_solid_types=ast,
            )
            self._sig = sig
            self._atoms_ref = weakref.ref(atoms) if atoms is not None else None
        res = self._engine._compute_resolved(pos, cell, msp_kwargs)
        self.results = {
            "energy": float(res["energy"]),
            "free_energy": float(res["energy"]),
            "forces": np.asarray(res["forces"], dtype=np.float64),
            "charges": np.asarray(res["charges"], dtype=np.float64),
        }
        if is_pbc:
            for key in ("pcg_iters", "charge_prediction", "charge_residual"):
                if key in res:
                    self.results[key] = res[key]
            s = np.asarray(res["stress"], dtype=np.float64)
            # ASE Voigt-6 order: (xx, yy, zz, yz, xz, xy) in eV/A^3
            self.results["stress"] = np.array(
                [s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]],
                dtype=np.float64,
            )
        elif "dipole" in res:
            self.results["dipole"] = np.asarray(res["dipole"], dtype=np.float64)


def make_ase_calculator(
    charge: int | None = None,
    fragment_ids=None,
    formal_charges=None,
    overlay=None,
    atom_solid_types=None,
    **eval_kwargs,
) -> ShellffCalculator:
    """Deprecated backward-compatible alias returning :class:`ShellffCalculator`."""
    warnings.warn(
        "make_ase_calculator() is deprecated and will be removed in a future release; "
        "use ShellffCalculator() directly.",
        DeprecationWarning,
        stacklevel=2,
    )
    return ShellffCalculator(
        charge=charge,
        fragment_ids=fragment_ids,
        formal_charges=formal_charges,
        overlay=overlay,
        atom_solid_types=atom_solid_types,
        **eval_kwargs,
    )


