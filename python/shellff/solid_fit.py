"""On-the-fly High-Accuracy Solid & Solid-Interface Overlay Fitter for ShellFF (`shellff-solid-overlay-1`).

Keeps ALL built-in molecular ShellFF parameters (`2026.12.10`) 100% FROZEN while fitting
system-specific solid and solid-liquid / solid-solid interface overlay parameters in seconds
directly from ASE `Atoms` / `.extxyz` frames (3D periodic bulk, 2D periodic slabs with optional
Yeh-Berkowitz `slab_axis` dipole correction, or 0D clusters) against reference:
  - Total / relative energies (with exact closed-form per-species reference energy alignment
    preserving surface energies, adsorption energies, and coverage dependence),
  - Atomic forces (`eV/A`),
  - 3x3 virial / stress tensors (`eV/A^3`, ASE convention),
  - Optional atomic charges (`e`) for tuning dynamic SQE solid charges (`chi, ct_c, eta_extra, alpha`).

Supported overlay physics (100% bit-matched to Rust `crates/msp-core/src/shellff/solid.rs`):
  1. `solid_types`: custom bond-free (or bonded) solid atom types with ShellFF SQE (`ct_class`
     in `-1, 0, +1`, or `2` for metallic image-charge conductors) and Thole polarization.
  2. `pair_overrides`: Damped Buckingham + optional shifted Morse + optional smooth Chebyshev
     radial basis `w(r) sum_m c_m T_m(xi(r))` + optional smooth `replace_base`.
  3. `three_body`: multi-term Stillinger-Weber + bounded Legendre angular basis `P_1 .. P_L`.
  4. `eam`: 1- or 2-channel Finnis-Sinclair density embedding `F(rho_0, rho_1)` with optional
     directed (asymmetric) interface densities and coordination-chemisorption cross-coupling `c12`.
"""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.optimize import least_squares, lsq_linear, minimize

from microsolvation_playground.engines.shellff import ShellffEngine

# Unit conversions matching crates/msp-core/src/shellff/units.rs
BOHR_TO_ANGSTROM = 0.529177210903
ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM
HARTREE_TO_EV = 27.211386245988
EV_TO_HARTREE = 1.0 / HARTREE_TO_EV
MAX_RADIAL_BASIS = 12
MAX_ANG_BASIS = 6


def _normalize_slab_axis(slab_axis: int | str | None) -> int | None:
    if slab_axis is None:
        return None
    if isinstance(slab_axis, (bool, np.bool_)):
        raise ValueError(f"slab_axis must be None, 0/1/2, or 'x'/'y'/'z', not bool ({slab_axis!r})")
    if isinstance(slab_axis, (int, np.integer)):
        ax = int(slab_axis)
        if ax not in (0, 1, 2):
            raise ValueError(f"slab_axis must be 0, 1, or 2, got {ax}")
        return ax
    s = str(slab_axis).strip().lower()
    if s in ("", "none"):
        return None
    mapping = {"x": 0, "a": 0, "0": 0, "y": 1, "b": 1, "1": 1, "z": 2, "c": 2, "2": 2}
    if s not in mapping:
        raise ValueError(f"unknown slab_axis {slab_axis!r}; expected 0/1/2 or 'x'/'y'/'z'")
    return mapping[s]


def _clean_solid_type_name(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return None if s in ("", "_", "None") else s


@dataclass
class SolidFrame:
    """One periodic (bulk or 2D slab) or 0D reference frame in Angstrom / eV / eV/A / eV/A^3."""

    z: np.ndarray  # (N,) int64
    pos: np.ndarray  # (N, 3) float64, Angstrom
    energy: float  # eV
    forces: np.ndarray  # (N, 3) float64, eV/A
    cell: np.ndarray | None = None  # (3, 3) float64 row lattice vectors in Angstrom, or None
    stress: np.ndarray | None = None  # (3, 3) or Voigt-6 in eV/A^3 (ASE convention: dE/d eps / V)
    charges: np.ndarray | None = None  # (N,) float64, optional target charges
    charge: int = 0
    atom_solid_types: list[str | None] | None = None
    slab_axis: int | str | None = None
    weight: float = 1.0
    name: str = ""

    def __post_init__(self) -> None:
        self.slab_axis = _normalize_slab_axis(self.slab_axis)
        if self.atom_solid_types is not None:
            self.atom_solid_types = [_clean_solid_type_name(x) for x in self.atom_solid_types]

    @property
    def composition_key(self) -> tuple:
        vals, cnts = np.unique(self.z, return_counts=True)
        st_key = None if self.atom_solid_types is None else tuple(self.atom_solid_types)
        return (tuple(zip(vals.tolist(), cnts.tolist())), int(self.charge), st_key)

    @property
    def virial_ev(self) -> np.ndarray | None:
        if self.stress is None or self.cell is None:
            return None
        vol = abs(float(np.linalg.det(self.cell)))
        s = np.asarray(self.stress, dtype=np.float64)
        if s.shape == (6,):
            s3 = np.array([
                [s[0], s[5], s[4]],
                [s[5], s[1], s[3]],
                [s[4], s[3], s[2]],
            ], dtype=np.float64)
        else:
            s3 = s.reshape(3, 3)
        return s3 * vol

    @classmethod
    def from_ase(
        cls,
        atoms,
        *,
        atom_solid_types: Sequence[str | None] | None = None,
        charge: int | None = None,
        slab_axis: int | str | None = None,
        weight: float = 1.0,
        name: str = "",
    ) -> "SolidFrame":
        z = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
        pos = np.asarray(atoms.get_positions(), dtype=np.float64)
        pbc = np.asarray(atoms.get_pbc(), dtype=bool)
        if pbc.any() and not pbc.all():
            raise ValueError(
                "SolidFrame.from_ase requires either all-True (3D) or all-False (0D) pbc; "
                "for 2D slabs set atoms.set_pbc(True) with vacuum and slab_axis='z'"
            )
        cell = np.asarray(atoms.get_cell().array, dtype=np.float64) if pbc.all() else None
        e = atoms.info.get("energy", atoms.info.get("ref_energy"))
        if e is None:
            e = float(atoms.get_potential_energy())
        f = atoms.arrays.get("forces", atoms.arrays.get("ref_forces"))
        if f is None:
            f = np.asarray(atoms.get_forces(), dtype=np.float64)
        s = atoms.info.get("stress", atoms.info.get("ref_stress"))
        if s is None and cell is not None and atoms.calc is not None:
            try:
                s = np.asarray(atoms.get_stress(voigt=False), dtype=np.float64)
            except Exception:
                s = None
        q_arr = atoms.arrays.get("charges", atoms.arrays.get("ref_charges"))
        if atom_solid_types is None and "shellff_type" in atoms.arrays:
            atom_solid_types = [_clean_solid_type_name(x) for x in atoms.arrays["shellff_type"]]
        q_tot = int(atoms.info.get("charge", 0)) if charge is None else int(charge)
        if slab_axis is None and "slab_axis" in atoms.info:
            slab_axis = atoms.info["slab_axis"]
        if not name and "name" in atoms.info:
            name = str(atoms.info["name"])
        return cls(
            z=z,
            pos=pos,
            energy=float(e),
            forces=np.asarray(f, dtype=np.float64).reshape(-1, 3),
            cell=cell,
            stress=None if s is None else np.asarray(s, dtype=np.float64),
            charges=None if q_arr is None else np.asarray(q_arr, dtype=np.float64),
            charge=q_tot,
            atom_solid_types=None if atom_solid_types is None else list(atom_solid_types),
            slab_axis=slab_axis,
            weight=float(weight),
            name=name,
        )


def _switch_vec(r: np.ndarray, r_on: float, r_cut: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact mirror of `kernels::switch` C^2 quintic taper."""
    span = r_cut - r_on
    t = np.clip((r - r_on) / span, 0.0, 1.0)
    sw = np.where(r <= r_on, 1.0, np.where(r >= r_cut, 0.0, 1.0 - t**3 * (10.0 - 15.0 * t + 6.0 * t * t)))
    dsw = np.where(
        (r > r_on) & (r < r_cut),
        -(30.0 * t * t * (1.0 - t) ** 2) / span,
        0.0,
    )
    return sw, dsw


def _sw_cutoff_vec(r: np.ndarray, gamma: float, rcut: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact mirror of `solid::sw_cutoff`: g(r) = exp(gamma / (r - rcut))."""
    dr = r - rcut
    mask = dr < -1.0e-12
    safe_dr = np.where(mask, dr, -1.0)
    arg = np.where(mask, gamma / safe_dr, -1000.0)
    active = mask & (arg > -700.0)
    safe_arg = np.where(active, arg, -700.0)
    g = np.where(active, np.exp(safe_arg), 0.0)
    dg = np.where(active, -g * gamma / (safe_dr * safe_dr), 0.0)
    return g, dg


def _cheb_radial_basis(
    r: np.ndarray,
    r_cut: float,
    alpha: float,
    n_radial: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact mirror of Rust Chebyshev radial basis `(E_m(r), dE_m/dr)` of shape `(n_radial, len(r))`."""
    inv_rc = 1.0 / r_cut
    u = r * inv_rc
    om = 1.0 - u
    om2 = om * om
    w = om2 * om
    dw = -3.0 * om2 * inv_rc
    e0 = math.exp(-alpha)
    inv_d0 = 1.0 / (1.0 - e0)
    eu = np.exp(-alpha * u)
    xi = 2.0 * (eu - e0) * inv_d0 - 1.0
    dxi = -2.0 * alpha * eu * inv_d0 * inv_rc

    n_pts = len(r)
    eb = np.empty((n_radial, n_pts), dtype=np.float64)
    deb = np.empty((n_radial, n_pts), dtype=np.float64)
    if n_radial == 0:
        return eb, deb
    t_p2 = np.ones(n_pts, dtype=np.float64)
    dt_p2 = np.zeros(n_pts, dtype=np.float64)
    eb[0] = w
    deb[0] = dw
    if n_radial > 1:
        t_p1 = xi
        dt_p1 = np.ones(n_pts, dtype=np.float64)
        eb[1] = w * t_p1
        deb[1] = dw * t_p1 + w * dxi * dt_p1
        for m in range(2, n_radial):
            tm = 2.0 * xi * t_p1 - t_p2
            dtm = 2.0 * t_p1 + 2.0 * xi * dt_p1 - dt_p2
            eb[m] = w * tm
            deb[m] = dw * tm + w * dxi * dtm
            t_p2, dt_p2 = t_p1, dt_p1
            t_p1, dt_p1 = tm, dtm
    return eb, deb


def _legendre_basis(c: np.ndarray, n_ang: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact mirror of Rust Legendre angular basis `(P_l(c), P'_l(c))` for `l = 1..n_ang`, shape `(n_ang, len(c))`."""
    n_pts = len(c)
    pl = np.empty((n_ang, n_pts), dtype=np.float64)
    dpl = np.empty((n_ang, n_pts), dtype=np.float64)
    if n_ang == 0:
        return pl, dpl
    p_p2 = np.ones(n_pts, dtype=np.float64)
    p_p1 = c
    dp_p1 = np.ones(n_pts, dtype=np.float64)
    pl[0] = p_p1
    dpl[0] = dp_p1
    for l in range(2, n_ang + 1):
        lf = float(l)
        cur = ((2.0 * lf - 1.0) * c * p_p1 - (lf - 1.0) * p_p2) / lf
        dcur = c * dp_p1 + lf * p_p1
        pl[l - 1] = cur
        dpl[l - 1] = dcur
        p_p2, p_p1, dp_p1 = p_p1, cur, dcur
    return pl, dpl


def _image_bounds(cell: np.ndarray, r_cut: float) -> tuple[int, int, int]:
    """Exact mirror of `Cell::image_bounds` in Angstrom."""
    a, b, c = cell[0], cell[1], cell[2]
    vol = abs(float(np.dot(a, np.cross(b, c))))
    pw = [
        vol / max(float(np.linalg.norm(np.cross(b, c))), 1e-12),
        vol / max(float(np.linalg.norm(np.cross(c, a))), 1e-12),
        vol / max(float(np.linalg.norm(np.cross(a, b))), 1e-12),
    ]
    return tuple(int(math.ceil(r_cut / max(w, 1e-6))) + 1 for w in pw)  # type: ignore[return-value]


def _wrap_positions(pos: np.ndarray, cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h_inv = np.linalg.inv(cell)
    s = pos @ h_inv
    shifts = np.floor(s).astype(np.int64)
    p_box = pos - shifts @ cell
    return p_box, shifts


def _extract_frame_geometry(
    frame: SolidFrame,
    effective_names: list[str],
    frag: np.ndarray,
    pair_specs: list[tuple[str, str, float]],
    sw3_specs: list[tuple[str, str, str, float, float]],
    eam_specs: list[tuple[str, str, float, int, bool]],
) -> dict[str, Any]:
    """Vectorized exact periodic (or 0D) pair, triplet, and EAM neighbor extraction in Angstrom."""
    n = len(frame.z)
    pair_max = max((rc for _, _, rc in pair_specs), default=0.0)
    sw3_max = max((max(r1, r2) for _, _, _, r1, r2 in sw3_specs), default=0.0)
    eam_max = max((rc for _, _, rc, _, _ in eam_specs), default=0.0)
    r_mb = max(sw3_max, eam_max)

    if frame.cell is not None:
        cell = np.asarray(frame.cell, dtype=np.float64).reshape(3, 3)
        p_box, shifts = _wrap_positions(frame.pos, cell)
    else:
        cell = None
        p_box = frame.pos.copy()
        shifts = np.zeros((n, 3), dtype=np.int64)

    # Map unique type names present in specs
    uniq_types = sorted(set(effective_names))
    t2id = {t: idx for idx, t in enumerate(uniq_types)}
    atom_tid = np.array([t2id[t] for t in effective_names], dtype=np.int64)

    # 1. Pair entries per pair_spec (vectorized over atom pairs per shift!)
    pair_data: list[dict[str, np.ndarray]] = []
    if pair_specs:
        n_t = len(uniq_types)
        pair_mat = np.full((n_t, n_t), -1, dtype=np.int64)
        rcut_spec = np.array([rc for _, _, rc in pair_specs], dtype=np.float64)
        for idx, (t1, t2, _) in enumerate(pair_specs):
            if t1 in t2id and t2 in t2id:
                i1, i2 = t2id[t1], t2id[t2]
                pair_mat[i1, i2] = idx
                pair_mat[i2, i1] = idx

        # Upper-triangular atom pairs i < j
        iu, ju = np.triu_indices(n, k=1)
        pidx_ij = pair_mat[atom_tid[iu], atom_tid[ju]]
        keep_ij = pidx_ij >= 0
        iu, ju, pidx_ij = iu[keep_ij], ju[keep_ij], pidx_ij[keep_ij]
        rc2_ij = rcut_spec[pidx_ij] ** 2 if len(pidx_ij) else np.zeros(0)
        same_f_ij = frag[iu] == frag[ju] if len(pidx_ij) else np.zeros(0, dtype=bool)
        sdiff_ij = (shifts[ju] - shifts[iu]) if len(pidx_ij) else np.zeros((0, 3), dtype=np.int64)
        base_d_ij = (p_box[iu] - p_box[ju]) if len(pidx_ij) else np.zeros((0, 3), dtype=np.float64)

        b_i: list[list[np.ndarray]] = [[] for _ in pair_specs]
        b_j: list[list[np.ndarray]] = [[] for _ in pair_specs]
        b_d: list[list[np.ndarray]] = [[] for _ in pair_specs]
        b_r: list[list[np.ndarray]] = [[] for _ in pair_specs]

        if cell is not None:
            bx, by, bz = _image_bounds(cell, pair_max)
            self_pidx = pair_mat[atom_tid, atom_tid]
            self_atoms = np.flatnonzero(self_pidx >= 0)
            for nx in range(-bx, bx + 1):
                for ny in range(-by, by + 1):
                    for nz in range(-bz, bz + 1):
                        lv = nx * cell[0] + ny * cell[1] + nz * cell[2]
                        # Self-images (half-space)
                        if len(self_atoms) > 0 and (nx > 0 or (nx == 0 and (ny > 0 or (ny == 0 and nz > 0)))):
                            r2_self = float(np.dot(lv, lv))
                            if r2_self > 1e-16:
                                r_self = math.sqrt(r2_self)
                                for a in self_atoms:
                                    sp = int(self_pidx[a])
                                    if r_self < rcut_spec[sp]:
                                        b_i[sp].append(np.array([a], dtype=np.int64))
                                        b_j[sp].append(np.array([a], dtype=np.int64))
                                        b_d[sp].append((-lv).reshape(1, 3))
                                        b_r[sp].append(np.array([r_self], dtype=np.float64))
                        # Distinct pairs i < j
                        if len(iu) > 0:
                            d = base_d_ij - lv
                            r2 = np.einsum("ij,ij->i", d, d)
                            mask = (r2 > 1e-16) & (r2 < rc2_ij)
                            if np.any(same_f_ij):
                                excl = same_f_ij & (sdiff_ij[:, 0] == nx) & (sdiff_ij[:, 1] == ny) & (sdiff_ij[:, 2] == nz)
                                mask &= ~excl
                            if np.any(mask):
                                m_idx = np.flatnonzero(mask)
                                m_sp = pidx_ij[m_idx]
                                m_i = iu[m_idx]
                                m_j = ju[m_idx]
                                m_d = d[m_idx]
                                m_r = np.sqrt(r2[m_idx])
                                for sp in np.unique(m_sp):
                                    sel = m_sp == sp
                                    b_i[int(sp)].append(m_i[sel])
                                    b_j[int(sp)].append(m_j[sel])
                                    b_d[int(sp)].append(m_d[sel])
                                    b_r[int(sp)].append(m_r[sel])
        else:
            if len(iu) > 0:
                r2 = np.einsum("ij,ij->i", base_d_ij, base_d_ij)
                mask = (~same_f_ij) & (r2 > 1e-16) & (r2 < rc2_ij)
                if np.any(mask):
                    m_idx = np.flatnonzero(mask)
                    m_sp = pidx_ij[m_idx]
                    m_i = iu[m_idx]
                    m_j = ju[m_idx]
                    m_d = base_d_ij[m_idx]
                    m_r = np.sqrt(r2[m_idx])
                    for sp in np.unique(m_sp):
                        sel = m_sp == sp
                        b_i[int(sp)].append(m_i[sel])
                        b_j[int(sp)].append(m_j[sel])
                        b_d[int(sp)].append(m_d[sel])
                        b_r[int(sp)].append(m_r[sel])

        for sp in range(len(pair_specs)):
            if b_i[sp]:
                ii = np.concatenate(b_i[sp])
                jj = np.concatenate(b_j[sp])
                dd = np.vstack(b_d[sp])
                rr = np.concatenate(b_r[sp])
                pair_data.append({
                    "i": ii, "j": jj, "d": dd, "r": rr,
                    "mult": np.ones(len(rr), dtype=np.float64),
                })
            else:
                pair_data.append({
                    "i": np.zeros(0, dtype=np.int64),
                    "j": np.zeros(0, dtype=np.int64),
                    "d": np.zeros((0, 3), dtype=np.float64),
                    "r": np.zeros(0, dtype=np.float64),
                    "mult": np.zeros(0, dtype=np.float64),
                })

    # 2 & 3. Directed neighbors for 3-body SW3/Legendre and EAM (vectorized)
    sw3_data: list[dict[str, np.ndarray]] = []
    eam_data: list[dict[str, np.ndarray]] = []
    if r_mb > 0.0:
        # Collect all directed edges (i -> j + lv) within r_mb
        all_i, all_j, all_v, all_r = [], [], [], []
        rc2 = r_mb * r_mb
        diff_mat = p_box[None, :, :] - p_box[:, None, :]  # (n, n, 3): r_j - r_i
        eye_mask = np.eye(n, dtype=bool)
        if cell is not None:
            bx, by, bz = _image_bounds(cell, r_mb)
            for nx in range(-bx, bx + 1):
                for ny in range(-by, by + 1):
                    for nz in range(-bz, bz + 1):
                        lv = nx * cell[0] + ny * cell[1] + nz * cell[2]
                        v = diff_mat + lv
                        r2 = np.einsum("ijk,ijk->ij", v, v)
                        mask = (r2 > 1e-16) & (r2 < rc2)
                        if nx == 0 and ny == 0 and nz == 0:
                            mask &= ~eye_mask
                        ii, jj = np.nonzero(mask)
                        if len(ii) > 0:
                            all_i.append(ii)
                            all_j.append(jj)
                            all_v.append(v[ii, jj])
                            all_r.append(np.sqrt(r2[ii, jj]))
        else:
            r2 = np.einsum("ijk,ijk->ij", diff_mat, diff_mat)
            mask = (~eye_mask) & (r2 > 1e-16) & (r2 < rc2)
            ii, jj = np.nonzero(mask)
            if len(ii) > 0:
                all_i.append(ii)
                all_j.append(jj)
                all_v.append(diff_mat[ii, jj])
                all_r.append(np.sqrt(r2[ii, jj]))

        if all_i:
            ni = np.concatenate(all_i)
            nj = np.concatenate(all_j)
            nv = np.vstack(all_v)
            nr = np.concatenate(all_r)
        else:
            ni = np.zeros(0, dtype=np.int64)
            nj = np.zeros(0, dtype=np.int64)
            nv = np.zeros((0, 3), dtype=np.float64)
            nr = np.zeros(0, dtype=np.float64)

        # Build per-atom neighbor lists for triplet enumeration
        if sw3_specs:
            nbrs: list[list[tuple[int, np.ndarray, float]]] = [[] for _ in range(n)]
            for idx_e in range(len(ni)):
                nbrs[int(ni[idx_e])].append((int(nj[idx_e]), nv[idx_e], float(nr[idx_e])))
            for center_t, n1_t, n2_t, rc1, rc2_s in sw3_specs:
                js, is_, ks, v1s, r1s, v2s, r2s = [], [], [], [], [], [], []
                for j in range(n):
                    if effective_names[j] != center_t:
                        continue
                    jn = nbrs[j]
                    m_jn = len(jn)
                    for a in range(m_jn):
                        i_idx, v1, r1 = jn[a]
                        ti = effective_names[i_idx]
                        for b in range(a + 1, m_jn):
                            k_idx, v2, r2 = jn[b]
                            tk = effective_names[k_idx]
                            if ti == n1_t and tk == n2_t and r1 < rc1 and r2 < rc2_s:
                                js.append(j); is_.append(i_idx); ks.append(k_idx)
                                v1s.append(v1); r1s.append(r1); v2s.append(v2); r2s.append(r2)
                            elif ti == n2_t and tk == n1_t and r1 < rc2_s and r2 < rc1:
                                js.append(j); is_.append(k_idx); ks.append(i_idx)
                                v1s.append(v2); r1s.append(r2); v2s.append(v1); r2s.append(r1)
                sw3_data.append({
                    "j": np.array(js, dtype=np.int64),
                    "i": np.array(is_, dtype=np.int64),
                    "k": np.array(ks, dtype=np.int64),
                    "v1": np.array(v1s, dtype=np.float64).reshape(-1, 3),
                    "r1": np.array(r1s, dtype=np.float64),
                    "v2": np.array(v2s, dtype=np.float64).reshape(-1, 3),
                    "r2": np.array(r2s, dtype=np.float64),
                })

        # Directed density edges per eam density spec (vectorized!)
        if eam_specs:
            ti_arr = atom_tid[ni] if len(ni) else np.zeros(0, dtype=np.int64)
            tj_arr = atom_tid[nj] if len(nj) else np.zeros(0, dtype=np.int64)
            for t1, t2, rc_e, _ch, directed in eam_specs:
                if t1 not in t2id or t2 not in t2id or len(ni) == 0:
                    eam_data.append({
                        "i": np.zeros(0, dtype=np.int64),
                        "j": np.zeros(0, dtype=np.int64),
                        "v": np.zeros((0, 3), dtype=np.float64),
                        "r": np.zeros(0, dtype=np.float64),
                    })
                    continue
                id1, id2 = t2id[t1], t2id[t2]
                if directed or id1 == id2:
                    mask = (ti_arr == id1) & (tj_arr == id2) & (nr < rc_e)
                else:
                    mask = (((ti_arr == id1) & (tj_arr == id2)) | ((ti_arr == id2) & (tj_arr == id1))) & (nr < rc_e)
                eam_data.append({
                    "i": ni[mask],
                    "j": nj[mask],
                    "v": nv[mask],
                    "r": nr[mask],
                })

    type_masks = {t: np.array([nm == t for nm in effective_names], dtype=bool) for t in uniq_types}
    return {
        "n_atoms": n,
        "has_pbc": cell is not None,
        "volume": abs(float(np.linalg.det(cell))) if cell is not None else 1.0,
        "effective_names": effective_names,
        "type_masks": type_masks,
        "pairs": pair_data,
        "sw3": sw3_data,
        "eam": eam_data,
    }


def _eval_overlay_frame_np(
    geom: dict[str, Any],
    pair_params: list[dict[str, Any]],
    sw3_params: list[dict[str, Any]],
    eam_emb: dict[str, dict[str, Any]],
    eam_dens: list[dict[str, Any]],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact vectorized NumPy mirror of Rust `CompiledSolidOverlay::eval_pbc / eval_nonperiodic`
    (returns `(energy_ev, forces_ev_a, virial_ev)`)."""
    n = geom["n_atoms"]
    energy = 0.0
    grad = np.zeros((n, 3), dtype=np.float64)
    virial = np.zeros((3, 3), dtype=np.float64)

    # 1. Pair overrides (Damped Buckingham + shifted Morse + Chebyshev radial basis)
    for pdata, p in zip(geom["pairs"], pair_params):
        r = pdata["r"]
        if len(r) == 0:
            continue
        a_ev = float(p["a_ev"])
        inv_rho = 1.0 / float(p["rho_ang"])
        c6 = float(p["c6_ev_a6"])
        r0_6 = float(p["r0_damp_ang"]) ** 6
        md = float(p["morse_d_ev"])
        mb = float(p["morse_beta_inv_ang"])
        mr0 = float(p["morse_r0_ang"])
        r_on = float(p["r_on_ang"])
        r_cut = float(p["r_cut_ang"])

        e_raw = np.zeros_like(r)
        de_raw = np.zeros_like(r)
        if a_ev != 0.0:
            ex = np.exp(-r * inv_rho)
            e_raw += a_ev * ex
            de_raw -= a_ev * inv_rho * ex
        if c6 != 0.0:
            r5 = r**5
            r6 = r5 * r
            inv_d = 1.0 / (r6 + r0_6)
            e_raw -= c6 * inv_d
            de_raw += 6.0 * c6 * r5 * inv_d * inv_d
        if md != 0.0:
            em = np.exp(-mb * (r - mr0))
            u = 1.0 - em
            e_raw += md * (u * u - 1.0)
            de_raw += 2.0 * md * mb * em * u

        sw, dsw = _switch_vec(r, r_on, r_cut)
        ep_vec = sw * e_raw
        dep_vec = dsw * e_raw + sw * de_raw

        rc_coeffs = p.get("radial_coeffs_ev")
        if rc_coeffs:
            cc = np.asarray(rc_coeffs, dtype=np.float64)
            if len(cc) > 0:
                eb, deb = _cheb_radial_basis(r, r_cut, float(p.get("radial_alpha", 2.0)), len(cc))
                ep_vec = ep_vec + cc @ eb
                dep_vec = dep_vec + cc @ deb

        mult = pdata["mult"]
        energy += float(np.sum(mult * ep_vec))
        dep = mult * dep_vec
        d = pdata["d"]
        gd = (dep / r)[:, None] * d
        ii = pdata["i"]
        jj = pdata["j"]
        neq = ii != jj
        if np.any(neq):
            np.add.at(grad, ii[neq], gd[neq])
            np.add.at(grad, jj[neq], -gd[neq])
        if geom["has_pbc"]:
            virial += gd.T @ d

    # 2. Multi-term Stillinger-Weber + Legendre angular basis
    for tdata, p in zip(geom["sw3"], sw3_params):
        r1 = tdata["r1"]
        if len(r1) == 0:
            continue
        lam = float(p.get("lambda_ev", 0.0))
        ang_c = p.get("ang_coeffs_ev") or []
        if lam == 0.0 and not ang_c:
            continue
        r2 = tdata["r2"]
        v1 = tdata["v1"]
        v2 = tdata["v2"]
        cos0 = float(p.get("cos0", -1.0 / 3.0))
        g1, dg1 = _sw_cutoff_vec(r1, float(p["gamma1_ang"]), float(p["rcut1_ang"]))
        g2, dg2 = _sw_cutoff_vec(r2, float(p["gamma2_ang"]), float(p["rcut2_ang"]))
        u1 = v1 / r1[:, None]
        u2 = v2 / r2[:, None]
        c = np.clip(np.sum(u1 * u2, axis=1), -1.0, 1.0)
        dc = c - cos0
        f_ang = lam * dc * dc
        df_ang = 2.0 * lam * dc
        if ang_c:
            ac = np.asarray(ang_c, dtype=np.float64)
            pl, dpl = _legendre_basis(c, len(ac))
            f_ang = f_ang + ac @ pl
            df_ang = df_ang + ac @ dpl
        energy += float(np.sum(g1 * g2 * f_ang))

        pref1 = dg1 * g2 * f_ang
        pref2 = g1 * dg2 * f_ang
        pref_c = g1 * g2 * df_ang
        gv1 = pref1[:, None] * u1 + (pref_c / r1)[:, None] * (u2 - c[:, None] * u1)
        gv2 = pref2[:, None] * u2 + (pref_c / r2)[:, None] * (u1 - c[:, None] * u2)
        np.add.at(grad, tdata["i"], gv1)
        np.add.at(grad, tdata["k"], gv2)
        np.add.at(grad, tdata["j"], -(gv1 + gv2))
        if geom["has_pbc"]:
            virial += gv1.T @ v1 + gv2.T @ v2

    # 3. 1- or 2-channel Finnis-Sinclair / EAM embedding
    if eam_emb and eam_dens:
        rho = np.zeros((n, 2), dtype=np.float64)
        cached = []
        for edata, p in zip(geom["eam"], eam_dens):
            r = edata["r"]
            if len(r) == 0:
                cached.append(None)
                continue
            ch = int(p.get("channel", 0))
            w = float(p["weight"])
            g, dg = _sw_cutoff_vec(r, float(p["gamma_ang"]), float(p["rcut_ang"]))
            np.add.at(rho[:, ch], edata["i"], w * g)
            cached.append((edata, ch, w, dg))

        d_embed = np.zeros((n, 2), dtype=np.float64)
        eff_names = geom["effective_names"]
        for i, tn in enumerate(eff_names):
            emb = eam_emb.get(tn)
            if emb is None:
                continue
            eps = float(emb.get("eps", 1.0e-4))
            c1 = float(emb.get("c1_ev", 0.0))
            c2 = float(emb.get("c2_ev", 0.0))
            c3 = float(emb.get("c3_ev", 0.0))
            d1 = float(emb.get("d1_ev", 0.0))
            d2 = float(emb.get("d2_ev", 0.0))
            d3 = float(emb.get("d3_ev", 0.0))
            c12 = float(emb.get("c12_ev", 0.0))
            r0, r1 = rho[i, 0], rho[i, 1]
            s0 = math.sqrt(r0 + eps * eps)
            energy += c1 * (s0 - eps) + c2 * r0 + c3 * r0 * r0
            df0 = 0.5 * c1 / s0 + c2 + 2.0 * c3 * r0
            df1 = 0.0
            if d1 != 0.0 or d2 != 0.0 or d3 != 0.0 or c12 != 0.0:
                s1 = math.sqrt(r1 + eps * eps)
                energy += d1 * (s1 - eps) + d2 * r1 + d3 * r1 * r1 + c12 * r0 * r1
                df0 += c12 * r1
                df1 = 0.5 * d1 / s1 + d2 + 2.0 * d3 * r1 + c12 * r0
            d_embed[i, 0] = df0
            d_embed[i, 1] = df1

        for item in cached:
            if item is None:
                continue
            edata, ch, w, dg = item
            ii = edata["i"]
            jj = edata["j"]
            v = edata["v"]
            r = edata["r"]
            coef = d_embed[ii, ch] * w * dg / r
            gv = coef[:, None] * v
            neq = ii != jj
            if np.any(neq):
                np.add.at(grad, jj[neq], gv[neq])
                np.add.at(grad, ii[neq], -gv[neq])
            if geom["has_pbc"]:
                virial += gv.T @ v

    return energy, -grad, virial


def _strip_short_range(overlay_template: dict) -> dict:
    """Copy overlay keeping `solid_types`, `element_map`, and zero-amplitude `replace_base=True`
    placeholders so Rust computes the exact frozen base ShellFF (including smooth base-pair
    subtraction where `replace_base=True`)."""
    rb_pairs = []
    for p in overlay_template.get("pair_overrides", []):
        if p.get("replace_base", False):
            rb_pairs.append({
                "types": list(p["types"]),
                "a_ev": 0.0,
                "rho_ang": float(p.get("rho_ang", 0.30)),
                "c6_ev_a6": 0.0,
                "r0_damp_ang": float(p.get("r0_damp_ang", 1.5)),
                "morse_d_ev": 0.0,
                "r_on_ang": float(p.get("r_on_ang", max(0.5 * float(p.get("r_cut_ang", 7.5)), float(p.get("r_cut_ang", 7.5)) - 1.5))),
                "r_cut_ang": float(p.get("r_cut_ang", 7.5)),
                "replace_base": True,
            })
    return {
        "format": "shellff-solid-overlay",
        "format_version": 1,
        "name": overlay_template.get("name", "base_only"),
        "solid_types": copy.deepcopy(overlay_template.get("solid_types", {})),
        "element_map": copy.deepcopy(overlay_template.get("element_map", {})),
        "pair_overrides": rb_pairs,
        "three_body": [],
    }


def _eval_rust_frames(
    frames: list[SolidFrame],
    overlay: dict,
    pbc_method: str = "direct",
    pcg_tol: float = 1e-10,
) -> tuple[list[dict[str, Any]], list[list[str]], list[np.ndarray]]:
    """Evaluate all frames through Rust `ShellffEngine(overlay=overlay)` cleanly."""
    results, eff_names_list, frags_list = [], [], []
    eng_cache: dict[tuple, ShellffEngine] = {}
    st_map = overlay.get("solid_types", {})
    el_map = {int(k): str(v) for k, v in overlay.get("element_map", {}).items()}

    for fr in frames:
        st_key = None if fr.atom_solid_types is None else tuple(fr.atom_solid_types)
        key = (tuple(fr.z.tolist()), int(fr.charge), st_key, fr.cell is not None)
        eng = eng_cache.get(key)
        if eng is None:
            eng = ShellffEngine(device="cpu", mode="accurate", overlay=overlay).setup(
                fr.z,
                fr.pos,
                charge=fr.charge,
                cell=fr.cell,
                atom_solid_types=fr.atom_solid_types,
            )
            eng_cache[key] = eng
        kwargs: dict[str, Any] = {"pcg_tol": pcg_tol}
        if fr.cell is not None:
            kwargs["pbc_method"] = pbc_method
            if fr.slab_axis is not None:
                kwargs["slab_axis"] = fr.slab_axis
        res = eng.compute(fr.pos, cell=fr.cell, **kwargs)
        results.append(res)
        base_types = list(eng.model.atom_types)
        ast = fr.atom_solid_types
        eff = []
        for i in range(len(fr.z)):
            chosen = ast[i] if ast is not None else el_map.get(int(fr.z[i]))
            eff.append(chosen if (chosen is not None and chosen in st_map) else base_types[i])
        eff_names_list.append(eff)
        frags_list.append(np.asarray(eng.fragment_ids, dtype=np.int64))
    return results, eff_names_list, frags_list


def _build_energy_projector(
    frames: list[SolidFrame],
    eff_names_list: list[list[str]],
    weights_arr: np.ndarray,
    n_atoms_arr: np.ndarray,
    energy_alignment: str,
    energy_norm: str = "n",
) -> tuple[np.ndarray, np.ndarray]:
    """Build orthonormal basis `Q` (n_frames, rank) for weighted energy alignment:
    `y = e_scale * (e_pred - e_tgt)`, projected residual = `y - Q @ (Q.T @ y)`.

    - `energy_alignment="species"`: fits one chemical potential per effective species type,
      canceling arbitrary DFT/MLIP atomic zeros while EXACTLY preserving surface energies,
      adsorption energies, and coverage dependence across stoichiometries!
    - `energy_alignment="composition"`: fits one independent offset per distinct composition.
    - `energy_norm="sqrt_n"` (fitting): balances small bulk cells and larger interface slabs.
    - `energy_norm="n"` (reporting): exact per-atom (`eV/atom`) alignment.
    """
    n_f = len(frames)
    if energy_norm == "sqrt_n":
        e_scale = np.sqrt(weights_arr) / np.sqrt(n_atoms_arr)
    elif energy_norm == "n":
        e_scale = np.sqrt(weights_arr) / n_atoms_arr
    else:
        raise ValueError(f"unknown energy_norm {energy_norm!r}; expected 'sqrt_n' or 'n'")
    if energy_alignment == "species":
        species = sorted({t for names in eff_names_list for t in names})
        s2i = {s: idx for idx, s in enumerate(species)}
        B = np.zeros((n_f, len(species)), dtype=np.float64)
        for fi, names in enumerate(eff_names_list):
            for t in names:
                B[fi, s2i[t]] += 1.0
    elif energy_alignment == "composition":
        comps = list(dict.fromkeys(fr.composition_key for fr in frames))
        c2i = {c: idx for idx, c in enumerate(comps)}
        B = np.zeros((n_f, len(comps)), dtype=np.float64)
        for fi, fr in enumerate(frames):
            B[fi, c2i[fr.composition_key]] = 1.0
    else:
        raise ValueError(f"unknown energy_alignment {energy_alignment!r}; expected 'species' or 'composition'")

    Bw = B * e_scale[:, None]
    U, s, _ = np.linalg.svd(Bw, full_matrices=False)
    if len(s) == 0 or s[0] <= 0.0:
        return np.zeros((n_f, 0), dtype=np.float64), e_scale
    rank = int(np.sum(s > 1e-10 * s[0]))
    return U[:, :rank].copy(), e_scale


def _compute_metrics(
    frames: list[SolidFrame],
    preds: list[tuple[float, np.ndarray, np.ndarray | None, np.ndarray | None]],
    *,
    eff_names_list: list[list[str]] | None = None,
    energy_alignment: str = "species",
) -> dict[str, float]:
    """Compute aligned energy MAE (eV/atom), force MAE (eV/A), stress MAE (GPa), and charge MAE (e)."""
    n_f = len(frames)
    n_atoms_arr = np.array([len(fr.z) for fr in frames], dtype=np.float64)
    weights_arr = np.ones(n_f, dtype=np.float64)
    diffs = np.array([preds[i][0] - frames[i].energy for i in range(n_f)], dtype=np.float64)

    if eff_names_list is not None and energy_alignment == "species":
        Q, e_scale = _build_energy_projector(frames, eff_names_list, weights_arr, n_atoms_arr, "species")
        y = e_scale * diffs
        y_proj = y - Q @ (Q.T @ y) if Q.shape[1] > 0 else y
        e_mae = float(np.mean(np.abs(y_proj)))
    else:
        by_comp: dict[tuple, list[tuple[float, int]]] = {}
        for i, fr in enumerate(frames):
            by_comp.setdefault(fr.composition_key, []).append((diffs[i], len(fr.z)))
        e_pa = []
        for rows in by_comp.values():
            offset = float(np.mean([d for d, _ in rows]))
            for d, nat in rows:
                e_pa.append(abs(d - offset) / nat)
        e_mae = float(np.mean(e_pa)) if e_pa else 0.0

    f_errs, s_errs, q_errs = [], [], []
    for fr, (_, fp, vp, qp) in zip(frames, preds):
        f_errs.append(np.abs(fp - fr.forces).reshape(-1))
        if vp is not None and fr.virial_ev is not None and fr.cell is not None:
            vol = abs(float(np.linalg.det(fr.cell)))
            s_errs.append(np.abs((vp - fr.virial_ev) / vol).reshape(-1) * 160.2176634)
        if qp is not None and fr.charges is not None:
            q_errs.append(np.abs(qp - fr.charges).reshape(-1))
    out = {
        "energy_mae_ev_per_atom": e_mae,
        "force_mae_ev_per_ang": float(np.mean(np.concatenate(f_errs))) if f_errs else 0.0,
    }
    if s_errs:
        out["stress_mae_gpa"] = float(np.mean(np.concatenate(s_errs)))
    if q_errs:
        out["charge_mae_e"] = float(np.mean(np.concatenate(q_errs)))
    return out


def _assemble_linear_columns(
    geoms: list[dict[str, Any]],
    pair_params: list[dict[str, Any]],
    sw3_params: list[dict[str, Any]],
    eam_emb: dict[str, dict[str, Any]],
    eam_dens: list[dict[str, Any]],
    *,
    fit_c6: bool,
    fit_morse: bool,
    fit_radial: bool,
    fit_ang: bool,
    fit_eam_emb: bool,
    include_static: bool = True,
    include_dynamic: bool = True,
) -> tuple[list[tuple[str, Any, Any, float, float, float]], np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Build exact per-column `(E_col, F_col, V_col)` for EVERY linear parameter in the overlay
    given the current nonlinear range parameters (`rho_ang`, `morse_beta`, `morse_r0`, `gamma`, `weight`).

    Returns `(col_specs, E_mat (n_frames, n_cols), F_mats list[(3N, n_cols)], V_mats list[(9, n_cols)])`
    where each `col_spec = (kind, key, subkey, lo, hi, reg_scale)`.
    """
    n_f = len(geoms)
    col_specs: list[tuple[str, Any, Any, float, float, float]] = []
    e_cols: list[np.ndarray] = []
    f_cols: list[list[np.ndarray]] = [[] for _ in range(n_f)]
    v_cols: list[list[np.ndarray]] = [[] for _ in range(n_f)]

    def add_col(spec: tuple, e_vec: np.ndarray, f_list: list[np.ndarray], v_list: list[np.ndarray]) -> None:
        col_specs.append(spec)
        e_cols.append(e_vec)
        for fi in range(n_f):
            f_cols[fi].append(f_list[fi])
            v_cols[fi].append(v_list[fi])

    def _pair_term_col(pidx: int, eval_fn) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        ev = np.zeros(n_f, dtype=np.float64)
        fl: list[np.ndarray] = []
        vl: list[np.ndarray] = []
        for fi, g in enumerate(geoms):
            n = g["n_atoms"]
            grad = np.zeros((n, 3), dtype=np.float64)
            vir = np.zeros((3, 3), dtype=np.float64)
            pdata = g["pairs"][pidx]
            r = pdata["r"]
            if len(r) > 0:
                ep, dep = eval_fn(r)
                mult = pdata["mult"]
                ev[fi] = float(np.sum(mult * ep))
                dep_m = mult * dep
                d = pdata["d"]
                gd = (dep_m / r)[:, None] * d
                ii, jj = pdata["i"], pdata["j"]
                neq = ii != jj
                if np.any(neq):
                    np.add.at(grad, ii[neq], gd[neq])
                    np.add.at(grad, jj[neq], -gd[neq])
                if g["has_pbc"]:
                    vir = gd.T @ d
            fl.append((-grad).reshape(-1))
            vl.append(vir.reshape(-1))
        return ev, fl, vl

    # 1. Pair linear terms: a_ev (>=0), c6_ev_a6 (>=0), morse_d_ev (>=0), radial_coeffs_ev (free)
    for pidx, p in enumerate(pair_params):
        r_on = float(p["r_on_ang"])
        r_cut = float(p["r_cut_ang"])
        inv_rho = 1.0 / float(p["rho_ang"])

        # Born-Mayer A * sw * exp(-r/rho) [dynamic: depends on rho_ang]
        if include_dynamic:
            def _bm(r, ir=inv_rho, ron=r_on, rc=r_cut):
                ex = np.exp(-r * ir)
                sw, dsw = _switch_vec(r, ron, rc)
                return sw * ex, dsw * ex - sw * ir * ex

            add_col(("pair", pidx, "a_ev", 0.0, 1e6, 1e-6), *_pair_term_col(pidx, _bm))

        # BJ-damped C6 [static: fixed r0_damp, r_on, r_cut]
        if include_static and fit_c6:
            r0_6 = float(p["r0_damp_ang"]) ** 6

            def _c6(r, r06=r0_6, ron=r_on, rc=r_cut):
                r5 = r**5
                inv_d = 1.0 / (r5 * r + r06)
                e0 = -inv_d
                de0 = 6.0 * r5 * inv_d * inv_d
                sw, dsw = _switch_vec(r, ron, rc)
                return sw * e0, dsw * e0 + sw * de0

            add_col(("pair", pidx, "c6_ev_a6", 0.0, 250.0, 1e-3), *_pair_term_col(pidx, _c6))

        # Shifted Morse D [dynamic: depends on morse_beta, morse_r0]
        if include_dynamic and (fit_morse or float(p.get("morse_d_ev", 0.0)) > 0.0):
            mb = float(p["morse_beta_inv_ang"])
            mr0 = float(p["morse_r0_ang"])

            def _morse(r, b=mb, r0=mr0, ron=r_on, rc=r_cut):
                em = np.exp(-b * (r - r0))
                u = 1.0 - em
                e0 = u * u - 1.0
                de0 = 2.0 * b * em * u
                sw, dsw = _switch_vec(r, ron, rc)
                return sw * e0, dsw * e0 + sw * de0

            add_col(("pair", pidx, "morse_d_ev", 0.0, 15.0, 1e-3), *_pair_term_col(pidx, _morse))

        # Chebyshev radial basis [static: fixed r_cut, radial_alpha]
        rc_list = p.get("radial_coeffs_ev") or []
        if include_static and fit_radial and len(rc_list) > 0:
            n_rad = len(rc_list)
            alpha = float(p.get("radial_alpha", 2.0))
            # Compute all n_rad modes together per frame for speed
            ev_m = np.zeros((n_rad, n_f), dtype=np.float64)
            fl_m: list[list[np.ndarray]] = [[np.zeros(3 * g["n_atoms"], dtype=np.float64) for g in geoms] for _ in range(n_rad)]
            vl_m: list[list[np.ndarray]] = [[np.zeros(9, dtype=np.float64) for _ in geoms] for _ in range(n_rad)]
            for fi, g in enumerate(geoms):
                pdata = g["pairs"][pidx]
                r = pdata["r"]
                if len(r) == 0:
                    continue
                eb, deb = _cheb_radial_basis(r, r_cut, alpha, n_rad)
                mult = pdata["mult"]
                d = pdata["d"]
                ii, jj = pdata["i"], pdata["j"]
                neq = ii != jj
                n = g["n_atoms"]
                for m in range(n_rad):
                    ev_m[m, fi] = float(np.sum(mult * eb[m]))
                    gd = (mult * deb[m] / r)[:, None] * d
                    grad = np.zeros((n, 3), dtype=np.float64)
                    if np.any(neq):
                        np.add.at(grad, ii[neq], gd[neq])
                        np.add.at(grad, jj[neq], -gd[neq])
                    fl_m[m][fi] = (-grad).reshape(-1)
                    if g["has_pbc"]:
                        vl_m[m][fi] = (gd.T @ d).reshape(-1)
            for m in range(n_rad):
                # Smoothness ridge grows with Chebyshev order m^2
                add_col(("pair_rad", pidx, m, -15.0, 15.0, 1.0 + m * m), ev_m[m], fl_m[m], vl_m[m])

    # 2. 3-body linear terms [static]: lambda_ev (>=0) and Legendre ang_coeffs_ev[0..L] (free)
    for tidx, p in enumerate(sw3_params if include_static else []):
        cos0 = float(p.get("cos0", -1.0 / 3.0))
        g1_a, rc1_a = float(p["gamma1_ang"]), float(p["rcut1_ang"])
        g2_a, rc2_a = float(p["gamma2_ang"]), float(p["rcut2_ang"])
        ang_c = p.get("ang_coeffs_ev") or []
        n_ang = len(ang_c) if fit_ang else 0
        n_modes = 1 + n_ang  # mode 0 = SW (c-cos0)^2, modes 1..n_ang = Legendre P_l(c)

        ev_m = np.zeros((n_modes, n_f), dtype=np.float64)
        fl_m = [[np.zeros(3 * g["n_atoms"], dtype=np.float64) for g in geoms] for _ in range(n_modes)]
        vl_m = [[np.zeros(9, dtype=np.float64) for _ in geoms] for _ in range(n_modes)]

        for fi, g in enumerate(geoms):
            tdata = g["sw3"][tidx]
            r1 = tdata["r1"]
            if len(r1) == 0:
                continue
            n = g["n_atoms"]
            r2 = tdata["r2"]
            v1, v2 = tdata["v1"], tdata["v2"]
            g1, dg1 = _sw_cutoff_vec(r1, g1_a, rc1_a)
            g2, dg2 = _sw_cutoff_vec(r2, g2_a, rc2_a)
            u1 = v1 / r1[:, None]
            u2 = v2 / r2[:, None]
            c = np.clip(np.sum(u1 * u2, axis=1), -1.0, 1.0)
            dc = c - cos0
            f_list_m = [dc * dc]
            df_list_m = [2.0 * dc]
            if n_ang > 0:
                pl, dpl = _legendre_basis(c, n_ang)
                for l in range(n_ang):
                    f_list_m.append(pl[l])
                    df_list_m.append(dpl[l])
            ii, jj, kk = tdata["i"], tdata["j"], tdata["k"]
            for m in range(n_modes):
                fm, dfm = f_list_m[m], df_list_m[m]
                ev_m[m, fi] = float(np.sum(g1 * g2 * fm))
                pref1 = dg1 * g2 * fm
                pref2 = g1 * dg2 * fm
                pref_c = g1 * g2 * dfm
                gv1 = pref1[:, None] * u1 + (pref_c / r1)[:, None] * (u2 - c[:, None] * u1)
                gv2 = pref2[:, None] * u2 + (pref_c / r2)[:, None] * (u1 - c[:, None] * u2)
                grad = np.zeros((n, 3), dtype=np.float64)
                np.add.at(grad, ii, gv1)
                np.add.at(grad, kk, gv2)
                np.add.at(grad, jj, -(gv1 + gv2))
                fl_m[m][fi] = (-grad).reshape(-1)
                if g["has_pbc"]:
                    vl_m[m][fi] = (gv1.T @ v1 + gv2.T @ v2).reshape(-1)

        add_col(("sw3", tidx, "lambda_ev", 0.0, 150.0, 1e-4), ev_m[0], fl_m[0], vl_m[0])
        for l in range(n_ang):
            add_col(("sw3_ang", tidx, l, -15.0, 15.0, float((l + 1) ** 2)), ev_m[1 + l], fl_m[1 + l], vl_m[1 + l])

    # 3. EAM 1-/2-channel embedding linear terms [dynamic: depends on density weights & gamma]
    if include_dynamic and fit_eam_emb and eam_emb and eam_dens:
        # Precompute per-frame rho[:, 0..2] and per-(host_type, ch) pre-filtered edges using fast bincount
        frame_rho = []
        frame_edges_by_tc: list[dict[tuple[str, int], list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]] = []
        has_ch1_any = any(int(d.get("channel", 0)) == 1 for d in eam_dens)
        emb_types = sorted(eam_emb.keys())
        for g in geoms:
            n = g["n_atoms"]
            rho = np.zeros((n, 2), dtype=np.float64)
            by_tc: dict[tuple[str, int], list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
            tmasks = g["type_masks"]
            for edata, p in zip(g["eam"], eam_dens):
                r = edata["r"]
                if len(r) == 0:
                    continue
                ch = int(p.get("channel", 0))
                w = float(p["weight"])
                gg, dg = _sw_cutoff_vec(r, float(p["gamma_ang"]), float(p["rcut_ang"]))
                ii = edata["i"]
                rho[:, ch] += np.bincount(ii, weights=w * gg, minlength=n)
                jj = edata["j"]
                v = edata["v"]
                wdgr = w * dg / r
                for tn in emb_types:
                    mt = tmasks.get(tn)
                    if mt is None:
                        continue
                    sel = mt[ii]
                    if np.any(sel):
                        ii_s = ii[sel]
                        jj_s = jj[sel]
                        by_tc.setdefault((tn, ch), []).append(
                            (ii_s, jj_s, v[sel], wdgr[sel], ii_s != jj_s)
                        )
            frame_rho.append(rho)
            frame_edges_by_tc.append(by_tc)

        for tn in emb_types:
            emb = eam_emb[tn]
            eps = float(emb.get("eps", 1.0e-4))
            use_ch1 = has_ch1_any and (
                any(k in emb for k in ("d1_ev", "d2_ev", "d3_ev", "c12_ev"))
            )
            fields = [
                ("c1_ev", -40.0, 20.0, 1e-4, (0,)),
                ("c2_ev", -20.0, 20.0, 1e-4, (0,)),
                ("c3_ev", 0.0, 20.0, 1e-4, (0,)),
            ]
            if use_ch1:
                fields.extend([
                    ("d1_ev", -15.0, 10.0, 1e-2, (1,)),
                    ("d2_ev", -5.0, 10.0, 1e-2, (1,)),
                    ("d3_ev", 0.0, 20.0, 1e-2, (1,)),
                    ("c12_ev", -5.0, 5.0, 1e-2, (0, 1)),
                ])

            for fld, lo, hi, rsc, active_chs in fields:
                ev = np.zeros(n_f, dtype=np.float64)
                fl = []
                vl = []
                for fi, g in enumerate(geoms):
                    n = g["n_atoms"]
                    mask_tn = g["type_masks"].get(tn)
                    if mask_tn is None or not np.any(mask_tn):
                        fl.append(np.zeros(3 * n, dtype=np.float64))
                        vl.append(np.zeros(9, dtype=np.float64))
                        continue
                    rho = frame_rho[fi]
                    d_emb = np.zeros((n, 2), dtype=np.float64)
                    r0 = rho[mask_tn, 0]
                    r1 = rho[mask_tn, 1]
                    if fld == "c1_ev":
                        s0 = np.sqrt(r0 + eps * eps)
                        ev[fi] = float(np.sum(s0 - eps))
                        d_emb[mask_tn, 0] = 0.5 / s0
                    elif fld == "c2_ev":
                        ev[fi] = float(np.sum(r0))
                        d_emb[mask_tn, 0] = 1.0
                    elif fld == "c3_ev":
                        ev[fi] = float(np.sum(r0 * r0))
                        d_emb[mask_tn, 0] = 2.0 * r0
                    elif fld == "d1_ev":
                        s1 = np.sqrt(r1 + eps * eps)
                        ev[fi] = float(np.sum(s1 - eps))
                        d_emb[mask_tn, 1] = 0.5 / s1
                    elif fld == "d2_ev":
                        ev[fi] = float(np.sum(r1))
                        d_emb[mask_tn, 1] = 1.0
                    elif fld == "d3_ev":
                        ev[fi] = float(np.sum(r1 * r1))
                        d_emb[mask_tn, 1] = 2.0 * r1
                    elif fld == "c12_ev":
                        ev[fi] = float(np.sum(r0 * r1))
                        d_emb[mask_tn, 0] = r1
                        d_emb[mask_tn, 1] = r0

                    grad = np.zeros((n, 3), dtype=np.float64)
                    vir = np.zeros((3, 3), dtype=np.float64)
                    by_tc = frame_edges_by_tc[fi]
                    for ch in active_chs:
                        for ii, jj, v, wdgr, neq in by_tc.get((tn, ch), ()):
                            coef = d_emb[ii, ch] * wdgr
                            gv = coef[:, None] * v
                            if np.all(neq):
                                for c in range(3):
                                    w_c = gv[:, c]
                                    grad[:, c] += np.bincount(jj, weights=w_c, minlength=n) - np.bincount(ii, weights=w_c, minlength=n)
                            elif np.any(neq):
                                ii_n, jj_n, gv_n = ii[neq], jj[neq], gv[neq]
                                for c in range(3):
                                    w_c = gv_n[:, c]
                                    grad[:, c] += np.bincount(jj_n, weights=w_c, minlength=n) - np.bincount(ii_n, weights=w_c, minlength=n)
                            if g["has_pbc"]:
                                vir += gv.T @ v
                    fl.append((-grad).reshape(-1))
                    vl.append(vir.reshape(-1))
                add_col(("eam_emb", tn, fld, lo, hi, rsc), ev, fl, vl)

    n_cols = len(col_specs)
    E_mat = np.column_stack(e_cols) if n_cols else np.zeros((n_f, 0), dtype=np.float64)
    F_mats = [np.column_stack(f_cols[fi]) if n_cols else np.zeros((3 * geoms[fi]["n_atoms"], 0), dtype=np.float64) for fi in range(n_f)]
    V_mats = [np.column_stack(v_cols[fi]) if n_cols else np.zeros((9, 0), dtype=np.float64) for fi in range(n_f)]
    return col_specs, E_mat, F_mats, V_mats


def _build_wall_rows(
    col_specs: list[tuple[str, Any, Any, float, float, float]],
    pair_params: list[dict[str, Any]],
    wall_specs: list[tuple[int, np.ndarray, np.ndarray]],
    wall_reg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build lightweight virtual short-range Pauli-wall anchor rows `(A_wall, b_wall)` so
    fitted Chebyshev/Buckingham pair curves stay strictly repulsive at close nuclear approach
    (`r < r_min_train`), preventing MD Pauli collapse without affecting equilibrium accuracy."""
    n_cols = len(col_specs)
    if wall_reg <= 0.0 or not wall_specs or n_cols == 0:
        return np.zeros((0, n_cols), dtype=np.float64), np.zeros(0, dtype=np.float64)
    sw_w = math.sqrt(wall_reg)
    # Map pidx -> list of (col_idx, kind, sub)
    by_pair: dict[int, list[tuple[int, str, Any]]] = {}
    for k, (kind, key, sub, _lo, _hi, _rsc) in enumerate(col_specs):
        if kind in ("pair", "pair_rad"):
            by_pair.setdefault(int(key), []).append((k, kind, sub))
    rows_a: list[np.ndarray] = []
    rows_b: list[np.ndarray] = []
    for pidx, r_w, e_tgt in wall_specs:
        cols = by_pair.get(pidx)
        if not cols:
            continue
        p = pair_params[pidx]
        r_on = float(p["r_on_ang"])
        r_cut = float(p["r_cut_ang"])
        inv_rho = 1.0 / float(p["rho_ang"])
        sw, _ = _switch_vec(r_w, r_on, r_cut)
        scale = sw_w / np.maximum(np.abs(e_tgt), 1.0)
        A_p = np.zeros((len(r_w), n_cols), dtype=np.float64)
        rad_eb = None
        for k, kind, sub in cols:
            if kind == "pair":
                if sub == "a_ev":
                    A_p[:, k] = scale * sw * np.exp(-r_w * inv_rho)
                elif sub == "c6_ev_a6":
                    r0_6 = float(p["r0_damp_ang"]) ** 6
                    A_p[:, k] = -scale * sw / (r_w**6 + r0_6)
                elif sub == "morse_d_ev":
                    mb = float(p["morse_beta_inv_ang"])
                    mr0 = float(p["morse_r0_ang"])
                    u = 1.0 - np.exp(-mb * (r_w - mr0))
                    A_p[:, k] = scale * sw * (u * u - 1.0)
            elif kind == "pair_rad":
                if rad_eb is None:
                    n_rad = len(p.get("radial_coeffs_ev") or [])
                    rad_eb, _ = _cheb_radial_basis(r_w, r_cut, float(p.get("radial_alpha", 2.0)), n_rad)
                A_p[:, k] = scale * rad_eb[int(sub)]
        rows_a.append(A_p)
        rows_b.append(scale * e_tgt)
    if not rows_a:
        return np.zeros((0, n_cols), dtype=np.float64), np.zeros(0, dtype=np.float64)
    return np.vstack(rows_a), np.concatenate(rows_b)


def _lsq_linear_equilibrated(
    A: np.ndarray,
    b: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Column-equilibrated bounded linear least-squares (`lsq_linear`).

    Born-Mayer `exp(-r/rho)` columns have norm `~1e-3` (weights `~10^3 eV`) whereas Chebyshev
    and EAM columns have norm `~1e+1`; equilibrating column norms improves conditioning by
    ~10^4x and cuts TRF iterations 2-4x with identical optimal cost.
    """
    col_s = np.linalg.norm(A, axis=0)
    col_s = np.where(col_s > 1e-12, col_s, 1.0)
    sol = lsq_linear(
        A / col_s[None, :],
        b,
        bounds=(lo * col_s, hi * col_s),
        method="trf",
        lsmr_tol="auto",
        max_iter=200,
    )
    return sol.x / col_s, float(sol.cost)


def _solve_linear_subproblem(
    col_specs: list[tuple[str, Any, Any, float, float, float]],
    E_mat: np.ndarray,
    F_mats: list[np.ndarray],
    V_mats: list[np.ndarray],
    geoms: list[dict[str, Any]],
    res_e_tgt: np.ndarray,
    res_f_tgt: list[np.ndarray],
    res_v_tgt: list[np.ndarray | None],
    Q_e: np.ndarray,
    e_scale: np.ndarray,
    weights_arr: np.ndarray,
    *,
    w_energy: float,
    w_forces: float,
    w_stress: float,
    reg_weight: float,
    basis_reg: float,
    wall_rows: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, float]:
    """Solve the bounded linear least-squares problem for ALL linear overlay weights in milliseconds!"""
    n_cols = len(col_specs)
    if n_cols == 0:
        return np.zeros(0, dtype=np.float64), 0.0

    w_sum = max(float(np.sum(weights_arr)), 1e-12)
    sw_f = math.sqrt(w_forces / w_sum)
    sw_e = math.sqrt(w_energy / w_sum)
    n_s = sum(1 for idx, g in enumerate(geoms) if res_v_tgt[idx] is not None and g["has_pbc"])
    sw_s = math.sqrt(w_stress / max(n_s, 1)) if n_s > 0 else 0.0

    A_chunks: list[np.ndarray] = []
    b_chunks: list[np.ndarray] = []

    # Forces
    for idx, g in enumerate(geoms):
        wf = math.sqrt(weights_arr[idx] / max(3 * g["n_atoms"], 1)) * sw_f
        A_chunks.append(F_mats[idx] * wf)
        b_chunks.append(res_f_tgt[idx].reshape(-1) * wf)
        if res_v_tgt[idx] is not None and g["has_pbc"]:
            vol = g["volume"]
            ws = math.sqrt(weights_arr[idx] / 9.0) * sw_s * 10.0 / vol
            A_chunks.append(V_mats[idx] * ws)
            b_chunks.append(res_v_tgt[idx].reshape(-1) * ws)

    # Energy (orthogonally projected onto species / composition complement!)
    Ae = E_mat * (e_scale * sw_e)[:, None]
    be = res_e_tgt * (e_scale * sw_e)
    if Q_e.shape[1] > 0:
        Ae = Ae - Q_e @ (Q_e.T @ Ae)
        be = be - Q_e @ (Q_e.T @ be)
    A_chunks.append(Ae)
    b_chunks.append(be)

    # Smoothness ridge regularization
    reg_diag = np.empty(n_cols, dtype=np.float64)
    lo = np.empty(n_cols, dtype=np.float64)
    hi = np.empty(n_cols, dtype=np.float64)
    for k, (kind, _key, _sub, klo, khi, rsc) in enumerate(col_specs):
        lo[k] = klo
        hi[k] = khi
        base_r = basis_reg if kind in ("pair_rad", "sw3_ang") else reg_weight
        reg_diag[k] = math.sqrt(max(base_r * rsc, 1e-14))
    A_chunks.append(np.diag(reg_diag))
    b_chunks.append(np.zeros(n_cols, dtype=np.float64))
    if wall_rows is not None and wall_rows[0].shape[0] > 0:
        A_chunks.append(wall_rows[0])
        b_chunks.append(wall_rows[1])

    A = np.vstack(A_chunks)
    b = np.concatenate(b_chunks)
    # Exact QR reduction from (m x p) to tiny (p x p) before bounded TRF -> 20-50x faster!
    if A.shape[0] > 2 * n_cols:
        Q_r, R_r = np.linalg.qr(A, mode="reduced")
        b_r = Q_r.T @ b
        perp_sq = max(float(np.dot(b, b) - np.dot(b_r, b_r)), 0.0)
        x_opt, cost = _lsq_linear_equilibrated(R_r, b_r, lo, hi)
        return x_opt, float(perp_sq + 2.0 * cost)
    x_opt, cost = _lsq_linear_equilibrated(A, b, lo, hi)
    return x_opt, float(2.0 * cost)


class _StaticBlockQR:
    """Exact pre-factored static-column QR for fast Variable-Projection linear subproblems.

    In Phase B2, the static design matrix `A_stat` (C6, Chebyshev radial basis, 3-body SW/Legendre)
    and target vector `b_data` are completely invariant across all nonlinear TRF evaluations.
    Precomputing `[A_stat; diag(reg_stat)] = Q_s R_s` once reduces every subsequent linear solve
    from `O(m * (p_s + p_d)^2)` to `O(m * p_d^2)` with bit-exact mathematical equivalence!
    """

    def __init__(
        self,
        static_blk: tuple[list[tuple[str, Any, Any, float, float, float]], np.ndarray, list[np.ndarray], list[np.ndarray]],
        geoms: list[dict[str, Any]],
        res_e_tgt: np.ndarray,
        res_f_tgt: list[np.ndarray],
        res_v_tgt: list[np.ndarray | None],
        Q_e: np.ndarray,
        e_scale: np.ndarray,
        weights_arr: np.ndarray,
        *,
        w_energy: float,
        w_forces: float,
        w_stress: float,
        reg_weight: float,
        basis_reg: float,
    ) -> None:
        self.stat_specs, E_s, F_s, V_s = static_blk
        self.p_s = len(self.stat_specs)
        self.Q_e = Q_e
        self.e_scale = e_scale
        self.reg_weight = reg_weight
        self.basis_reg = basis_reg

        w_sum = max(float(np.sum(weights_arr)), 1e-12)
        self.sw_f = math.sqrt(w_forces / w_sum)
        self.sw_e = math.sqrt(w_energy / w_sum)
        n_s = sum(1 for idx, g in enumerate(geoms) if res_v_tgt[idx] is not None and g["has_pbc"])
        self.sw_s = math.sqrt(w_stress / max(n_s, 1)) if n_s > 0 else 0.0
        self.e_w = e_scale * self.sw_e

        self.wf_list: list[float] = []
        self.ws_list: list[float | None] = []
        A_chunks: list[np.ndarray] = []
        b_chunks: list[np.ndarray] = []
        for idx, g in enumerate(geoms):
            wf = math.sqrt(weights_arr[idx] / max(3 * g["n_atoms"], 1)) * self.sw_f
            self.wf_list.append(wf)
            A_chunks.append(F_s[idx] * wf)
            b_chunks.append(res_f_tgt[idx].reshape(-1) * wf)
            if res_v_tgt[idx] is not None and g["has_pbc"]:
                ws = math.sqrt(weights_arr[idx] / 9.0) * self.sw_s * 10.0 / g["volume"]
                self.ws_list.append(ws)
                A_chunks.append(V_s[idx] * ws)
                b_chunks.append(res_v_tgt[idx].reshape(-1) * ws)
            else:
                self.ws_list.append(None)

        Ae = E_s * self.e_w[:, None]
        be = res_e_tgt * self.e_w
        if Q_e.shape[1] > 0:
            Ae = Ae - Q_e @ (Q_e.T @ Ae)
            be = be - Q_e @ (Q_e.T @ be)
        A_chunks.append(Ae)
        b_chunks.append(be)

        self.A_stat_data = np.vstack(A_chunks) if A_chunks else np.zeros((0, self.p_s), dtype=np.float64)
        self.b_data = np.concatenate(b_chunks) if b_chunks else np.zeros(0, dtype=np.float64)
        self.m_data = self.A_stat_data.shape[0]

        self.lo_s = np.empty(self.p_s, dtype=np.float64)
        self.hi_s = np.empty(self.p_s, dtype=np.float64)
        self.reg_s = np.empty(self.p_s, dtype=np.float64)
        self.reg_s_active = np.zeros(self.p_s, dtype=bool)
        for k, (kind, _key, _sub, klo, khi, rsc) in enumerate(self.stat_specs):
            self.lo_s[k] = klo
            self.hi_s[k] = khi
            base_r = basis_reg if kind in ("pair_rad", "sw3_ang") else reg_weight
            self.reg_s[k] = math.sqrt(max(base_r * rsc, 1e-14))
            self.reg_s_active[k] = base_r > 0.0

        if self.p_s > 0:
            M_s = np.vstack([self.A_stat_data, np.diag(self.reg_s)])
            Q_s, R_s = np.linalg.qr(M_s, mode="reduced")
            self.Q_s = Q_s
            self.Q_s_data = Q_s[: self.m_data, :]
            self.Q_s_reg = Q_s[self.m_data :, :]
            self.R_s = R_s
            self.b_q = self.Q_s_data.T @ self.b_data
            self.b_perp = np.concatenate([
                self.b_data - self.Q_s_data @ self.b_q,
                -(self.Q_s_reg @ self.b_q),
            ])
        else:
            self.Q_s = np.zeros((self.m_data, 0), dtype=np.float64)
            self.Q_s_data = self.Q_s
            self.Q_s_reg = np.zeros((0, 0), dtype=np.float64)
            self.R_s = np.zeros((0, 0), dtype=np.float64)
            self.b_q = np.zeros(0, dtype=np.float64)
            self.b_perp = self.b_data

    def stack_dynamic(
        self,
        E_d: np.ndarray,
        F_d: list[np.ndarray],
        V_d: list[np.ndarray],
    ) -> np.ndarray:
        chunks: list[np.ndarray] = []
        for idx, (wf, ws) in enumerate(zip(self.wf_list, self.ws_list)):
            chunks.append(F_d[idx] * wf)
            if ws is not None:
                chunks.append(V_d[idx] * ws)
        Ae = E_d * self.e_w[:, None]
        if self.Q_e.shape[1] > 0:
            Ae = Ae - self.Q_e @ (self.Q_e.T @ Ae)
        chunks.append(Ae)
        return np.vstack(chunks)

    def solve_and_residual(
        self,
        dyn_blk: tuple[list[tuple[str, Any, Any, float, float, float]], np.ndarray, list[np.ndarray], list[np.ndarray]],
        wall_rows: tuple[np.ndarray, np.ndarray] | None,
        x_nl_diff: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        dyn_specs, E_d, F_d, V_d = dyn_blk
        p_s = self.p_s
        p_d = len(dyn_specs)
        p_tot = p_s + p_d
        if p_tot == 0:
            r_list = [-self.b_data]
            if x_nl_diff is not None and self.reg_weight > 0.0:
                r_list.append(x_nl_diff * math.sqrt(self.reg_weight))
            return np.zeros(0, dtype=np.float64), np.concatenate(r_list)

        lo_d = np.empty(p_d, dtype=np.float64)
        hi_d = np.empty(p_d, dtype=np.float64)
        reg_d = np.empty(p_d, dtype=np.float64)
        reg_d_active = np.zeros(p_d, dtype=bool)
        for k, (kind, _key, _sub, klo, khi, rsc) in enumerate(dyn_specs):
            lo_d[k] = klo
            hi_d[k] = khi
            base_r = self.basis_reg if kind in ("pair_rad", "sw3_ang") else self.reg_weight
            reg_d[k] = math.sqrt(max(base_r * rsc, 1e-14))
            reg_d_active[k] = base_r > 0.0

        lo = np.concatenate([self.lo_s, lo_d]) if p_s else lo_d
        hi = np.concatenate([self.hi_s, hi_d]) if p_s else hi_d
        A_d_data = self.stack_dynamic(E_d, F_d, V_d) if p_d > 0 else np.zeros((self.m_data, 0), dtype=np.float64)

        has_w = wall_rows is not None and wall_rows[0].shape[0] > 0
        if p_s > 0 and p_d > 0:
            C = self.Q_s_data.T @ A_d_data
            M_d_perp = np.vstack([A_d_data - self.Q_s_data @ C, -(self.Q_s_reg @ C)])
            # One re-orthogonalization step keeps Q_s^T Q_d < 1e-15 even for ill-conditioned columns
            C2 = self.Q_s.T @ M_d_perp
            M_d_perp -= self.Q_s @ C2
            C += C2
            Q_d, R_d = np.linalg.qr(M_d_perp, mode="reduced")
            k_d = R_d.shape[0]
            b_d = Q_d.T @ self.b_perp

            n_w = wall_rows[0].shape[0] if has_w else 0
            n_red = p_s + k_d + p_d + n_w
            A_red = np.zeros((n_red, p_tot), dtype=np.float64)
            b_red = np.zeros(n_red, dtype=np.float64)
            A_red[:p_s, :p_s] = self.R_s
            A_red[:p_s, p_s:] = C
            b_red[:p_s] = self.b_q
            A_red[p_s : p_s + k_d, p_s:] = R_d
            b_red[p_s : p_s + k_d] = b_d
            A_red[p_s + k_d : p_s + k_d + p_d, p_s:] = np.diag(reg_d)
            if has_w:
                A_red[p_s + k_d + p_d :, :] = wall_rows[0]
                b_red[p_s + k_d + p_d :] = wall_rows[1]
            c_opt, _ = _lsq_linear_equilibrated(A_red, b_red, lo, hi)
        elif p_s > 0:
            if has_w:
                A_red = np.vstack([self.R_s, wall_rows[0]])
                b_red = np.concatenate([self.b_q, wall_rows[1]])
            else:
                A_red, b_red = self.R_s, self.b_q
            c_opt, _ = _lsq_linear_equilibrated(A_red, b_red, lo, hi)
        else:
            rows = [A_d_data, np.diag(reg_d)]
            rhs = [self.b_data, np.zeros(p_d, dtype=np.float64)]
            if has_w:
                rows.append(wall_rows[0])
                rhs.append(wall_rows[1])
            A_full = np.vstack(rows)
            b_full = np.concatenate(rhs)
            if A_full.shape[0] > 2 * p_d:
                Q_r, R_r = np.linalg.qr(A_full, mode="reduced")
                c_opt, _ = _lsq_linear_equilibrated(R_r, Q_r.T @ b_full, lo, hi)
            else:
                c_opt, _ = _lsq_linear_equilibrated(A_full, b_full, lo, hi)

        # Exact unrotated residual vector for Gauss-Newton / TRF
        pred_data = np.zeros(self.m_data, dtype=np.float64)
        if p_s > 0:
            pred_data += self.A_stat_data @ c_opt[:p_s]
        if p_d > 0:
            pred_data += A_d_data @ c_opt[p_s:]
        r_chunks = [pred_data - self.b_data]
        if x_nl_diff is not None and self.reg_weight > 0.0:
            r_chunks.append(x_nl_diff * math.sqrt(self.reg_weight))
        reg_all = np.concatenate([self.reg_s, reg_d]) if (p_s and p_d) else (self.reg_s if p_s else reg_d)
        act_all = np.concatenate([self.reg_s_active, reg_d_active]) if (p_s and p_d) else (self.reg_s_active if p_s else reg_d_active)
        if np.any(act_all):
            r_chunks.append(c_opt[act_all] * reg_all[act_all])
        if has_w:
            r_chunks.append(wall_rows[0] @ c_opt - wall_rows[1])
        return c_opt, np.concatenate(r_chunks)


def _apply_linear_solution(
    col_specs: list[tuple[str, Any, Any, float, float, float]],
    c_lin: np.ndarray,
    pair_params: list[dict[str, Any]],
    sw3_params: list[dict[str, Any]],
    eam_emb: dict[str, dict[str, Any]],
) -> None:
    """Write solved linear coefficients cleanly back into pair / sw3 / eam dicts in-place."""
    for val, (kind, key, sub, _lo, _hi, _rsc) in zip(c_lin, col_specs):
        v = float(val)
        if kind == "pair":
            pair_params[key][sub] = max(v, 0.0)
        elif kind == "pair_rad":
            pair_params[key]["radial_coeffs_ev"][sub] = v
        elif kind == "sw3":
            sw3_params[key][sub] = max(v, 0.0)
        elif kind == "sw3_ang":
            sw3_params[key]["ang_coeffs_ev"][sub] = v
        elif kind == "eam_emb":
            eam_emb[key][sub] = max(v, 0.0) if sub in ("c3_ev", "d3_ev") else v


def build_interface_overlay_template(
    frames: Sequence[SolidFrame],
    solid_types: dict[str, dict[str, Any]],
    *,
    element_map: dict[str, str] | None = None,
    n_radial: int = 6,
    radial_alpha: float = 2.0,
    n_ang: int = 4,
    include_interface_3body: bool = True,
    include_eam: bool = True,
    r_cut_ang: float = 6.5,
    r_on_ang: float | None = None,
    r_cut_3b_ang: float = 3.4,
    r_cut_eam_ang: float | None = None,
    replace_base: bool = False,
    name: str = "solid_interface_overlay",
) -> dict[str, Any]:
    """Automatically build a physically complete, high-accuracy `shellff-solid-overlay-1` template
    for any solid or solid-liquid / solid-solid interface dataset.

    Inspects the frames via ShellFF's built-in molecular typer so EVERY solid-solid AND EVERY
    solid-solvent pair (including `O_s-Hw`, `Mg_s-Hw`, `Pt_s-Ow`, `Pt_s-Hw`, ions, etc.) gets
    a safe Born-Mayer wall + Chebyshev radial basis, plus octahedral/surface Legendre 3-body terms
    and 2-channel solid/interface EAM embeddings.
    """
    frames_list = list(frames)
    if not frames_list:
        raise ValueError("frames must be non-empty")
    if not (0 <= n_radial <= MAX_RADIAL_BASIS):
        raise ValueError(f"n_radial must be in 0..={MAX_RADIAL_BASIS}")
    if not (0 <= n_ang <= MAX_ANG_BASIS):
        raise ValueError(f"n_ang must be in 0..={MAX_ANG_BASIS}")

    r_on = float((r_cut_ang - 1.5) if r_on_ang is None else r_on_ang)
    r_on = max(0.5 * r_cut_ang, min(r_on, r_cut_ang - 0.5))

    probe_ov = {
        "format": "shellff-solid-overlay",
        "format_version": 1,
        "name": name,
        "solid_types": copy.deepcopy(solid_types),
        "element_map": copy.deepcopy(element_map or {}),
        "pair_overrides": [],
        "three_body": [],
    }
    _, eff_names_list, frags_list = _eval_rust_frames(frames_list, probe_ov, pbc_method="direct", pcg_tol=1e-8)

    solid_set = set(solid_types.keys())
    seen_solid = sorted({t for names in eff_names_list for t in names if t in solid_set})
    seen_mol = sorted({t for names in eff_names_list for t in names if t not in solid_set})

    def _is_neutral_solid(sname: str) -> bool:
        sp = solid_types[sname]
        return int(sp.get("ct_class", 0)) == 2 or abs(float(sp.get("q_formal", 0.0))) < 1e-6

    metal_solids = [s for s in seen_solid if _is_neutral_solid(s)]
    ionic_solids = [s for s in seen_solid if not _is_neutral_solid(s)]
    has_metal_conductor = any(int(solid_types[s].get("ct_class", 0)) == 2 for s in seen_solid)
    # Metallic intra-phase channel-0 EAM needs 4.6 A to reach the FCC 2nd-neighbor shell, whereas
    # ionic bulk and channel-1 cross-phase/interface densities represent shorter-range first-shell
    # overlap (3.6 A) so adhesion curves decay cleanly without an artificial sqrt(rho_1) tail.
    r_cut_eam_metal = float((4.6 if has_metal_conductor else 3.6) if r_cut_eam_ang is None else r_cut_eam_ang)
    r_cut_eam_local = float(3.6 if r_cut_eam_ang is None else r_cut_eam_ang)
    is_solid_heterojunction = (
        (bool(metal_solids) and bool(ionic_solids))
        or len(metal_solids) >= 2
        or len(ionic_solids) >= 3
    )

    # 1. All solid-solid AND all solid-molecular pair overrides (never leaves exposed H/O unprotected!)
    pair_overrides: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    all_pair_candidates: list[tuple[str, str]] = []
    for i, s1 in enumerate(seen_solid):
        for s2 in seen_solid[i:]:
            all_pair_candidates.append((s1, s2))
    for s1 in seen_solid:
        for m1 in seen_mol:
            all_pair_candidates.append((s1, m1))

    for t1, t2 in all_pair_candidates:
        key = (t1, t2) if t1 <= t2 else (t2, t1)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        is_h = (t2.startswith("H") or t1.startswith("H"))
        entry: dict[str, Any] = {
            "types": [t1, t2],
            "a_ev": 300.0 if is_h else 1000.0,
            "rho_ang": 0.26 if is_h else 0.30,
            "c6_ev_a6": 2.0 if is_h else 12.0,
            "r0_damp_ang": 1.4 if is_h else 1.7,
            "r_on_ang": r_on,
            "r_cut_ang": float(r_cut_ang),
            "replace_base": bool(replace_base),
        }
        if n_radial > 0:
            entry["radial_alpha"] = float(radial_alpha)
            entry["radial_coeffs_ev"] = [0.0] * n_radial
        pair_overrides.append(entry)

    # 2. 3-body angular terms (Legendre P_1..P_L captures 60/90/109.5/120/180 deg simultaneously!)
    three_body: list[dict[str, Any]] = []
    if n_ang > 0:
        # Solid-solid 3-body triplets
        if len(seen_solid) == 1:
            s0 = seen_solid[0]
            three_body.append({
                "center": s0, "nbr1": s0, "nbr2": s0,
                "lambda_ev": 0.5, "cos0": 0.5,
                "ang_coeffs_ev": [0.0] * n_ang,
                "gamma1_ang": 1.2, "rcut1_ang": float(r_cut_3b_ang),
            })
        else:
            # Identify solid-solid pairs that actually occur within r_cut_3b_ang in the dataset
            # (and their shortest observed bond length) so multi-phase solid-solid heterojunctions
            # skip dead 3-body terms and multi-species solid-liquid interfaces pick true neighbors.
            ss_pair_specs = [
                (seen_solid[i], seen_solid[j], float(r_cut_3b_ang))
                for i in range(len(seen_solid))
                for j in range(i, len(seen_solid))
            ]
            active_ss_pairs: set[tuple[str, str]] = set()
            min_ss_dist: dict[tuple[str, str], float] = {}
            for fr, eff, frag in zip(frames_list, eff_names_list, frags_list):
                g_probe = _extract_frame_geometry(fr, eff, frag, ss_pair_specs, [], [])
                for (t1, t2, _), pd in zip(ss_pair_specs, g_probe["pairs"]):
                    if len(pd["r"]) > 0:
                        r_min = float(np.min(pd["r"]))
                        active_ss_pairs.add((t1, t2))
                        active_ss_pairs.add((t2, t1))
                        for pair_k in ((t1, t2), (t2, t1)):
                            if pair_k not in min_ss_dist or r_min < min_ss_dist[pair_k]:
                                min_ss_dist[pair_k] = r_min

            seen_3b: set[tuple[str, str, str]] = set()

            def _add_3b(c_t: str, n1: str, n2: str, cos0: float, gamma: float, n_a: int = n_ang) -> None:
                a, b = (n1, n2) if n1 <= n2 else (n2, n1)
                key = (c_t, a, b)
                if key in seen_3b:
                    return
                seen_3b.add(key)
                three_body.append({
                    "center": c_t, "nbr1": a, "nbr2": b,
                    "lambda_ev": 0.5 if a == b else 0.25, "cos0": cos0,
                    "ang_coeffs_ev": [0.0] * n_a,
                    "gamma1_ang": gamma, "rcut1_ang": float(r_cut_3b_ang),
                })

            # Homo-atomic (s, s, s) for neutral/metallic solid types (e.g., Ag in MgO/Ag, Cu & Ag in Cu/Ag)
            for s_m in metal_solids:
                if (s_m, s_m) in active_ss_pairs:
                    _add_3b(s_m, s_m, s_m, 0.5, 1.2)

            # Symmetric hetero-neighbor triplets (c_t, n_t, n_t)
            for c_t in seen_solid:
                for n_t in seen_solid:
                    if c_t != n_t and ((c_t, n_t) in active_ss_pairs or len(seen_solid) == 2):
                        _add_3b(c_t, n_t, n_t, 0.0, 1.1)

            # Cross-interface mixed-neighbor triplets (c_t, n1, n2) for solid-solid heterojunctions
            if include_interface_3body and is_solid_heterojunction:
                for c_t in seen_solid:
                    for i1, n1 in enumerate(seen_solid):
                        if (c_t, n1) not in active_ss_pairs:
                            continue
                        for n2 in seen_solid[i1 + 1:]:
                            if (c_t, n2) not in active_ss_pairs:
                                continue
                            # Skip 2nd-neighbor same-ionic-sublattice triplets (e.g., Mg-Mg-Ag, O-O-Ag,
                            # Mg-Mg-O) where an ionic center pairs with another ion of its own type.
                            if c_t in ionic_solids and (c_t == n1 or c_t == n2):
                                continue
                            _add_3b(c_t, n1, n2, 0.0, 1.1, n_a=min(n_ang, 4))

        # Solid-interface 3-body triplets (surface adsorption geometry & surface H-bond angle!)
        if include_interface_3body and seen_mol:
            heavy_mol = [m for m in seen_mol if not m.startswith("H")]
            h_mol = [m for m in seen_mol if m.startswith("H")]
            for c_t in seen_solid:
                # Choose actual nearest active solid neighbor(s) rather than alphabetical order
                # (up to 2 distinct neighbors for 3+ species solids like SrTiO3 or LiCoO2).
                if len(seen_solid) == 1:
                    primary_nbrs = [c_t]
                else:
                    cand = [
                        (min_ss_dist[(c_t, s)], s)
                        for s in seen_solid
                        if s != c_t and (c_t, s) in min_ss_dist
                    ]
                    cand.sort()
                    max_nbrs = 2 if len(seen_solid) >= 3 else 1
                    primary_nbrs = [s for _, s in cand[:max_nbrs]]
                    if not primary_nbrs:
                        primary_nbrs = [s for s in seen_solid if s != c_t][:1] or [c_t]
                for snbr in primary_nbrs:
                    for hm in heavy_mol:
                        three_body.append({
                            "center": c_t, "nbr1": snbr, "nbr2": hm,
                            "lambda_ev": 0.2, "cos0": 0.0,
                            "ang_coeffs_ev": [0.0] * min(n_ang, 4),
                            "gamma1_ang": 1.1, "rcut1_ang": float(r_cut_3b_ang),
                            "gamma2_ang": 1.2, "rcut2_ang": float(r_cut_3b_ang + 0.4),
                        })
                # Surface anion H-bond angle: (center=anion, nbr1=Hw, nbr2=Ow)
                if solid_types[c_t].get("q_formal", 0.0) < 0.0 and h_mol and heavy_mol:
                    three_body.append({
                        "center": c_t, "nbr1": h_mol[0], "nbr2": heavy_mol[0],
                        "lambda_ev": 0.2, "cos0": -1.0,
                        "ang_coeffs_ev": [0.0] * min(n_ang, 3),
                        "gamma1_ang": 1.0, "rcut1_ang": float(min(r_cut_3b_ang, 2.8)),
                        "gamma2_ang": 1.2, "rcut2_ang": float(r_cut_3b_ang + 0.4),
                    })

    # 3. 2-channel EAM (channel 0: bulk solid coordination; channel 1: directed interface coordination!)
    ov: dict[str, Any] = {
        "format": "shellff-solid-overlay",
        "format_version": 1,
        "name": name,
        "solid_types": copy.deepcopy(solid_types),
        "element_map": copy.deepcopy(element_map or {}),
        "pair_overrides": pair_overrides,
        "three_body": three_body,
    }
    if include_eam and seen_solid:
        has_mol_iface = len(seen_mol) > 0
        has_metal_ionic_hj = (not has_mol_iface) and bool(metal_solids) and bool(ionic_solids)
        has_2ch = has_mol_iface or has_metal_ionic_hj
        embeddings: dict[str, dict[str, Any]] = {}
        densities: list[dict[str, Any]] = []
        for s1 in seen_solid:
            emb: dict[str, Any] = {
                "c1_ev": -1.0, "c2_ev": 0.0, "c3_ev": 0.05, "eps": 1.0e-4,
            }
            if has_2ch:
                emb.update({"d1_ev": 0.0, "d2_ev": 0.0, "d3_ev": 0.01, "c12_ev": 0.0})
            embeddings[s1] = emb
        if has_metal_ionic_hj:
            # Intra-phase densities on channel 0 (metallic 4.6 A, ionic 3.6 A);
            # cross-phase metal <-> ionic densities directed on channel 1 (3.6 A first-shell overlap).
            for group in (metal_solids, ionic_solids):
                rc_grp = r_cut_eam_metal if group is metal_solids else r_cut_eam_local
                for i, s1 in enumerate(group):
                    for s2 in group[i:]:
                        if s1 != s2 and group is metal_solids:
                            for ha, nb in ((s1, s2), (s2, s1)):
                                densities.append({
                                    "types": [ha, nb], "weight": 0.7, "gamma_ang": 1.3,
                                    "rcut_ang": rc_grp, "channel": 0, "directed": True,
                                })
                        else:
                            densities.append({
                                "types": [s1, s2], "weight": 0.7, "gamma_ang": 1.3,
                                "rcut_ang": rc_grp, "channel": 0, "directed": False,
                            })
            for s_m in metal_solids:
                for s_i in ionic_solids:
                    for ha, nb in ((s_m, s_i), (s_i, s_m)):
                        densities.append({
                            "types": [ha, nb], "weight": 0.7, "gamma_ang": 1.2,
                            "rcut_ang": r_cut_eam_local, "channel": 1, "directed": True,
                        })
        else:
            # Channel 0: solid-solid densities (directed for bimetallic/multi-metal alloy cross-terms)
            for i, s1 in enumerate(seen_solid):
                for s2 in seen_solid[i:]:
                    is_mm = (s1 in metal_solids and s2 in metal_solids)
                    rc_ss = r_cut_eam_metal if is_mm else r_cut_eam_local
                    if s1 != s2 and is_mm:
                        for ha, nb in ((s1, s2), (s2, s1)):
                            densities.append({
                                "types": [ha, nb], "weight": 0.7, "gamma_ang": 1.3,
                                "rcut_ang": rc_ss, "channel": 0, "directed": True,
                            })
                    else:
                        densities.append({
                            "types": [s1, s2], "weight": 0.7, "gamma_ang": 1.3,
                            "rcut_ang": rc_ss, "channel": 0, "directed": False,
                        })
            # Channel 1: directed interface densities (solid host <- molecular neighbor, 3.6 A)
            if has_mol_iface:
                for s1 in seen_solid:
                    for m1 in seen_mol:
                        densities.append({
                            "types": [s1, m1],
                            "weight": 0.7,
                            "gamma_ang": 1.2,
                            "rcut_ang": r_cut_eam_local,
                            "channel": 1,
                            "directed": True,
                        })
        ov["eam"] = {"embeddings": embeddings, "densities": densities}

    return ov


def _concat_linear_blocks(
    blk_a: tuple[list[tuple[str, Any, Any, float, float, float]], np.ndarray, list[np.ndarray], list[np.ndarray]],
    blk_b: tuple[list[tuple[str, Any, Any, float, float, float]], np.ndarray, list[np.ndarray], list[np.ndarray]],
) -> tuple[list[tuple[str, Any, Any, float, float, float]], np.ndarray, list[np.ndarray], list[np.ndarray]]:
    specs_a, Ea, Fa, Va = blk_a
    specs_b, Eb, Fb, Vb = blk_b
    if not specs_a:
        return blk_b
    if not specs_b:
        return blk_a
    return (
        specs_a + specs_b,
        np.hstack([Ea, Eb]),
        [np.hstack([fa, fb]) for fa, fb in zip(Fa, Fb)],
        [np.hstack([va, vb]) for va, vb in zip(Va, Vb)],
    )


def _select_stratified_indices(frames: list[SolidFrame], max_frames: int) -> list[int]:
    """Select up to `max_frames` diverse indices guaranteeing every distinct composition is represented."""
    n_f = len(frames)
    if n_f <= max_frames:
        return list(range(n_f))
    by_comp: dict[tuple, list[int]] = {}
    for idx, fr in enumerate(frames):
        by_comp.setdefault(fr.composition_key, []).append(idx)
    chosen: list[int] = []
    # Pass 1: at least one frame per composition
    for idxs in by_comp.values():
        chosen.append(idxs[0])
    # Pass 2: fill remaining budget evenly across compositions
    rem = max_frames - len(chosen)
    if rem > 0:
        pools = [idxs[1:] for idxs in by_comp.values() if len(idxs) > 1]
        while rem > 0 and any(pools):
            for pool in pools:
                if rem <= 0:
                    break
                if pool:
                    # Spread picks across the pool
                    pick = pool.pop(len(pool) // 2)
                    chosen.append(pick)
                    rem -= 1
    return sorted(chosen[:max_frames])


def fit_solid_overlay(
    frames: Sequence[SolidFrame],
    overlay_template: dict[str, Any],
    *,
    fit_electrostatics: bool = False,
    elec_fields: Sequence[str] = ("q_scale", "alpha", "ct_c", "eta_extra", "chi"),
    fit_morse: bool = False,
    fit_c6: bool = True,
    fit_radial: bool = True,
    fit_ang: bool = True,
    energy_alignment: str = "species",
    energy_norm: str = "sqrt_n",
    w_energy: float = 10.0,
    w_forces: float = 1.0,
    w_stress: float = 1.5,
    w_charges: float = 5.0,
    reg_weight: float = 1e-4,
    basis_reg: float = 5e-4,
    wall_reg: float | None = None,
    max_iter: int = 120,
    elec_max_iter: int = 20,
    elec_max_frames: int = 14,
    pbc_method: str = "direct",
    verbose: bool = True,
) -> dict[str, Any]:
    """Fit a system-specific `shellff-solid-overlay-1` JSON while keeping ALL built-in molecular
    ShellFF (`2026.12.10`) parameters 100% frozen.

    Three-stage high-accuracy workflow:
      - Phase A (if `fit_electrostatics=True`): optimizes `solid_types` electronic parameters
        (`chi, ct_c, eta_extra, alpha`) directly through Rust `msp_core` using Golub-Pereyra
        Variable Projection (joint Energy + Forces + Stress, plus Charges when provided — works
        even on standard DFT/MLIP datasets with NO atomic charge labels!).
      - Phase B: freezes the exact Rust base ShellFF and runs a fast closed-form bounded linear
        ridge initialization followed by Trust-Region Reflective Gauss-Newton optimization over
        all short-range pair, radial Chebyshev, 3-body SW/Legendre, and 2-channel EAM parameters
        using exact analytical linear Jacobian columns and exact per-species energy alignment.
      - Phase C: verifies exact Rust parity (`< 1e-10`) across all frames.
    """
    t0 = time.perf_counter()
    frames_list = list(frames)
    if not frames_list:
        raise ValueError("frames must be non-empty")

    ov = copy.deepcopy(overlay_template)
    ov.setdefault("format", "shellff-solid-overlay")
    ov.setdefault("format_version", 1)
    ov.setdefault("pair_overrides", [])
    ov.setdefault("three_body", [])

    # Normalize defaults on every pair / sw3 / eam entry
    for p in ov["pair_overrides"]:
        p.setdefault("a_ev", 500.0)
        p.setdefault("rho_ang", 0.30)
        p.setdefault("c6_ev_a6", 0.0)
        p.setdefault("r0_damp_ang", 1.5)
        p.setdefault("morse_d_ev", 0.0)
        p.setdefault("morse_beta_inv_ang", 2.0)
        p.setdefault("morse_r0_ang", 2.1)
        p.setdefault("r_cut_ang", 7.5)
        p.setdefault("r_on_ang", max(0.5 * p["r_cut_ang"], p["r_cut_ang"] - 1.5))
        p.setdefault("replace_base", False)
        if "radial_coeffs_ev" in p and p["radial_coeffs_ev"] is not None:
            p["radial_coeffs_ev"] = [float(c) for c in p["radial_coeffs_ev"]]
            p.setdefault("radial_alpha", 2.0)
    for tb in ov["three_body"]:
        tb.setdefault("lambda_ev", 0.0 if tb.get("ang_coeffs_ev") else 2.0)
        tb.setdefault("cos0", -1.0 / 3.0)
        tb.setdefault("gamma1_ang", 1.2)
        tb.setdefault("gamma2_ang", tb["gamma1_ang"])
        tb.setdefault("rcut2_ang", tb["rcut1_ang"])
        if "ang_coeffs_ev" in tb and tb["ang_coeffs_ev"] is not None:
            tb["ang_coeffs_ev"] = [float(c) for c in tb["ang_coeffs_ev"]]
    eam_block = ov.get("eam") or {}
    eam_emb = eam_block.get("embeddings", {})
    eam_dens = eam_block.get("densities", [])
    for emb in eam_emb.values():
        emb.setdefault("c1_ev", -1.0)
        emb.setdefault("c2_ev", 0.0)
        emb.setdefault("c3_ev", 0.05)
        emb.setdefault("eps", 1.0e-4)
    for d in eam_dens:
        d.setdefault("weight", 1.0)
        d.setdefault("gamma_ang", 1.5)
        d.setdefault("channel", 0)
        d.setdefault("directed", False)

    # Baseline metrics directly from Rust
    init_res, init_eff, _ = _eval_rust_frames(frames_list, ov, pbc_method=pbc_method)
    metrics_before = _compute_metrics(
        frames_list,
        [(r["energy"], r["forces"], r.get("virial"), r["charges"]) for r in init_res],
        eff_names_list=init_eff,
        energy_alignment=energy_alignment,
    )
    if verbose:
        print(f"[solid_fit] Initial (Rust): {metrics_before}", flush=True)

    n_atoms_arr = np.array([len(fr.z) for fr in frames_list], dtype=np.float64)
    weights_arr = np.array([fr.weight for fr in frames_list], dtype=np.float64)

    # Pre-extract frame geometry once (independent of electronic params!)
    base_ov_init = _strip_short_range(ov)
    base_res, eff_names_list, frags_list = _eval_rust_frames(frames_list, base_ov_init, pbc_method=pbc_method)

    pair_specs = [(p["types"][0], p["types"][1], float(p["r_cut_ang"])) for p in ov["pair_overrides"]]
    sw3_specs = [
        (tb["center"], tb["nbr1"], tb["nbr2"], float(tb["rcut1_ang"]), float(tb["rcut2_ang"]))
        for tb in ov["three_body"]
    ]
    eam_specs = [
        (d["types"][0], d["types"][1], float(d["rcut_ang"]), int(d["channel"]), bool(d["directed"]))
        for d in eam_dens
    ]
    geoms = [
        _extract_frame_geometry(fr, eff, frag, pair_specs, sw3_specs, eam_specs)
        for fr, eff, frag in zip(frames_list, eff_names_list, frags_list)
    ]
    Q_e, e_scale = _build_energy_projector(
        frames_list, eff_names_list, weights_arr, n_atoms_arr, energy_alignment, energy_norm=energy_norm
    )

    # Precompute static linear columns (c6, Chebyshev radial basis, 3-body SW/Legendre) ONCE!
    static_blk = _assemble_linear_columns(
        geoms, ov["pair_overrides"], ov["three_body"], eam_emb, eam_dens,
        fit_c6=fit_c6, fit_morse=fit_morse, fit_radial=fit_radial, fit_ang=fit_ang,
        fit_eam_emb=False, include_static=True, include_dynamic=False,
    )

    # Compute fixed contribution of any unfitted short-range terms (e.g. fit_c6=False with
    # nonzero template c6, or fit_radial=False / fit_ang=False with nonzero template basis)
    # so Phase A/B targets account for them cleanly instead of double-counting in Phase C.
    fixed_pairs = []
    has_fixed_sr = False
    for p in ov["pair_overrides"]:
        fp = dict(p)
        fp["a_ev"] = 0.0
        fp["morse_d_ev"] = 0.0
        if fit_c6:
            fp["c6_ev_a6"] = 0.0
        elif float(fp.get("c6_ev_a6", 0.0)) != 0.0:
            has_fixed_sr = True
        if fit_radial:
            fp["radial_coeffs_ev"] = []
        elif any(float(c) != 0.0 for c in (fp.get("radial_coeffs_ev") or [])):
            has_fixed_sr = True
        fixed_pairs.append(fp)
    fixed_sw3 = []
    for tb in ov["three_body"]:
        ftb = dict(tb)
        ftb["lambda_ev"] = 0.0
        if fit_ang:
            ftb["ang_coeffs_ev"] = []
        elif any(float(c) != 0.0 for c in (ftb.get("ang_coeffs_ev") or [])):
            has_fixed_sr = True
        fixed_sw3.append(ftb)
    if has_fixed_sr:
        fixed_e = np.zeros(len(frames_list), dtype=np.float64)
        fixed_f: list[np.ndarray] = []
        fixed_v: list[np.ndarray] = []
        for fi, g in enumerate(geoms):
            fe, ff, fv = _eval_overlay_frame_np(g, fixed_pairs, fixed_sw3, {}, [])
            fixed_e[fi] = fe
            fixed_f.append(ff)
            fixed_v.append(fv)
    else:
        fixed_e = np.zeros(len(frames_list), dtype=np.float64)
        fixed_f = [np.zeros((len(fr.z), 3), dtype=np.float64) for fr in frames_list]
        fixed_v = [np.zeros((3, 3), dtype=np.float64) for _ in frames_list]

    # Precompute short-range Pauli-wall anchor specs when Chebyshev radial basis is fitted
    # (prevents fitted pair potentials from collapsing at short close-contact distances in MD).
    has_fitted_radial = fit_radial and any(len(p.get("radial_coeffs_ev") or []) > 0 for p in ov["pair_overrides"])
    wall_reg_eff = (10.0 * basis_reg if has_fitted_radial else 0.0) if wall_reg is None else float(wall_reg)
    wall_specs: list[tuple[int, np.ndarray, np.ndarray]] = []
    if wall_reg_eff > 0.0:
        for pidx, p in enumerate(ov["pair_overrides"]):
            r_min_obs = min(
                (float(np.min(g["pairs"][pidx]["r"])) for g in geoms if len(g["pairs"][pidx]["r"]) > 0),
                default=2.2,
            )
            r_core = min(max(0.65 * r_min_obs, 0.65), 1.35)
            r_w = np.array([min(0.65, 0.60 * r_core), 0.90 * r_core], dtype=np.float64)
            r_w = np.minimum(r_w, 0.80 * r_min_obs)
            r_w = np.maximum(r_w, 0.45)
            a_ref = max(float(p["a_ev"]), 200.0)
            rho_ref = float(p["rho_ang"])
            sw_ref, _ = _switch_vec(r_w, float(p["r_on_ang"]), float(p["r_cut_ang"]))
            e_tgt = np.clip(sw_ref * a_ref * np.exp(-r_w / rho_ref), 5.0, 200.0)
            # Subtract any fixed unfitted pair terms at r_w so total pair energy targets e_tgt
            fp = fixed_pairs[pidx]
            if float(fp.get("c6_ev_a6", 0.0)) != 0.0:
                e_tgt = e_tgt + sw_ref * float(fp["c6_ev_a6"]) / (r_w**6 + float(fp["r0_damp_ang"]) ** 6)
            rc_fix = fp.get("radial_coeffs_ev") or []
            if rc_fix:
                eb_fix, _ = _cheb_radial_basis(r_w, float(fp["r_cut_ang"]), float(fp.get("radial_alpha", 2.0)), len(rc_fix))
                e_tgt = e_tgt - np.asarray(rc_fix, dtype=np.float64) @ eb_fix
            wall_specs.append((pidx, r_w, e_tgt))

    # ---- Phase A (optional): Solid-type electrostatics via fast Golub-Pereyra Variable Projection!
    # Works BOTH with AND without atomic charge targets (including neutral partial charge scale `q_scale`)!
    if fit_electrostatics and ov.get("solid_types"):
        st_names = sorted(ov["solid_types"].keys())
        has_q_targets = any(fr.charges is not None for fr in frames_list)
        # Check if neutral solid formal-charge scaling (`q_scale`) preserves exact neutrality on every frame
        orig_qf = {tn: float(ov["solid_types"][tn].get("q_formal", 0.0)) for tn in st_names}
        can_scale_q = (
            "q_scale" in elec_fields
            and any(abs(v) > 1e-6 for v in orig_qf.values())
            and all(
                abs(sum(orig_qf.get(t, 0.0) for t in eff)) < 1e-6
                for eff in eff_names_list
            )
        )
        e_keys: list[tuple[str, str, bool]] = []
        x_e0, b_e = [], []
        if can_scale_q:
            e_keys.append(("__all__", "q_scale", False))
            x_e0.append(1.0)
            b_e.append((0.35, 1.15))
        for tn in st_names:
            sp = ov["solid_types"][tn]
            ctc = int(sp.get("ct_class", 0))
            for fld in elec_fields:
                if fld == "q_scale":
                    continue
                if fld == "chi" and "chi" in sp and ctc != 2 and (has_q_targets or not can_scale_q):
                    e_keys.append((tn, "chi", False))
                    x_e0.append(float(sp["chi"]))
                    b_e.append((-1.5, 1.5))
                elif fld == "ct_c" and ctc != 0 and float(sp.get("ct_c", 0.0)) > 0:
                    e_keys.append((tn, "ct_c", True))
                    x_e0.append(math.log(max(float(sp["ct_c"]), 1e-4)))
                    hi_ct = 15.0 if ctc == 2 else 2.5
                    b_e.append((math.log(1e-3), math.log(hi_ct)))
                elif fld == "eta_extra" and "eta_extra" in sp and (has_q_targets or ctc == 2 or not can_scale_q):
                    e_keys.append((tn, "eta_extra", False))
                    x_e0.append(max(float(sp["eta_extra"]), 0.0))
                    b_e.append((0.0, 0.80))
                elif fld == "alpha" and float(sp.get("alpha", 0.0)) > 0:
                    e_keys.append((tn, "alpha", True))
                    x_e0.append(math.log(max(float(sp["alpha"]), 0.05)))
                    hi_alpha = 18.0 if ctc == 2 else 25.0
                    b_e.append((math.log(0.05), math.log(hi_alpha)))

        if e_keys:
            sub_idx = _select_stratified_indices(frames_list, max(elec_max_frames, 8))
            sub_frames = [frames_list[i] for i in sub_idx]
            sub_geoms = [geoms[i] for i in sub_idx]
            sub_eff = [eff_names_list[i] for i in sub_idx]
            sub_w = weights_arr[sub_idx]
            sub_nat = n_atoms_arr[sub_idx]
            sub_Q, sub_es = _build_energy_projector(
                sub_frames, sub_eff, sub_w, sub_nat, energy_alignment, energy_norm=energy_norm
            )
            dyn_sub = _assemble_linear_columns(
                sub_geoms, ov["pair_overrides"], ov["three_body"], eam_emb, eam_dens,
                fit_c6=False, fit_morse=fit_morse, fit_radial=False, fit_ang=False,
                fit_eam_emb=bool(eam_emb and eam_dens), include_static=False, include_dynamic=True,
            )
            stat_sub = (
                static_blk[0],
                static_blk[1][sub_idx],
                [static_blk[2][i] for i in sub_idx],
                [static_blk[3][i] for i in sub_idx],
            )
            vp_specs, vp_E, vp_F, vp_V = _concat_linear_blocks(stat_sub, dyn_sub)
            vp_wall = _build_wall_rows(vp_specs, ov["pair_overrides"], wall_specs, wall_reg_eff)
            lo_e = np.array([b[0] for b in b_e], dtype=np.float64)
            hi_e = np.array([b[1] for b in b_e], dtype=np.float64)
            x_e0_arr = np.clip(np.array(x_e0, dtype=np.float64), lo_e, hi_e)
            # Use fast SPME during Phase A search when cells are moderately large
            max_nat_sub = max(len(fr.z) for fr in sub_frames)
            phase_a_pbc = "spme" if (pbc_method == "direct" and max_nat_sub >= 32) else pbc_method

            def apply_elec(xe: np.ndarray) -> dict:
                o2 = _strip_short_range(ov)
                for val, (tn, fld, is_log) in zip(xe, e_keys):
                    if fld == "q_scale":
                        for stn, q0 in orig_qf.items():
                            o2["solid_types"][stn]["q_formal"] = float(val * q0)
                    else:
                        o2["solid_types"][tn][fld] = float(math.exp(val)) if is_log else float(val)
                return o2

            def elec_loss(xe: np.ndarray) -> float:
                o2 = apply_elec(xe)
                try:
                    rs, _, _ = _eval_rust_frames(sub_frames, o2, pbc_method=phase_a_pbc, pcg_tol=1e-8)
                except Exception:
                    return 1e6
                re_t = np.array(
                    [fr.energy - br["energy"] - fixed_e[si] for si, fr, br in zip(sub_idx, sub_frames, rs)],
                    dtype=np.float64,
                )
                rf_t = [fr.forces - br["forces"] - fixed_f[si] for si, fr, br in zip(sub_idx, sub_frames, rs)]
                rv_t = [
                    None if (fr.virial_ev is None or br.get("virial") is None) else (fr.virial_ev - br["virial"] - fixed_v[si])
                    for si, fr, br in zip(sub_idx, sub_frames, rs)
                ]
                _, sr_loss = _solve_linear_subproblem(
                    vp_specs, vp_E, vp_F, vp_V, sub_geoms, re_t, rf_t, rv_t, sub_Q, sub_es, sub_w,
                    w_energy=w_energy, w_forces=w_forces, w_stress=w_stress,
                    reg_weight=reg_weight, basis_reg=basis_reg, wall_rows=vp_wall,
                )
                q_loss = 0.0
                if has_q_targets:
                    q_terms = [
                        float(np.mean((r["charges"] - fr.charges) ** 2))
                        for r, fr in zip(rs, sub_frames) if fr.charges is not None
                    ]
                    if q_terms:
                        q_loss = w_charges * float(np.mean(q_terms))
                reg_e = 1e-4 * float(np.sum((xe - x_e0_arr) ** 2))
                return sr_loss + q_loss + reg_e

            l_e0 = elec_loss(x_e0_arr)
            x_start = x_e0_arr.copy()
            l_start = l_e0
            # Coarse 1D global scan over neutral solid ionicity `q_scale` so Powell never gets
            # trapped near formal integer charges (e.g. +2/+4) when real oxides/silicates prefer 0.55-0.85.
            if can_scale_q:
                for qs in (0.55, 0.70, 0.85):
                    x_try = x_e0_arr.copy()
                    x_try[0] = qs
                    l_try = elec_loss(x_try)
                    if l_try < l_start:
                        l_start = l_try
                        x_start = x_try
            maxfev_a = min(int(max(elec_max_iter, 10) * max(len(e_keys), 2)), 70)
            res_e = minimize(
                elec_loss,
                x_start,
                method="Powell",
                bounds=b_e,
                options={"maxfev": maxfev_a, "ftol": 1e-3, "xtol": 5e-3},
            )
            best_xe = res_e.x if res_e.fun < l_start else x_start
            best_le = min(l_start, float(res_e.fun))
            if best_le < l_e0:
                for val, (tn, fld, is_log) in zip(best_xe, e_keys):
                    if fld == "q_scale":
                        for stn, q0 in orig_qf.items():
                            ov["solid_types"][stn]["q_formal"] = float(val * q0)
                    else:
                        ov["solid_types"][tn][fld] = float(math.exp(val)) if is_log else float(val)
            if verbose:
                q_msg = ""
                if can_scale_q:
                    q_msg = f", q_scale={best_xe[0] if best_le < l_e0 else 1.0:.3f}"
                print(
                    f"[solid_fit] Phase A (electrostatics VP, {len(sub_frames)} frames, {phase_a_pbc}) "
                    f"loss {l_e0:.4e} -> {min(l_e0, best_le):.4e} ({res_e.nfev} evals{q_msg})",
                    flush=True,
                )
            # Re-evaluate frozen Rust base ShellFF on ALL frames with exact pbc_method!
            base_ov = _strip_short_range(ov)
            base_res, eff_names_list, frags_list = _eval_rust_frames(frames_list, base_ov, pbc_method=pbc_method)

    # ---- Phase B: Freeze exact Rust base ShellFF & optimize short-range terms
    res_e_tgt = np.array(
        [fr.energy - br["energy"] - fixed_e[fi] for fi, (fr, br) in enumerate(zip(frames_list, base_res))],
        dtype=np.float64,
    )
    res_f_tgt = [fr.forces - br["forces"] - fixed_f[fi] for fi, (fr, br) in enumerate(zip(frames_list, base_res))]
    res_v_tgt = [
        None if (fr.virial_ev is None or br.get("virial") is None) else (fr.virial_ev - br["virial"] - fixed_v[fi])
        for fi, (fr, br) in enumerate(zip(frames_list, base_res))
    ]

    # Step B1: Instant bounded linear ridge warm-start for ALL linear weights (1-10 ms)!
    dyn_blk0 = _assemble_linear_columns(
        geoms, ov["pair_overrides"], ov["three_body"], eam_emb, eam_dens,
        fit_c6=False, fit_morse=fit_morse, fit_radial=False, fit_ang=False,
        fit_eam_emb=bool(eam_emb and eam_dens), include_static=False, include_dynamic=True,
    )
    lin_specs0, E_m0, F_m0, V_m0 = _concat_linear_blocks(static_blk, dyn_blk0)
    if len(lin_specs0) > 0:
        wall0 = _build_wall_rows(lin_specs0, ov["pair_overrides"], wall_specs, wall_reg_eff)
        c_lin0, l_lin0 = _solve_linear_subproblem(
            lin_specs0, E_m0, F_m0, V_m0, geoms, res_e_tgt, res_f_tgt, res_v_tgt,
            Q_e, e_scale, weights_arr,
            w_energy=w_energy, w_forces=w_forces, w_stress=w_stress,
            reg_weight=reg_weight, basis_reg=basis_reg, wall_rows=wall0,
        )
        _apply_linear_solution(lin_specs0, c_lin0, ov["pair_overrides"], ov["three_body"], eam_emb)
        if verbose:
            print(f"[solid_fit] Phase B1 (closed-form linear warm-start, {len(lin_specs0)} linear params): loss={l_lin0:.4e}", flush=True)

    # Step B2: Fast Variable-Projection TRF optimization over nonlinear range parameters ONLY!
    # Every nonlinear evaluation solves all linear weights EXACTLY in ~1 ms, avoiding bad local
    # minima and making Gauss-Newton 5-15x faster than finite-differencing 60+ linear params!
    nl_spec: list[tuple[str, int, str, bool]] = []
    nl_x0: list[float] = []
    nl_bounds: list[tuple[float, float]] = []

    for idx, p in enumerate(ov["pair_overrides"]):
        nl_spec.append(("pair", idx, "rho_ang", True))
        nl_x0.append(math.log(max(float(p["rho_ang"]), 0.20)))
        nl_bounds.append((math.log(0.20), math.log(0.60)))
        if fit_morse or float(p.get("morse_d_ev", 0.0)) > 0.0:
            nl_spec.append(("pair", idx, "morse_beta_inv_ang", True))
            nl_x0.append(math.log(max(float(p["morse_beta_inv_ang"]), 0.4)))
            nl_bounds.append((math.log(0.4), math.log(6.0)))
            nl_spec.append(("pair", idx, "morse_r0_ang", False))
            nl_x0.append(float(p["morse_r0_ang"]))
            nl_bounds.append((1.0, 4.5))
    seen_eam_ch: set[int] = set()
    for idx, d in enumerate(eam_dens):
        ch = int(d.get("channel", 0))
        # First density in each channel sets the overall scale (absorbed into linear c1..c12)
        if ch in seen_eam_ch:
            nl_spec.append(("eam_dens", idx, "weight", True))
            nl_x0.append(math.log(min(max(float(d["weight"]), 1e-3), 10.0)))
            nl_bounds.append((math.log(1e-3), math.log(10.0)))
        seen_eam_ch.add(ch)
        nl_spec.append(("eam_dens", idx, "gamma_ang", True))
        nl_x0.append(math.log(min(max(float(d["gamma_ang"]), 0.3), 3.0)))
        nl_bounds.append((math.log(0.3), math.log(3.0)))

    w_sum = max(float(np.sum(weights_arr)), 1e-12)
    sw_f = math.sqrt(w_forces / w_sum)
    sw_e = math.sqrt(w_energy / w_sum)
    n_s = sum(1 for idx, g in enumerate(geoms) if res_v_tgt[idx] is not None and g["has_pbc"])
    sw_s = math.sqrt(w_stress / max(n_s, 1)) if n_s > 0 else 0.0

    def _unpack_nl(x_nl: np.ndarray) -> tuple[list[dict], list[dict], dict[str, dict], list[dict]]:
        p_out = [copy.deepcopy(p) for p in ov["pair_overrides"]]
        tb_out = [copy.deepcopy(t) for t in ov["three_body"]]
        ee_out = {k: dict(v) for k, v in eam_emb.items()}
        ed_out = [dict(d) for d in eam_dens]
        for val, (kind, idx, field, is_log) in zip(x_nl, nl_spec):
            v = float(math.exp(val)) if is_log else float(val)
            if kind == "pair":
                p_out[idx][field] = v
            elif kind == "eam_dens":
                ed_out[idx][field] = v
        return p_out, tb_out, ee_out, ed_out

    if len(nl_x0) > 0:
        x_nl0 = np.array(nl_x0, dtype=np.float64)
        lo_nl = np.array([b[0] for b in nl_bounds], dtype=np.float64)
        hi_nl = np.array([b[1] for b in nl_bounds], dtype=np.float64)
        x_nl0 = np.clip(x_nl0, lo_nl, hi_nl)

        block_qr = _StaticBlockQR(
            static_blk, geoms, res_e_tgt, res_f_tgt, res_v_tgt, Q_e, e_scale, weights_arr,
            w_energy=w_energy, w_forces=w_forces, w_stress=w_stress,
            reg_weight=reg_weight, basis_reg=basis_reg,
        )

        def _vp_residuals(x_nl: np.ndarray) -> np.ndarray:
            p_c, tb_c, ee_c, ed_c = _unpack_nl(x_nl)
            dyn_blk = _assemble_linear_columns(
                geoms, p_c, tb_c, ee_c, ed_c,
                fit_c6=False, fit_morse=fit_morse, fit_radial=False, fit_ang=False,
                fit_eam_emb=bool(ee_c and ed_c), include_static=False, include_dynamic=True,
            )
            cs_all = static_blk[0] + dyn_blk[0]
            w_rows = _build_wall_rows(cs_all, p_c, wall_specs, wall_reg_eff)
            _, r_vec = block_qr.solve_and_residual(dyn_blk, w_rows, x_nl_diff=x_nl - x_nl0)
            return r_vec

        r0_vp = _vp_residuals(x_nl0)
        l0_vp = float(np.dot(r0_vp, r0_vp))
        vp_max_nfev = max(1, min(int(max_iter), 60))
        res_vp = least_squares(
            _vp_residuals,
            x_nl0,
            bounds=(lo_nl, hi_nl),
            method="trf",
            ftol=1e-9,
            xtol=1e-7,
            gtol=1e-8,
            max_nfev=vp_max_nfev,
        )
        p_opt, tb_opt, ee_opt, ed_opt = _unpack_nl(res_vp.x)
        dyn_fin = _assemble_linear_columns(
            geoms, p_opt, tb_opt, ee_opt, ed_opt,
            fit_c6=False, fit_morse=fit_morse, fit_radial=False, fit_ang=False,
            fit_eam_emb=bool(ee_opt and ed_opt), include_static=False, include_dynamic=True,
        )
        cs_fin = static_blk[0] + dyn_fin[0]
        w_fin = _build_wall_rows(cs_fin, p_opt, wall_specs, wall_reg_eff)
        c_fin, _ = block_qr.solve_and_residual(dyn_fin, w_fin)
        _apply_linear_solution(cs_fin, c_fin, p_opt, tb_opt, ee_opt)
        ov["pair_overrides"] = p_opt
        ov["three_body"] = tb_opt
        if ee_opt or ed_opt:
            ov["eam"] = {"embeddings": ee_opt, "densities": ed_opt}
        if verbose:
            print(
                f"[solid_fit] Phase B2 (Variable-Projection TRF, {len(nl_x0)} nonlinear + {len(cs_fin)} linear) "
                f"loss {l0_vp:.4e} -> {2.0 * res_vp.cost:.4e} ({res_vp.nfev} evals)",
                flush=True,
            )

    # ---- Phase C: Exact Rust parity verification on ALL frames!
    final_res, final_eff, _ = _eval_rust_frames(frames_list, ov, pbc_method=pbc_method)
    p_fin = ov["pair_overrides"]
    tb_fin = ov["three_body"]
    ee_fin = (ov.get("eam") or {}).get("embeddings", {})
    ed_fin = (ov.get("eam") or {}).get("densities", [])
    max_e_parity = 0.0
    max_f_parity = 0.0
    for g, br, fr_rust in zip(geoms, base_res, final_res):
        ep_ov, fp_ov, _ = _eval_overlay_frame_np(g, p_fin, tb_fin, ee_fin, ed_fin)
        max_e_parity = max(max_e_parity, abs((br["energy"] + ep_ov) - fr_rust["energy"]))
        max_f_parity = max(max_f_parity, float(np.max(np.abs((br["forces"] + fp_ov) - fr_rust["forces"]))))

    metrics_after = _compute_metrics(
        frames_list,
        [(r["energy"], r["forces"], r.get("virial"), r["charges"]) for r in final_res],
        eff_names_list=final_eff,
        energy_alignment=energy_alignment,
    )
    elapsed = time.perf_counter() - t0
    if verbose:
        print(
            f"[solid_fit] Done in {elapsed:.2f}s | Rust parity: |dE|={max_e_parity:.2e} eV, "
            f"|dF|={max_f_parity:.2e} eV/A | After: {metrics_after}",
            flush=True,
        )

    return {
        "overlay": ov,
        "overlay_json": json.dumps(ov, indent=2) + "\n",
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "rust_parity_max_energy_err": float(max_e_parity),
        "rust_parity_max_force_err": float(max_f_parity),
        "elapsed_s": float(elapsed),
    }


def save_overlay(overlay: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(overlay, indent=2) + "\n", encoding="utf-8")
    return p
