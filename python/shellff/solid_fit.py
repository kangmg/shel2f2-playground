"""On-the-fly Solid & Solid-Liquid Interface Overlay Fitter for ShellFF (`shellff-solid-overlay-1`).

Keeps ALL built-in molecular ShellFF parameters (`2026.12.10`) 100% FROZEN while fitting
system-specific solid and solid-solvent overlay parameters in seconds directly from ASE
`Atoms` / `.extxyz` frames (periodic 3D PBC or non-periodic clusters) against reference:
  - Total / relative energies (with exact closed-form per-stoichiometry reference energy
    alignment so arbitrary DFT / MLIP energy zeros cancel exactly),
  - Atomic forces (`eV/A`),
  - 3x3 virial / stress tensors (`eV/A^3`, ASE convention),
  - Optional atomic charges (`e`) for tuning dynamic SQE solid charges (`chi, ct_c, eta_extra, alpha`).

Supported overlay physics (100% matched to Rust `crates/msp-core/src/shellff/solid.rs`):
  1. `solid_types`: custom bond-free (or bonded) solid atom types with ShellFF SQE + Thole.
  2. `pair_overrides`: Damped Buckingham `A exp(-r/rho) - C6 / (r^6 + R0^6)` + optional
     shifted Morse `D ((1 - exp(-beta*(r-r_e)))^2 - 1)` with C^2 quintic cutoff.
  3. `three_body`: Stillinger-Weber angular stiffness `lambda * g(r1) * g(r2) * (cos - cos0)^2` (`lambda >= 0`).
  4. `eam`: Finnis-Sinclair density embedding `c1*(sqrt(rho+eps^2)-eps) + c2*rho + c3*rho^2` (`c3 >= 0`).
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
from scipy.optimize import least_squares, minimize

from microsolvation_playground.engines.shellff import ShellffEngine

# Unit conversions matching crates/msp-core/src/shellff/units.rs
BOHR_TO_ANGSTROM = 0.529177210903
ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM
HARTREE_TO_EV = 27.211386245988
EV_TO_HARTREE = 1.0 / HARTREE_TO_EV


@dataclass
class SolidFrame:
    """One periodic (or 0D) reference frame in Angstrom / eV / eV/A / eV/A^3."""

    z: np.ndarray  # (N,) int64
    pos: np.ndarray  # (N, 3) float64, Angstrom
    energy: float  # eV
    forces: np.ndarray  # (N, 3) float64, eV/A
    cell: np.ndarray | None = None  # (3, 3) float64 row lattice vectors in Angstrom, or None
    stress: np.ndarray | None = None  # (3, 3) or Voigt-6 in eV/A^3 (ASE convention: dE/d eps / V)
    charges: np.ndarray | None = None  # (N,) float64, optional target charges
    charge: int = 0
    atom_solid_types: list[str | None] | None = None
    weight: float = 1.0
    name: str = ""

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
        weight: float = 1.0,
        name: str = "",
    ) -> "SolidFrame":
        z = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
        pos = np.asarray(atoms.get_positions(), dtype=np.float64)
        pbc = np.asarray(atoms.get_pbc(), dtype=bool)
        cell = np.asarray(atoms.get_cell().array, dtype=np.float64) if pbc.all() else None
        # Prefer cached calculator/info properties cleanly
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
            atom_solid_types = [
                None if (x is None or str(x) == "") else str(x) for x in atoms.arrays["shellff_type"]
            ]
        q_tot = int(atoms.info.get("charge", 0)) if charge is None else int(charge)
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
    eam_specs: list[tuple[str, str, float]],
) -> dict[str, Any]:
    """Precompute exact periodic (or 0D) pair, triplet, and EAM neighbor lists in Angstrom."""
    n = len(frame.z)
    pair_max = max((rc for _, _, rc in pair_specs), default=0.0)
    sw3_max = max((max(r1, r2) for _, _, _, r1, r2 in sw3_specs), default=0.0)
    eam_max = max((rc for _, _, rc in eam_specs), default=0.0)
    r_mb = max(sw3_max, eam_max)

    # Map pair key -> list of spec indices (usually 1)
    pair_lookup: dict[tuple[str, str], int] = {}
    for idx, (t1, t2, _) in enumerate(pair_specs):
        pair_lookup[(t1, t2)] = idx
        pair_lookup[(t2, t1)] = idx

    # Pre-index periodic images if PBC
    if frame.cell is not None:
        cell = np.asarray(frame.cell, dtype=np.float64).reshape(3, 3)
        p_box, shifts = _wrap_positions(frame.pos, cell)
    else:
        cell = None
        p_box = frame.pos.copy()
        shifts = np.zeros((n, 3), dtype=np.int64)

    # 1. Pair entries per pair_spec: (i, j, d_vec (r_i - (r_j + L)), r, mult)
    pair_data: list[dict[str, np.ndarray]] = []
    p_buckets: list[list[tuple[int, int, np.ndarray, float, float]]] = [[] for _ in pair_specs]
    if pair_specs:
        if cell is not None:
            bx, by, bz = _image_bounds(cell, pair_max)
            all_sh, half_sh = [], []
            for nx in range(-bx, bx + 1):
                for ny in range(-by, by + 1):
                    for nz in range(-bz, bz + 1):
                        lv = nx * cell[0] + ny * cell[1] + nz * cell[2]
                        all_sh.append(((nx, ny, nz), lv))
                        if nx > 0 or (nx == 0 and (ny > 0 or (ny == 0 and nz > 0))):
                            half_sh.append(((nx, ny, nz), lv))
            for i in range(n):
                ti = effective_names[i]
                # Self images
                pidx = pair_lookup.get((ti, ti))
                if pidx is not None:
                    rc = pair_specs[pidx][2]
                    rc2 = rc * rc
                    for _, lv in half_sh:
                        d = -lv
                        r2 = float(np.dot(d, d))
                        if 1e-16 < r2 < rc2:
                            p_buckets[pidx].append((i, i, d, math.sqrt(r2), 1.0))
                for j in range(i + 1, n):
                    pidx = pair_lookup.get((ti, effective_names[j]))
                    if pidx is None:
                        continue
                    rc = pair_specs[pidx][2]
                    rc2 = rc * rc
                    same_f = int(frag[i]) == int(frag[j])
                    sdiff = (
                        int(shifts[j, 0] - shifts[i, 0]),
                        int(shifts[j, 1] - shifts[i, 1]),
                        int(shifts[j, 2] - shifts[i, 2]),
                    )
                    base_d = p_box[i] - p_box[j]
                    for nv, lv in all_sh:
                        if same_f and nv == sdiff:
                            continue
                        d = base_d - lv
                        r2 = float(np.dot(d, d))
                        if 1e-16 < r2 < rc2:
                            p_buckets[pidx].append((i, j, d, math.sqrt(r2), 1.0))
        else:
            for i in range(n):
                ti = effective_names[i]
                for j in range(i + 1, n):
                    if int(frag[i]) == int(frag[j]):
                        continue
                    pidx = pair_lookup.get((ti, effective_names[j]))
                    if pidx is None:
                        continue
                    rc = pair_specs[pidx][2]
                    d = p_box[i] - p_box[j]
                    r2 = float(np.dot(d, d))
                    if 1e-16 < r2 < rc * rc:
                        p_buckets[pidx].append((i, j, d, math.sqrt(r2), 1.0))

    for b in p_buckets:
        if b:
            pair_data.append({
                "i": np.array([x[0] for x in b], dtype=np.int64),
                "j": np.array([x[1] for x in b], dtype=np.int64),
                "d": np.array([x[2] for x in b], dtype=np.float64),
                "r": np.array([x[3] for x in b], dtype=np.float64),
                "mult": np.array([x[4] for x in b], dtype=np.float64),
            })
        else:
            pair_data.append({
                "i": np.zeros(0, dtype=np.int64),
                "j": np.zeros(0, dtype=np.int64),
                "d": np.zeros((0, 3), dtype=np.float64),
                "r": np.zeros(0, dtype=np.float64),
                "mult": np.zeros(0, dtype=np.float64),
            })

    # 2 & 3. Directed neighbors for 3-body SW and EAM
    sw3_data: list[dict[str, np.ndarray]] = []
    eam_data: list[dict[str, np.ndarray]] = []
    if r_mb > 0.0:
        nbrs: list[list[tuple[int, np.ndarray, float]]] = [[] for _ in range(n)]
        if cell is not None:
            bx, by, bz = _image_bounds(cell, r_mb)
            mb_sh = [
                ((nx, ny, nz), nx * cell[0] + ny * cell[1] + nz * cell[2])
                for nx in range(-bx, bx + 1)
                for ny in range(-by, by + 1)
                for nz in range(-bz, bz + 1)
            ]
            rc2 = r_mb * r_mb
            for i in range(n):
                for j in range(n):
                    diff = p_box[j] - p_box[i]
                    for nv, lv in mb_sh:
                        if i == j and nv == (0, 0, 0):
                            continue
                        v = diff + lv
                        r2 = float(np.dot(v, v))
                        if 1e-16 < r2 < rc2:
                            nbrs[i].append((j, v, math.sqrt(r2)))
        else:
            rc2 = r_mb * r_mb
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    v = p_box[j] - p_box[i]
                    r2 = float(np.dot(v, v))
                    if 1e-16 < r2 < rc2:
                        nbrs[i].append((j, v, math.sqrt(r2)))

        # Triplets per sw3 spec
        for center_t, n1_t, n2_t, rc1, rc2_s in sw3_specs:
            js, is_, ks, v1s, r1s, v2s, r2s = [], [], [], [], [], [], []
            for j in range(n):
                if effective_names[j] != center_t:
                    continue
                jn = nbrs[j]
                for a in range(len(jn)):
                    i_idx, v1, r1 = jn[a]
                    ti = effective_names[i_idx]
                    for b in range(a + 1, len(jn)):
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

        # Directed density edges per eam density spec
        for t1, t2, rc_e in eam_specs:
            is_, js_, vs_, rs_ = [], [], [], []
            for i in range(n):
                ti = effective_names[i]
                for j, v, r in nbrs[i]:
                    tj = effective_names[j]
                    if ((ti == t1 and tj == t2) or (ti == t2 and tj == t1)) and r < rc_e:
                        is_.append(i); js_.append(j); vs_.append(v); rs_.append(r)
            eam_data.append({
                "i": np.array(is_, dtype=np.int64),
                "j": np.array(js_, dtype=np.int64),
                "v": np.array(vs_, dtype=np.float64).reshape(-1, 3),
                "r": np.array(rs_, dtype=np.float64),
            })

    return {
        "n_atoms": n,
        "has_pbc": cell is not None,
        "volume": abs(float(np.linalg.det(cell))) if cell is not None else 1.0,
        "effective_names": effective_names,
        "pairs": pair_data,
        "sw3": sw3_data,
        "eam": eam_data,
    }


def _eval_overlay_frame_np(
    geom: dict[str, Any],
    pair_params: list[dict[str, float]],
    sw3_params: list[dict[str, float]],
    eam_emb: dict[str, dict[str, float]],
    eam_dens: list[dict[str, float]],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact vectorized NumPy mirror of Rust `CompiledSolidOverlay::eval_pbc / eval_nonperiodic`
    (returns `(energy_ev, forces_ev_a, virial_ev)`)."""
    n = geom["n_atoms"]
    energy = 0.0
    grad = np.zeros((n, 3), dtype=np.float64)
    virial = np.zeros((3, 3), dtype=np.float64)

    # 1. Pair overrides (Damped Buckingham + shifted Morse)
    for pdata, p in zip(geom["pairs"], pair_params):
        r = pdata["r"]
        if len(r) == 0:
            continue
        a_ev = p["a_ev"]
        inv_rho = 1.0 / p["rho_ang"]
        c6 = p["c6_ev_a6"]
        r0_6 = p["r0_damp_ang"] ** 6
        md = p["morse_d_ev"]
        mb = p["morse_beta_inv_ang"]
        mr0 = p["morse_r0_ang"]
        r_on = p["r_on_ang"]
        r_cut = p["r_cut_ang"]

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
        mult = pdata["mult"]
        energy += float(np.sum(mult * sw * e_raw))
        dep = mult * (dsw * e_raw + sw * de_raw)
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

    # 2. Stillinger-Weber 3-body
    for tdata, p in zip(geom["sw3"], sw3_params):
        r1 = tdata["r1"]
        if len(r1) == 0 or p["lambda_ev"] == 0.0:
            continue
        r2 = tdata["r2"]
        v1 = tdata["v1"]
        v2 = tdata["v2"]
        lam = p["lambda_ev"]
        cos0 = p["cos0"]
        g1, dg1 = _sw_cutoff_vec(r1, p["gamma1_ang"], p["rcut1_ang"])
        g2, dg2 = _sw_cutoff_vec(r2, p["gamma2_ang"], p["rcut2_ang"])
        u1 = v1 / r1[:, None]
        u2 = v2 / r2[:, None]
        c = np.clip(np.sum(u1 * u2, axis=1), -1.0, 1.0)
        dc = c - cos0
        energy += float(np.sum(lam * g1 * g2 * dc * dc))

        pref1 = lam * dg1 * g2 * dc * dc
        pref2 = lam * g1 * dg2 * dc * dc
        pref_c = 2.0 * lam * g1 * g2 * dc
        gv1 = pref1[:, None] * u1 + (pref_c / r1)[:, None] * (u2 - c[:, None] * u1)
        gv2 = pref2[:, None] * u2 + (pref_c / r2)[:, None] * (u1 - c[:, None] * u2)
        np.add.at(grad, tdata["i"], gv1)
        np.add.at(grad, tdata["k"], gv2)
        np.add.at(grad, tdata["j"], -(gv1 + gv2))
        if geom["has_pbc"]:
            virial += gv1.T @ v1 + gv2.T @ v2

    # 3. Finnis-Sinclair / EAM embedding
    if eam_emb and eam_dens:
        rho = np.zeros(n, dtype=np.float64)
        cached = []
        for edata, p in zip(geom["eam"], eam_dens):
            r = edata["r"]
            if len(r) == 0:
                cached.append(None)
                continue
            g, dg = _sw_cutoff_vec(r, p["gamma_ang"], p["rcut_ang"])
            np.add.at(rho, edata["i"], p["weight"] * g)
            cached.append((edata, p, dg))
        d_embed = np.zeros(n, dtype=np.float64)
        eff_names = geom["effective_names"]
        for i, tn in enumerate(eff_names):
            emb = eam_emb.get(tn)
            if emb is None:
                continue
            eps = emb["eps"]
            s = math.sqrt(rho[i] + eps * eps)
            energy += emb["c1_ev"] * (s - eps) + emb["c2_ev"] * rho[i] + emb["c3_ev"] * rho[i] * rho[i]
            d_embed[i] = 0.5 * emb["c1_ev"] / s + emb["c2_ev"] + 2.0 * emb["c3_ev"] * rho[i]
        for item in cached:
            if item is None:
                continue
            edata, p, dg = item
            ii = edata["i"]
            jj = edata["j"]
            v = edata["v"]
            r = edata["r"]
            coef = d_embed[ii] * p["weight"] * dg / r
            gv = coef[:, None] * v
            neq = ii != jj
            if np.any(neq):
                np.add.at(grad, jj[neq], gv[neq])
                np.add.at(grad, ii[neq], -gv[neq])
            if geom["has_pbc"]:
                virial += gv.T @ v

    return energy, -grad, virial


def _strip_short_range(overlay_template: dict) -> dict:
    """Copy overlay keeping ONLY `solid_types` & `element_map` (zero pair/sw3/eam terms) so Rust
    computes the exact frozen base ShellFF electrostatics + Thole + molecular terms."""
    return {
        "format": "shellff-solid-overlay",
        "format_version": 1,
        "name": overlay_template.get("name", "base_only"),
        "solid_types": copy.deepcopy(overlay_template.get("solid_types", {})),
        "element_map": copy.deepcopy(overlay_template.get("element_map", {})),
        "pair_overrides": [],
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
        key = (fr.composition_key, fr.cell is not None)
        eng = eng_cache.get(key)
        if eng is None:
            eng = ShellffEngine(overlay=overlay).setup(
                fr.z,
                fr.pos,
                charge=fr.charge,
                cell=fr.cell,
                atom_solid_types=fr.atom_solid_types,
            )
            eng_cache[key] = eng
        res = eng.compute(
            fr.pos,
            cell=fr.cell,
            **({"pbc_method": pbc_method, "pcg_tol": pcg_tol} if fr.cell is not None else {"pcg_tol": pcg_tol}),
        )
        results.append(res)
        # Reconstruct effective atom type names identical to Rust `attach_solid_overlay`
        base_types = list(eng.model.atom_types)
        ast = fr.atom_solid_types
        eff = []
        for i in range(len(fr.z)):
            chosen = ast[i] if ast is not None else el_map.get(int(fr.z[i]))
            eff.append(chosen if (chosen is not None and chosen in st_map) else base_types[i])
        eff_names_list.append(eff)
        frags_list.append(np.asarray(eng.fragment_ids, dtype=np.int64))
    return results, eff_names_list, frags_list


def _compute_metrics(
    frames: list[SolidFrame],
    preds: list[tuple[float, np.ndarray, np.ndarray | None, np.ndarray | None]],
) -> dict[str, float]:
    """Compute per-composition zero-aligned energy MAE (eV/atom), force MAE (eV/A), stress MAE
    (GPa), and charge MAE (e)."""
    by_comp: dict[tuple, list[tuple[float, float, int]]] = {}
    f_errs, s_errs, q_errs = [], [], []
    for fr, (ep, fp, vp, qp) in zip(frames, preds):
        by_comp.setdefault(fr.composition_key, []).append((ep, fr.energy, len(fr.z)))
        f_errs.append(np.abs(fp - fr.forces).reshape(-1))
        if vp is not None and fr.virial_ev is not None and fr.cell is not None:
            vol = abs(float(np.linalg.det(fr.cell)))
            # 1 eV/A^3 = 160.2176634 GPa
            s_errs.append(np.abs((vp - fr.virial_ev) / vol).reshape(-1) * 160.2176634)
        if qp is not None and fr.charges is not None:
            q_errs.append(np.abs(qp - fr.charges).reshape(-1))
    e_per_atom = []
    for rows in by_comp.values():
        diffs = np.array([ep - er for ep, er, _ in rows], dtype=np.float64)
        offset = float(np.mean(diffs))
        for (ep, er, nat) in rows:
            e_per_atom.append(abs((ep - er) - offset) / nat)
    out = {
        "energy_mae_ev_per_atom": float(np.mean(e_per_atom)) if e_per_atom else 0.0,
        "force_mae_ev_per_ang": float(np.mean(np.concatenate(f_errs))) if f_errs else 0.0,
    }
    if s_errs:
        out["stress_mae_gpa"] = float(np.mean(np.concatenate(s_errs)))
    if q_errs:
        out["charge_mae_e"] = float(np.mean(np.concatenate(q_errs)))
    return out


def fit_solid_overlay(
    frames: Sequence[SolidFrame],
    overlay_template: dict[str, Any],
    *,
    fit_electrostatics: bool = False,
    elec_fields: Sequence[str] = ("chi", "ct_c", "eta_extra", "alpha"),
    fit_morse: bool = False,
    fit_c6: bool = True,
    w_energy: float = 10.0,
    w_forces: float = 1.0,
    w_stress: float = 1.5,
    w_charges: float = 5.0,
    reg_weight: float = 1e-4,
    max_iter: int = 250,
    elec_max_iter: int = 40,
    pbc_method: str = "direct",
    verbose: bool = True,
) -> dict[str, Any]:
    """Fit a system-specific `shellff-solid-overlay-1` JSON while keeping ALL built-in molecular
    ShellFF (`2026.12.10`) parameters 100% frozen.

    Two-phase workflow:
      - Phase A (if `fit_electrostatics=True`): optimizes `solid_types` electronic params
        (`chi, ct_c, eta_extra, alpha`) directly through Rust `msp_core` against reference
        charges (and optionally forces/stress).
      - Phase B: freezes the exact Rust base ShellFF (Ewald/SPME + Thole + frozen molecular
        terms) and optimizes `pair_overrides` (Damped Buckingham + optional Morse), `three_body`
        (Stillinger-Weber), and `eam` (Finnis-Sinclair) via SciPy L-BFGS-B with exact closed-form
        per-stoichiometry energy alignment, then verifies exact Rust parity (`< 1e-10`).

    Returns a dict with keys: `overlay` (dict), `overlay_json` (str), `metrics_before`,
    `metrics_after`, `rust_parity_max_energy_err`, `rust_parity_max_force_err`, `elapsed_s`.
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

    # Ensure sensible defaults on every pair / sw3 / eam entry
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
    for tb in ov["three_body"]:
        tb.setdefault("lambda_ev", 2.0)
        tb.setdefault("cos0", -1.0 / 3.0)
        tb.setdefault("gamma1_ang", 1.2)
        tb.setdefault("gamma2_ang", tb["gamma1_ang"])
        tb.setdefault("rcut2_ang", tb["rcut1_ang"])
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

    # Baseline metrics directly from Rust
    init_res, _, _ = _eval_rust_frames(frames_list, ov, pbc_method=pbc_method)
    metrics_before = _compute_metrics(
        frames_list,
        [(r["energy"], r["forces"], r.get("virial"), r["charges"]) for r in init_res],
    )
    if verbose:
        print(f"[solid_fit] Initial (Rust): {metrics_before}", flush=True)

    # ---- Phase A (optional): Solid-type electrostatics (`chi, ct_c, eta_extra, alpha`) via Rust
    has_q_targets = any(fr.charges is not None for fr in frames_list)
    if fit_electrostatics and ov.get("solid_types"):
        st_names = sorted(ov["solid_types"].keys())
        e_keys: list[tuple[str, str, bool]] = []  # (type_name, field, is_log)
        x_e0, b_e = [], []
        for tn in st_names:
            sp = ov["solid_types"][tn]
            for fld in elec_fields:
                if fld == "chi" and "chi" in sp:
                    e_keys.append((tn, "chi", False))
                    x_e0.append(float(sp["chi"]))
                    b_e.append((-1.5, 1.5))
                elif fld == "ct_c" and sp.get("ct_class", 0) != 0 and sp.get("ct_c", 0.0) > 0:
                    e_keys.append((tn, "ct_c", True))
                    x_e0.append(math.log(max(float(sp["ct_c"]), 1e-4)))
                    b_e.append((math.log(1e-3), math.log(2.5)))
                elif fld == "eta_extra" and "eta_extra" in sp:
                    e_keys.append((tn, "eta_extra", False))
                    x_e0.append(float(sp["eta_extra"]))
                    b_e.append((-0.10, 0.80))
                elif fld == "alpha" and sp.get("alpha", 0.0) > 0:
                    e_keys.append((tn, "alpha", True))
                    x_e0.append(math.log(max(float(sp["alpha"]), 0.05)))
                    b_e.append((math.log(0.05), math.log(40.0)))

        if e_keys and has_q_targets:
            # Fit solid electrostatics directly on target atomic charges via fast Rust PBC!
            q_frames = [fr for fr in frames_list if fr.charges is not None][:24]
            x_e0_arr = np.array(x_e0, dtype=np.float64)

            def apply_elec(xe: np.ndarray) -> dict:
                o2 = _strip_short_range(ov)
                for val, (tn, fld, is_log) in zip(xe, e_keys):
                    o2["solid_types"][tn][fld] = float(math.exp(val)) if is_log else float(val)
                return o2

            def elec_loss(xe: np.ndarray) -> float:
                o2 = apply_elec(xe)
                try:
                    rs, _, _ = _eval_rust_frames(q_frames, o2, pbc_method=pbc_method)
                except Exception:
                    return 1e6
                q_mse = float(np.mean([
                    np.mean((r["charges"] - fr.charges) ** 2) for r, fr in zip(rs, q_frames)
                ]))
                reg = 1e-3 * float(np.sum((xe - x_e0_arr) ** 2))
                return w_charges * q_mse + reg

            res_e = minimize(
                elec_loss,
                x_e0_arr,
                method="L-BFGS-B",
                bounds=b_e,
                options={"maxiter": int(elec_max_iter), "eps": 1e-4},
            )
            for val, (tn, fld, is_log) in zip(res_e.x, e_keys):
                ov["solid_types"][tn][fld] = float(math.exp(val)) if is_log else float(val)
            if verbose:
                print(f"[solid_fit] Phase A (electrostatics) loss {elec_loss(x_e0_arr):.4e} -> {res_e.fun:.4e}", flush=True)

    # ---- Phase B: Freeze exact Rust base ShellFF & pre-extract neighbor geometry
    base_ov = _strip_short_range(ov)
    base_res, eff_names_list, frags_list = _eval_rust_frames(frames_list, base_ov, pbc_method=pbc_method)

    pair_specs = [(p["types"][0], p["types"][1], float(p["r_cut_ang"])) for p in ov["pair_overrides"]]
    sw3_specs = [
        (tb["center"], tb["nbr1"], tb["nbr2"], float(tb["rcut1_ang"]), float(tb["rcut2_ang"]))
        for tb in ov["three_body"]
    ]
    eam_specs = [(d["types"][0], d["types"][1], float(d["rcut_ang"])) for d in eam_dens]
    geoms = [
        _extract_frame_geometry(fr, eff, frag, pair_specs, sw3_specs, eam_specs)
        for fr, eff, frag in zip(frames_list, eff_names_list, frags_list)
    ]

    # Target residuals = Reference - Base_ShellFF
    res_e_tgt = np.array([fr.energy - br["energy"] for fr, br in zip(frames_list, base_res)], dtype=np.float64)
    res_f_tgt = [fr.forces - br["forces"] for fr, br in zip(frames_list, base_res)]
    res_v_tgt = [
        None if (fr.virial_ev is None or br.get("virial") is None) else (fr.virial_ev - br["virial"])
        for fr, br in zip(frames_list, base_res)
    ]
    n_atoms_arr = np.array([len(fr.z) for fr in frames_list], dtype=np.float64)
    weights_arr = np.array([fr.weight for fr in frames_list], dtype=np.float64)
    comp_groups: dict[tuple, list[int]] = {}
    for idx, fr in enumerate(frames_list):
        comp_groups.setdefault(fr.composition_key, []).append(idx)

    # Build flat optimization vector x with physically bounded transforms:
    #   log-positive for a_ev, rho_ang, c6_ev_a6, morse_d_ev, morse_beta, lambda_ev, c3_ev, weight
    #   linear for cos0, c1_ev, c2_ev, morse_r0_ang
    spec_vec: list[tuple[str, Any, str, bool]] = []
    x0_list: list[float] = []
    bounds: list[tuple[float, float]] = []

    for idx, p in enumerate(ov["pair_overrides"]):
        spec_vec.append(("pair", idx, "a_ev", True))
        x0_list.append(math.log(max(float(p["a_ev"]), 1.0)))
        bounds.append((math.log(1e-2), math.log(1e6)))

        spec_vec.append(("pair", idx, "rho_ang", True))
        x0_list.append(math.log(max(float(p["rho_ang"]), 0.12)))
        bounds.append((math.log(0.10), math.log(0.85)))

        if fit_c6:
            spec_vec.append(("pair", idx, "c6_ev_a6", False))
            x0_list.append(math.sqrt(max(float(p["c6_ev_a6"]), 0.0)))
            bounds.append((0.0, math.sqrt(2000.0)))

        if fit_morse or float(p.get("morse_d_ev", 0.0)) > 0.0:
            spec_vec.append(("pair", idx, "morse_d_ev", False))
            x0_list.append(math.sqrt(max(float(p["morse_d_ev"]), 0.0)))
            bounds.append((0.0, math.sqrt(15.0)))

            spec_vec.append(("pair", idx, "morse_beta_inv_ang", True))
            x0_list.append(math.log(max(float(p["morse_beta_inv_ang"]), 0.4)))
            bounds.append((math.log(0.4), math.log(6.0)))

            spec_vec.append(("pair", idx, "morse_r0_ang", False))
            x0_list.append(float(p["morse_r0_ang"]))
            bounds.append((1.0, 4.5))

    for idx, tb in enumerate(ov["three_body"]):
        spec_vec.append(("sw3", idx, "lambda_ev", False))
        x0_list.append(math.sqrt(max(float(tb["lambda_ev"]), 0.0)))
        bounds.append((0.0, math.sqrt(150.0)))

    for tn in sorted(eam_emb.keys()):
        emb = eam_emb[tn]
        spec_vec.append(("eam_emb", tn, "c1_ev", False))
        x0_list.append(float(emb["c1_ev"]))
        bounds.append((-40.0, 20.0))
        spec_vec.append(("eam_emb", tn, "c2_ev", False))
        x0_list.append(float(emb["c2_ev"]))
        bounds.append((-20.0, 20.0))
        spec_vec.append(("eam_emb", tn, "c3_ev", False))
        x0_list.append(math.sqrt(max(float(emb["c3_ev"]), 0.0)))
        bounds.append((0.0, math.sqrt(20.0)))

    for idx, d in enumerate(eam_dens):
        spec_vec.append(("eam_dens", idx, "weight", True))
        x0_list.append(math.log(max(float(d["weight"]), 1e-3)))
        bounds.append((math.log(1e-3), math.log(50.0)))

    x0 = np.array(x0_list, dtype=np.float64)

    def unpack(x: np.ndarray) -> tuple[list[dict], list[dict], dict[str, dict], list[dict]]:
        p_out = [dict(p) for p in ov["pair_overrides"]]
        tb_out = [dict(t) for t in ov["three_body"]]
        ee_out = {k: dict(v) for k, v in eam_emb.items()}
        ed_out = [dict(d) for d in eam_dens]
        for val, (kind, key, field, is_log) in zip(x, spec_vec):
            if kind == "pair":
                if is_log:
                    p_out[key][field] = float(math.exp(val))
                elif field in ("c6_ev_a6", "morse_d_ev"):
                    p_out[key][field] = float(val * val)
                else:
                    p_out[key][field] = float(val)
            elif kind == "sw3":
                tb_out[key][field] = float(val * val)
            elif kind == "eam_emb":
                ee_out[key][field] = float(val * val) if field == "c3_ev" else float(val)
            elif kind == "eam_dens":
                ed_out[key][field] = float(math.exp(val))
        return p_out, tb_out, ee_out, ed_out

    def residual_vec(x: np.ndarray) -> np.ndarray:
        p_cur, tb_cur, ee_cur, ed_cur = unpack(x)
        e_pred = np.empty(len(frames_list), dtype=np.float64)
        chunks: list[np.ndarray] = []
        w_sum = max(float(np.sum(weights_arr)), 1e-12)
        sw_f = math.sqrt(w_forces / w_sum)
        n_s = sum(1 for idx, g in enumerate(geoms) if res_v_tgt[idx] is not None and g["has_pbc"])
        sw_s = math.sqrt(w_stress / max(n_s, 1)) if n_s > 0 else 0.0

        for idx, g in enumerate(geoms):
            ep, fp, vp = _eval_overlay_frame_np(g, p_cur, tb_cur, ee_cur, ed_cur)
            e_pred[idx] = ep
            wf = math.sqrt(weights_arr[idx] / max(fp.size, 1)) * sw_f
            chunks.append(((fp - res_f_tgt[idx]).reshape(-1)) * wf)
            if res_v_tgt[idx] is not None and g["has_pbc"]:
                vol = g["volume"]
                ws = math.sqrt(weights_arr[idx] / 9.0) * sw_s * 10.0
                chunks.append((((vp - res_v_tgt[idx]) / vol).reshape(-1)) * ws)

        # Exact closed-form per-composition energy offset
        sw_e = math.sqrt(w_energy / w_sum)
        for idxs in comp_groups.values():
            idx_a = np.array(idxs, dtype=np.int64)
            diff = e_pred[idx_a] - res_e_tgt[idx_a]
            w_g = weights_arr[idx_a] / (n_atoms_arr[idx_a] ** 2)
            offset = float(np.sum(w_g * diff) / max(float(np.sum(w_g)), 1e-12))
            err_pa = (diff - offset) / n_atoms_arr[idx_a]
            chunks.append(err_pa * np.sqrt(weights_arr[idx_a]) * sw_e)

        if reg_weight > 0.0:
            chunks.append((x - x0) * math.sqrt(reg_weight))
        return np.concatenate(chunks)

    if len(x0) > 0:
        r0 = residual_vec(x0)
        l0 = float(np.dot(r0, r0))
        lo_arr = np.array([b[0] for b in bounds], dtype=np.float64)
        hi_arr = np.array([b[1] for b in bounds], dtype=np.float64)
        x0_clipped = np.clip(x0, lo_arr, hi_arr)
        res = least_squares(
            residual_vec,
            x0_clipped,
            bounds=(lo_arr, hi_arr),
            method="trf",
            ftol=1e-12,
            xtol=1e-10,
            gtol=1e-10,
            max_nfev=int(max_iter),
        )
        p_opt, tb_opt, ee_opt, ed_opt = unpack(res.x)
        ov["pair_overrides"] = p_opt
        ov["three_body"] = tb_opt
        if eam_emb or eam_dens:
            ov["eam"] = {"embeddings": ee_opt, "densities": ed_opt}
        if verbose:
            print(
                f"[solid_fit] Phase B (short-range TRF Gauss-Newton) loss {l0:.4e} -> {2.0 * res.cost:.4e} "
                f"({res.nfev} evals, {res.message})",
                flush=True,
            )

    # ---- Phase C: Exact Rust parity verification on ALL frames!
    final_res, _, _ = _eval_rust_frames(frames_list, ov, pbc_method=pbc_method)
    p_fin, tb_fin, ee_fin, ed_fin = (
        ov["pair_overrides"],
        ov["three_body"],
        (ov.get("eam") or {}).get("embeddings", {}),
        (ov.get("eam") or {}).get("densities", []),
    )
    max_e_parity = 0.0
    max_f_parity = 0.0
    for idx, (g, br, fr_rust) in enumerate(zip(geoms, base_res, final_res)):
        ep_ov, fp_ov, _ = _eval_overlay_frame_np(g, p_fin, tb_fin, ee_fin, ed_fin)
        max_e_parity = max(max_e_parity, abs((br["energy"] + ep_ov) - fr_rust["energy"]))
        max_f_parity = max(max_f_parity, float(np.max(np.abs((br["forces"] + fp_ov) - fr_rust["forces"]))))

    metrics_after = _compute_metrics(
        frames_list,
        [(r["energy"], r["forces"], r.get("virial"), r["charges"]) for r in final_res],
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
