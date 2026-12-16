"""Engine-agnostic harmonic IR spectrum by finite differences.

Hessian: central differences of the forces, H[:, k] = -(F(x + h e_k) - F(x - h e_k)) / 2h.
Dipole derivatives: central differences of the engine's total dipole (e*A).
Translations and rotations are removed exactly by working in the orthonormal complement of
the (mass-weighted) translation/rotation space, which gives 3N-6 modes (3N-5 when linear).
Intensities are |d mu / d Q|^2 with Q the mass-weighted normal coordinate, reported in km/mol
and normalised so that the strongest real mode is 1.

Partial Hessian (PHVA, ``active`` atom indices): only the active atoms are displaced; the other
atoms stay fixed, so the mass-weighted active block is diagonalised as is (3k modes, no
translation/rotation projection) and the fixed atoms get zero displacement in every mode.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from . import chem

# 1 eV / (A^2 amu) as an angular frequency squared -> wavenumber (cm^-1)
_EV = 1.602176634e-19
_AMU = 1.66053906660e-27
_C_CM = 2.99792458e10
EV_A2_AMU_TO_CM1 = math.sqrt(_EV / (1e-20 * _AMU)) / (2.0 * math.pi * _C_CM)  # ~521.47
# (e*A/A)^2/amu = e^2/amu -> km/mol: (4.80320471 D)^2 * 42.2561 km/mol per (D/A)^2/amu
E2_AMU_TO_KM_MOL = 4.80320471 ** 2 * 42.2561


def tr_vectors(pos: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Orthonormal mass-weighted translation/rotation vectors, shape (3N, k), k = 5 or 6 (3 for 1 atom)."""
    n = len(pos)
    sm = np.sqrt(m)
    com = (m[:, None] * pos).sum(0) / m.sum()
    r = pos - com
    vecs = []
    for a in range(3):
        v = np.zeros((n, 3))
        v[:, a] = sm
        vecs.append(v.ravel())
    for a in range(3):
        axis = np.zeros(3)
        axis[a] = 1.0
        v = np.cross(axis, r) * sm[:, None]
        vecs.append(v.ravel())
    b = np.array(vecs).T  # (3N, 6)
    u, s, _ = np.linalg.svd(b, full_matrices=False)
    keep = s > 1e-6 * max(s.max(), 1.0)
    return u[:, keep]


def is_linear(pos: np.ndarray, m: np.ndarray) -> bool:
    return len(pos) > 1 and tr_vectors(pos, m).shape[1] == 5


def internal_basis(pos: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Orthonormal basis (3N, 3N-k) of the mass-weighted space orthogonal to translations/rotations."""
    t = tr_vectors(pos, m)
    n3 = 3 * len(pos)
    p = np.eye(n3) - t @ t.T
    w, v = np.linalg.eigh(p)
    return v[:, w > 0.5]


def active_coords(active, n_atoms: int) -> np.ndarray:
    """Cartesian coordinate indices (3k,) of the active atoms; all 3N when ``active`` is None."""
    if active is None:
        return np.arange(3 * n_atoms)
    a = np.asarray(active, dtype=np.int64)
    return (3 * a[:, None] + np.arange(3)[None, :]).ravel()


def finite_difference(compute: Callable[[np.ndarray], dict], pos: np.ndarray, step: float = 0.01,
                      progress: Callable[[int, int], None] | None = None,
                      cancelled: Callable[[], bool] | None = None,
                      active=None) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Return (hessian eV/A^2, dipole derivative e or None, reference result).

    Full: (3N, 3N) and (3, 3N). With ``active`` atom indices: the (3k, 3k) block of the active
    coordinates and (3, 3k); only those coordinates are displaced (6k force calls).
    """
    pos = np.asarray(pos, dtype=np.float64)
    coords = active_coords(active, len(pos))
    n3 = len(coords)
    ref = compute(pos.copy())
    hess = np.zeros((n3, n3))
    dmu = np.zeros((3, n3))
    has_dip = ref.get("dipole") is not None
    total = 2 * n3
    done = 0
    for col, k in enumerate(coords):
        res = []
        for sgn in (1.0, -1.0):
            if cancelled is not None and cancelled():
                raise RuntimeError("cancelled")
            x = pos.copy().ravel()
            x[k] += sgn * step
            r = compute(x.reshape(-1, 3))
            res.append(r)
            done += 1
            if progress is not None:
                progress(done, total)
        fp = np.asarray(res[0]["forces"], dtype=np.float64).ravel()[coords]
        fm = np.asarray(res[1]["forces"], dtype=np.float64).ravel()[coords]
        hess[:, col] = -(fp - fm) / (2.0 * step)
        if has_dip and res[0].get("dipole") is not None and res[1].get("dipole") is not None:
            dmu[:, col] = (np.asarray(res[0]["dipole"]) - np.asarray(res[1]["dipole"])) / (2.0 * step)
        else:
            has_dip = False
    hess = 0.5 * (hess + hess.T)
    return hess, (dmu if has_dip else None), ref


def cartesian_modes(modes_mw: np.ndarray, masses, active=None, n_atoms: int | None = None,
                    norm: str = "unit") -> np.ndarray:
    """Mass-weighted eigenvectors (3k, nmode) -> Cartesian displacements (nmode, N, 3).

    Each atom's block is divided by sqrt(m_i); fixed (inactive) atoms get zero. ``norm``: "unit"
    (each mode has unit Cartesian norm) or "max" (largest atomic displacement = 1, the convention
    aseview's ``amplitude`` setting expects: amplitude = largest atom displacement in A).
    """
    m = np.asarray(masses, dtype=np.float64)
    n = len(m) if n_atoms is None else int(n_atoms)
    coords = active_coords(active, n)
    m3 = np.repeat(m, 3)[coords]
    cart = np.zeros((modes_mw.shape[1], 3 * n))
    cart[:, coords] = (modes_mw / np.sqrt(m3)[:, None]).T
    disp = cart.reshape(-1, n, 3)
    if norm == "unit":
        s = np.linalg.norm(disp.reshape(len(disp), -1), axis=1)
    elif norm == "max":
        s = np.linalg.norm(disp, axis=2).max(axis=1) if n else np.zeros(len(disp))
    else:
        raise ValueError(f"norm must be 'unit' or 'max', got {norm!r}")
    return disp / np.where(s > 0, s, 1.0)[:, None, None]


def normal_modes(hess: np.ndarray, z, pos: np.ndarray, dmu: np.ndarray | None = None, active=None) -> dict:
    """Frequencies (cm^-1, imaginary as negative), Cartesian mode vectors and IR intensities.

    With ``active`` (partial Hessian) ``hess``/``dmu`` are the active blocks; no T/R projection.
    """
    pos = np.asarray(pos, dtype=np.float64)
    m = chem.masses(z)
    coords = active_coords(active, len(pos))
    m3 = np.repeat(m, 3)[coords]
    inv_sm = 1.0 / np.sqrt(m3)
    hmw = hess * inv_sm[:, None] * inv_sm[None, :]
    hmw = 0.5 * (hmw + hmw.T)
    if active is None:
        d = internal_basis(pos, m)
        linear = d.shape[1] == 3 * len(pos) - 5
    else:
        d = np.eye(len(coords))
        linear = False
    h_int = d.T @ hmw @ d
    h_int = 0.5 * (h_int + h_int.T)
    lam, u = np.linalg.eigh(h_int)
    lmw = d @ u                                     # mass-weighted normal modes (3k, nmode), orthonormal
    freqs = np.sign(lam) * np.sqrt(np.abs(lam)) * EV_A2_AMU_TO_CM1
    cart = lmw * inv_sm[:, None]                    # dx/dQ, A per (amu^1/2 A), active coordinates
    out = {"frequencies": freqs, "eigenvalues": lam, "modes_mw": lmw, "linear": linear}
    norms = np.linalg.norm(cart, axis=0)
    out["displacements"] = cartesian_modes(lmw, m, active=active, n_atoms=len(pos), norm="unit")
    out["reduced_masses"] = 1.0 / np.where(norms > 0, norms ** 2, np.inf)
    if dmu is not None:
        dmu_dq = dmu @ cart                         # (3, nmode), e / amu^1/2
        raw = (dmu_dq ** 2).sum(0)                  # e^2 / amu
        out["dmu_dq"] = dmu_dq.T
        out["intensity_km_mol"] = raw * E2_AMU_TO_KM_MOL
        out["intensity"] = normalise(raw, freqs)
    return out


def normalise(values: np.ndarray, freqs: np.ndarray | None = None) -> np.ndarray:
    """Scale so the strongest real (positive-frequency) mode is 1; all-zero stays zero."""
    v = np.asarray(values, dtype=np.float64)
    mask = np.ones_like(v, dtype=bool) if freqs is None else (np.asarray(freqs) > 0)
    top = v[mask].max() if mask.any() else 0.0
    return v / top if top > 0 else np.zeros_like(v)


def lorentzian_spectrum(freqs, intensities, fwhm: float = 10.0, x_min: float | None = None,
                        x_max: float | None = None, step: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Sum of unit-height Lorentzians scaled by intensity, normalised to max 1 on the grid."""
    f = np.asarray(freqs, dtype=np.float64)
    i = np.asarray(intensities, dtype=np.float64)
    keep = f > 0
    f, i = f[keep], i[keep]
    lo = 0.0 if x_min is None else float(x_min)
    hi = (max(4000.0, float(f.max()) + 200.0) if len(f) else 4000.0) if x_max is None else float(x_max)
    x = np.arange(lo, hi + 0.5 * step, step)
    hw = 0.5 * float(fwhm)
    y = np.zeros_like(x)
    for fk, ik in zip(f, i):
        if ik > 0:
            y += ik * hw * hw / ((x - fk) ** 2 + hw * hw)
    top = y.max() if len(y) else 0.0
    return x, (y / top if top > 0 else y)


def ir_spectrum(compute: Callable[[np.ndarray], dict], z, pos, step: float = 0.01, fwhm: float = 10.0,
                progress=None, cancelled=None, x_max: float | None = None, active=None) -> dict:
    """Full pipeline; returns a JSON-ready dict. ``active``: atom indices for a partial Hessian."""
    pos = np.asarray(pos, dtype=np.float64)
    if active is not None:
        active = np.unique(np.asarray(active, dtype=np.int64))
        if len(active) == len(pos):
            active = None
    hess, dmu, ref = finite_difference(compute, pos, step=step, progress=progress, cancelled=cancelled,
                                       active=active)
    nm = normal_modes(hess, z, pos, dmu, active=active)
    freqs = nm["frequencies"]
    out = {
        "hessian": "full" if active is None else "partial",
        "active_atoms": None if active is None else active.tolist(),
        "n_force_calls": 2 * len(active_coords(active, len(pos))),
        "n_atoms": len(pos),
        "linear": bool(nm["linear"]),
        "n_modes": int(len(freqs)),
        "step": step,
        "fwhm": fwhm,
        "frequencies": freqs.tolist(),
        "n_imaginary": int((freqs < 0).sum()),
        "reduced_masses": nm["reduced_masses"].tolist(),
        "displacements": np.round(nm["displacements"], 5).tolist(),
        "energy": float(ref["energy"]),
        "has_intensities": dmu is not None,
    }
    if dmu is not None:
        out["intensity"] = nm["intensity"].tolist()
        out["intensity_km_mol"] = nm["intensity_km_mol"].tolist()
        x, y = lorentzian_spectrum(freqs, nm["intensity"], fwhm=fwhm, x_max=x_max)
        out["spectrum"] = {"x": x.tolist(), "y": np.round(y, 6).tolist()}
    return out
