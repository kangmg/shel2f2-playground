"""Engine-agnostic harmonic IR spectrum by finite differences.

Hessian: central differences of the forces, H[:, k] = -(F(x + h e_k) - F(x - h e_k)) / 2h.
Dipole derivatives: central differences of the engine's total dipole (e*A).
Translations and rotations are removed exactly by working in the orthonormal complement of
the (mass-weighted) translation/rotation space, which gives 3N-6 modes (3N-5 when linear).
Intensities are |d mu / d Q|^2 with Q the mass-weighted normal coordinate, reported in km/mol
and normalised so that the strongest real mode is 1.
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


def finite_difference(compute: Callable[[np.ndarray], dict], pos: np.ndarray, step: float = 0.01,
                      progress: Callable[[int, int], None] | None = None,
                      cancelled: Callable[[], bool] | None = None) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Return (hessian (3N,3N) eV/A^2, dipole derivative (3,3N) e or None, reference result)."""
    pos = np.asarray(pos, dtype=np.float64)
    n3 = pos.size
    ref = compute(pos.copy())
    hess = np.zeros((n3, n3))
    dmu = np.zeros((3, n3))
    has_dip = ref.get("dipole") is not None
    total = 2 * n3
    done = 0
    for k in range(n3):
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
        fp = np.asarray(res[0]["forces"], dtype=np.float64).ravel()
        fm = np.asarray(res[1]["forces"], dtype=np.float64).ravel()
        hess[:, k] = -(fp - fm) / (2.0 * step)
        if has_dip and res[0].get("dipole") is not None and res[1].get("dipole") is not None:
            dmu[:, k] = (np.asarray(res[0]["dipole"]) - np.asarray(res[1]["dipole"])) / (2.0 * step)
        else:
            has_dip = False
    hess = 0.5 * (hess + hess.T)
    return hess, (dmu if has_dip else None), ref


def normal_modes(hess: np.ndarray, z, pos: np.ndarray, dmu: np.ndarray | None = None) -> dict:
    """Frequencies (cm^-1, imaginary as negative), Cartesian mode vectors and IR intensities."""
    pos = np.asarray(pos, dtype=np.float64)
    m = chem.masses(z)
    m3 = np.repeat(m, 3)
    inv_sm = 1.0 / np.sqrt(m3)
    hmw = hess * inv_sm[:, None] * inv_sm[None, :]
    d = internal_basis(pos, m)
    h_int = d.T @ hmw @ d
    h_int = 0.5 * (h_int + h_int.T)
    lam, u = np.linalg.eigh(h_int)
    lmw = d @ u                                     # mass-weighted normal modes (3N, nmode), orthonormal
    freqs = np.sign(lam) * np.sqrt(np.abs(lam)) * EV_A2_AMU_TO_CM1
    cart = lmw * inv_sm[:, None]                    # dx/dQ, A per (amu^1/2 A)
    out = {"frequencies": freqs, "eigenvalues": lam, "modes_mw": lmw, "linear": d.shape[1] == 3 * len(pos) - 5}
    disp = cart.T.reshape(-1, len(pos), 3)
    norms = np.linalg.norm(disp.reshape(len(disp), -1), axis=1)
    out["displacements"] = disp / np.where(norms > 0, norms, 1.0)[:, None, None]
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
                progress=None, cancelled=None, x_max: float | None = None) -> dict:
    """Full pipeline; returns a JSON-ready dict."""
    pos = np.asarray(pos, dtype=np.float64)
    hess, dmu, ref = finite_difference(compute, pos, step=step, progress=progress, cancelled=cancelled)
    nm = normal_modes(hess, z, pos, dmu)
    freqs = nm["frequencies"]
    out = {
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
