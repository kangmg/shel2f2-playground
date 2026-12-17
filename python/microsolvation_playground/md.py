"""Engine-agnostic NVE / Langevin Molecular Dynamics and Dipole-Autocorrelation (DACF) IR spectra.

Units:
- Positions in Angstrom (``A``), time step ``dt_fs`` in femtoseconds (``fs``)
- Energies in ``eV``, forces in ``eV / A``, atomic masses in ``amu``
- Total dipole moments in ``e * A`` (from ``ShellffEngine.compute(pos)["dipole"]``, including both
   geometry-dependent SSQE split charges + charge-flux and Thole-damped induced dipoles).
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from . import chem

_EV = 1.602176634e-19
_AMU = 1.66053906660e-27
_C_CM_S = 2.99792458e10
# 1 amu * (A / fs)^2 in eV  (~103.64269656 eV)
AMU_A2_FS2_TO_EV = (_AMU * 1.0e10) / _EV
KB_EV_K = 8.617333262e-5


def _remove_com_motion(pos: np.ndarray, vel: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Project out net center-of-mass linear and angular momentum."""
    v = vel.copy()
    m_tot = float(masses.sum())
    if m_tot <= 0.0:
        return v
    v_com = (masses[:, None] * v).sum(axis=0) / m_tot
    v -= v_com
    if len(pos) < 2:
        return v
    r_com = (masses[:, None] * pos).sum(axis=0) / m_tot
    rel = pos - r_com
    ang_mom = np.sum(masses[:, None] * np.cross(rel, v), axis=0)
    r2 = np.sum(rel * rel, axis=1)
    inertia = np.sum(masses[:, None, None] * (r2[:, None, None] * np.eye(3)[None, :, :] - rel[:, :, None] * rel[:, None, :]), axis=0)
    omega, *_ = np.linalg.lstsq(inertia, ang_mom, rcond=1.0e-10)
    v -= np.cross(omega[None, :], rel)
    return v


def maxwell_boltzmann_velocities(z, pos: np.ndarray, temp_k: float = 300.0, seed: int = 0) -> np.ndarray:
    """Initial velocities (``A / fs``) drawn from Maxwell-Boltzmann at ``temp_k`` with zero COM motion."""
    masses = chem.masses(z)
    n = len(masses)
    if temp_k <= 0.0:
        return np.zeros((n, 3), dtype=np.float64)
    rng = np.random.default_rng(seed)
    sigma = np.sqrt(KB_EV_K * float(temp_k) / (AMU_A2_FS2_TO_EV * masses))
    vel = rng.normal(0.0, 1.0, size=(n, 3)) * sigma[:, None]
    vel = _remove_com_motion(np.asarray(pos, dtype=np.float64), vel, masses)
    # Rescale exact kinetic temperature after COM removal
    dof = max(3 * n - 6, 1) if n >= 3 else max(3 * n - 3, 1)
    ekin = 0.5 * AMU_A2_FS2_TO_EV * float(np.sum(masses[:, None] * vel * vel))
    if ekin > 1.0e-15:
        target_ekin = 0.5 * dof * KB_EV_K * float(temp_k)
        vel *= math.sqrt(target_ekin / ekin)
    return vel


def nve_velocity_verlet(
    compute: Callable[[np.ndarray], dict],
    z,
    pos0: np.ndarray,
    dt_fs: float = 0.5,
    steps: int = 1000,
    temp_k: float = 300.0,
    vel0: np.ndarray | None = None,
    seed: int = 0,
    save_coords_every: int = 0,
) -> dict:
    """Symplectic Velocity-Verlet NVE trajectory recording energies, temperatures, and dipoles."""
    pos = np.asarray(pos0, dtype=np.float64).reshape(-1, 3).copy()
    masses = chem.masses(z)
    n = len(masses)
    dof = max(3 * n - 6, 1) if n >= 3 else max(3 * n - 3, 1)
    inv_m = 1.0 / (AMU_A2_FS2_TO_EV * masses)[:, None]

    vel = maxwell_boltzmann_velocities(z, pos, temp_k=temp_k, seed=seed) if vel0 is None else np.asarray(vel0, dtype=np.float64).copy()
    r = compute(pos)
    epot_0 = float(r["energy"])
    forces = np.asarray(r["forces"], dtype=np.float64)
    dip0 = np.asarray(r["dipole"], dtype=np.float64) if r.get("dipole") is not None else np.zeros(3)

    epot = np.empty(steps + 1, dtype=np.float64)
    ekin = np.empty(steps + 1, dtype=np.float64)
    etot = np.empty(steps + 1, dtype=np.float64)
    temps = np.empty(steps + 1, dtype=np.float64)
    dipoles = np.empty((steps + 1, 3), dtype=np.float64)
    frames = []

    ek0 = 0.5 * AMU_A2_FS2_TO_EV * float(np.sum(masses[:, None] * vel * vel))
    epot[0], ekin[0], etot[0] = epot_0, ek0, epot_0 + ek0
    temps[0] = 2.0 * ek0 / (dof * KB_EV_K)
    dipoles[0] = dip0
    if save_coords_every > 0:
        frames.append(pos.copy())

    dt = float(dt_fs)
    half_dt = 0.5 * dt
    for s in range(1, steps + 1):
        vel += half_dt * forces * inv_m
        pos += dt * vel
        r = compute(pos)
        forces = np.asarray(r["forces"], dtype=np.float64)
        vel += half_dt * forces * inv_m

        ep = float(r["energy"])
        ek = 0.5 * AMU_A2_FS2_TO_EV * float(np.sum(masses[:, None] * vel * vel))
        epot[s], ekin[s], etot[s] = ep, ek, ep + ek
        temps[s] = 2.0 * ek / (dof * KB_EV_K)
        dipoles[s] = np.asarray(r["dipole"], dtype=np.float64) if r.get("dipole") is not None else np.zeros(3)
        if save_coords_every > 0 and (s % save_coords_every == 0):
            frames.append(pos.copy())

    return {
        "dt_fs": dt,
        "steps": steps,
        "pos_final": pos,
        "vel_final": vel,
        "epot": epot,
        "ekin": ekin,
        "etot": etot,
        "temperature_K": temps,
        "dipoles": dipoles,
        "frames": frames,
    }


def langevin_md(
    compute: Callable[[np.ndarray], dict],
    z,
    pos0: np.ndarray,
    dt_fs: float = 0.5,
    steps: int = 1000,
    temp_k: float = 300.0,
    friction_per_fs: float = 0.002,
    seed: int = 0,
) -> dict:
    """BAOAB Langevin NVT molecular dynamics recording energies, temperatures, and dipoles."""
    pos = np.asarray(pos0, dtype=np.float64).reshape(-1, 3).copy()
    masses = chem.masses(z)
    n = len(masses)
    dof = max(3 * n - 6, 1) if n >= 3 else max(3 * n - 3, 1)
    inv_m = 1.0 / (AMU_A2_FS2_TO_EV * masses)[:, None]
    rng = np.random.default_rng(seed)

    vel = maxwell_boltzmann_velocities(z, pos, temp_k=temp_k, seed=seed)
    r = compute(pos)
    forces = np.asarray(r["forces"], dtype=np.float64)

    dt = float(dt_fs)
    half_dt = 0.5 * dt
    c1 = math.exp(-float(friction_per_fs) * dt)
    c2_scale = np.sqrt(max(0.0, 1.0 - c1 * c1) * KB_EV_K * float(temp_k) / (AMU_A2_FS2_TO_EV * masses))[:, None]

    epot = np.empty(steps + 1, dtype=np.float64)
    ekin = np.empty(steps + 1, dtype=np.float64)
    temps = np.empty(steps + 1, dtype=np.float64)
    dipoles = np.empty((steps + 1, 3), dtype=np.float64)

    ek0 = 0.5 * AMU_A2_FS2_TO_EV * float(np.sum(masses[:, None] * vel * vel))
    epot[0], ekin[0], temps[0] = float(r["energy"]), ek0, 2.0 * ek0 / (dof * KB_EV_K)
    dipoles[0] = np.asarray(r["dipole"], dtype=np.float64) if r.get("dipole") is not None else np.zeros(3)

    for s in range(1, steps + 1):
        # B - A - O - A - B splitting
        vel += half_dt * forces * inv_m
        pos += half_dt * vel
        vel = c1 * vel + c2_scale * rng.normal(0.0, 1.0, size=(n, 3))
        pos += half_dt * vel
        r = compute(pos)
        forces = np.asarray(r["forces"], dtype=np.float64)
        vel += half_dt * forces * inv_m

        ek = 0.5 * AMU_A2_FS2_TO_EV * float(np.sum(masses[:, None] * vel * vel))
        epot[s], ekin[s], temps[s] = float(r["energy"]), ek, 2.0 * ek / (dof * KB_EV_K)
        dipoles[s] = np.asarray(r["dipole"], dtype=np.float64) if r.get("dipole") is not None else np.zeros(3)

    return {
        "dt_fs": dt,
        "steps": steps,
        "pos_final": pos,
        "vel_final": vel,
        "epot": epot,
        "ekin": ekin,
        "temperature_K": temps,
        "dipoles": dipoles,
    }


def dacf_ir_spectrum(
    dipoles: np.ndarray,
    dt_fs: float = 0.5,
    max_cm1: float = 4200.0,
    pad_factor: int = 4,
    smooth_cm1: float = 12.0,
    temp_k: float = 300.0,
) -> dict:
    """Dynamic IR absorption spectrum ``I(omega) ~ |FFT[d(mu)/dt]|^2`` from an MD dipole trajectory
    (Wiener-Khinchin dipole-velocity power spectral density with Hann apodisation, incorporating the
    Ramirez et al. 2004 harmonic quantum correction factor ``beta * hbar * omega / (1 - exp(-beta * hbar * omega))``
    by taking the classical dipole-time-derivative spectrum directly)."""
    mu = np.asarray(dipoles, dtype=np.float64).reshape(-1, 3)
    if len(mu) < 8:
        raise ValueError("dipole trajectory needs at least 8 steps for DACF IR")
    dmu_dt = np.gradient(mu, float(dt_fs), axis=0)
    dmu_dt -= dmu_dt.mean(axis=0, keepdims=True)

    n_t = len(dmu_dt)
    win = np.hanning(n_t)[:, None]
    sig = dmu_dt * win
    n_fft = int(2 ** math.ceil(math.log2(max(n_t * max(pad_factor, 1), 64))))
    spec_f = np.fft.rfft(sig, n=n_fft, axis=0)
    psd = np.sum(np.abs(spec_f) ** 2, axis=1) / max(float(np.sum(win ** 2)), 1.0e-12)

    freqs_hz = np.fft.rfftfreq(n_fft, d=float(dt_fs) * 1.0e-15)
    freq_cm1 = freqs_hz / _C_CM_S
    mask = (freq_cm1 >= 0.0) & (freq_cm1 <= float(max_cm1))
    x = freq_cm1[mask]
    y = psd[mask]

    if smooth_cm1 > 0.0 and len(x) > 5:
        df = float(x[1] - x[0])
        sigma_pts = max(float(smooth_cm1) / (2.355 * max(df, 1.0e-6)), 0.5)
        rad = min(int(math.ceil(4.0 * sigma_pts)), len(y) // 2)
        if rad >= 1:
            grid = np.arange(-rad, rad + 1, dtype=np.float64)
            kern = np.exp(-0.5 * (grid / sigma_pts) ** 2)
            kern /= kern.sum()
            y = np.convolve(y, kern, mode="same")

    top = float(y.max()) if len(y) else 0.0
    y_norm = y / top if top > 0.0 else y
    return {
        "freq_cm1": x,
        "intensity_raw": y,
        "intensity_norm": y_norm,
        "temp_k": float(temp_k),
        "quantum_correction": "harmonic_dipole_velocity_Ramirez2004",
    }
