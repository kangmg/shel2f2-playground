"""Small L-BFGS geometry optimiser for engines without a native one (Mena, OrbMol, toy)."""
from __future__ import annotations

from typing import Callable

import numpy as np


def lbfgs(compute: Callable[[np.ndarray], dict], pos, fmax: float = 0.02, max_steps: int = 500,
          memory: int = 20, maxstep: float = 0.2, callback=None) -> dict:
    """Minimise E(pos). callback(step, energy, fmax, pos) -> False stops. Returns dict like msp_core.optimize."""
    x = np.asarray(pos, dtype=np.float64).copy()
    shape = x.shape
    r = compute(x)
    e, g = r["energy"], -np.asarray(r["forces"], dtype=np.float64).ravel()
    s_hist, y_hist = [], []
    h0 = 1.0 / 70.0  # initial inverse curvature, A^2/eV
    step = 0
    fm = float(np.linalg.norm(g.reshape(-1, 3), axis=1).max())
    if callback is not None and callback(0, e, fm, x.copy()) is False:
        return {"pos": x, "energy": e, "steps": 0, "converged": fm < fmax, "fmax": fm}
    while fm >= fmax and step < max_steps:
        q = g.copy()
        alphas = []
        for s, y in reversed(list(zip(s_hist, y_hist))):
            rho = 1.0 / (y @ s)
            a = rho * (s @ q)
            alphas.append((a, rho, s, y))
            q -= a * y
        gamma = (s_hist[-1] @ y_hist[-1]) / (y_hist[-1] @ y_hist[-1]) if s_hist else h0
        z = gamma * q
        for a, rho, s, y in reversed(alphas):
            b = rho * (y @ z)
            z += s * (a - b)
        d = -z
        if d @ g >= 0:  # not a descent direction: reset to steepest descent
            s_hist, y_hist = [], []
            d = -h0 * g
        longest = np.linalg.norm(d.reshape(-1, 3), axis=1).max()
        if longest > maxstep:
            d *= maxstep / longest
        for _ in range(8):  # backtrack on energy increase
            x_new = x.ravel() + d
            r_new = compute(x_new.reshape(shape))
            if r_new["energy"] <= e + 1e-6 or np.linalg.norm(d) < 1e-4:
                break
            d *= 0.5
            s_hist, y_hist = [], []
        g_new = -np.asarray(r_new["forces"], dtype=np.float64).ravel()
        s, y = x_new - x.ravel(), g_new - g
        if s @ y > 1e-10:
            s_hist.append(s)
            y_hist.append(y)
            if len(s_hist) > memory:
                s_hist.pop(0)
                y_hist.pop(0)
        x, e, g = x_new.reshape(shape), r_new["energy"], g_new
        step += 1
        fm = float(np.linalg.norm(g.reshape(-1, 3), axis=1).max())
        if callback is not None and callback(step, e, fm, x.copy()) is False:
            break
    return {"pos": x, "energy": float(e), "steps": step, "converged": fm < fmax, "fmax": fm}
