"""ASE-style L-BFGS with Moré-Thuente Strong Wolfe line search (`LBFGSLineSearch`) for engines
without a native optimizer (Mena, OrbMol, toy). Mirrors `crates/msp-core/src/optimize.rs`."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np


def _max_atom_norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v.reshape(-1, 3), axis=1).max()) if v.size else 0.0


def _wolfe_line_search(
    compute: Callable[[np.ndarray], dict],
    x: np.ndarray,
    shape: tuple[int, ...],
    finit: float,
    g0: np.ndarray,
    pk: np.ndarray,
    maxstep: float,
    c1: float,
    c2: float,
    alpha: float,
    max_ls_evals: int = 25,
) -> tuple[np.ndarray, float, np.ndarray, bool]:
    """Pure-NumPy port of ASE's Moré-Thuente Strong Wolfe line search (`ase.utils.linesearch`)."""
    xtrapl, xtrapu = 1.1, 4.0
    stpmin, stpmax, xtol = 1.0e-8, 50.0, 1.0e-14
    ginit = float(g0 @ pk)
    p_norm_max = _max_atom_norm(pk)

    def determine_step(old_stp: float, raw_stp: float) -> float:
        dr = raw_stp - old_stp
        max_disp = p_norm_max * abs(dr)
        if max_disp >= maxstep and max_disp > 0.0:
            dr *= maxstep / max_disp
        return old_stp + dr

    def backtrack(d_in: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, bool]:
        d = d_in.copy()
        longest = _max_atom_norm(d)
        if longest > maxstep and longest > 0.0:
            d *= maxstep / longest
        for _ in range(10):
            x_new = x + d
            r_new = compute(x_new.reshape(shape))
            e_new = float(r_new["energy"])
            if math.isfinite(e_new) and (e_new <= finit + 1.0e-6 or float(np.linalg.norm(d)) < 1.0e-4):
                g_new = -np.asarray(r_new["forces"], dtype=np.float64).ravel()
                return x_new, e_new, g_new, True
            d *= 0.5
        g_new = -np.asarray(r_new["forces"], dtype=np.float64).ravel()
        return x_new, float(r_new["energy"]), g_new, True

    if not math.isfinite(ginit) or ginit >= 0.0:
        return backtrack(-g0 / alpha)

    gtest = c1 * ginit
    bracket = False
    stx, fx, gx = 0.0, finit, ginit
    sty, fy, gy = 0.0, finit, ginit
    stmin, stmax = 0.0, 1.0 + xtrapu
    width = stpmax - stpmin
    width1 = width / 0.5
    old_stp = 0.0
    stp = max(stpmin, min(stpmax, determine_step(0.0, 1.0)))
    best_x: tuple[np.ndarray, float, np.ndarray] | None = None

    for _ in range(max_ls_evals):
        trial = x + stp * pk
        r = compute(trial.reshape(shape))
        fp = float(r["energy"])
        if not math.isfinite(fp):
            if best_x is not None:
                return best_x[0], best_x[1], best_x[2], False
            return backtrack(pk)
        g_trial = -np.asarray(r["forces"], dtype=np.float64).ravel()
        gp = float(g_trial @ pk)
        old_stp = stp

        ftest = finit + stp * gtest
        if fp <= ftest and abs(gp) <= c2 * (-ginit):
            return trial, fp, g_trial, False

        warn = (
            (bracket and (stp <= stmin or stp >= stmax))
            or (bracket and (stmax - stmin) <= xtol * stmax)
            or (stp >= stpmax and fp <= ftest and gp <= gtest)
            or (stp <= stpmin and (fp > ftest or gp >= gtest))
        )
        if warn:
            if fp <= finit and (best_x is None or fp <= fx):
                return trial, fp, g_trial, False
            if best_x is not None:
                return best_x[0], best_x[1], best_x[2], False
            break

        sign = gp * (gx / abs(gx)) if abs(gx) > 0.0 else 0.0
        if fp > fx:
            bracket = True
            denom_d = math.copysign(max(abs(stp - stx), 1.0e-30), stp - stx)
            theta = 3.0 * (fx - fp) / denom_d + gx + gp
            s = max(abs(theta), abs(gx), abs(gp), 1.0e-30)
            gamma = s * math.sqrt(max(0.0, (theta / s) ** 2 - (gx / s) * (gp / s)))
            if stp < stx:
                gamma = -gamma
            p = (gamma - gx) + theta
            q = ((gamma - gx) + gamma) + gp
            stpc = stx + (p / q) * (stp - stx) if abs(q) > 1.0e-30 else 0.5 * (stx + stp)
            dq = (fx - fp) / denom_d + gx
            stpq = stx + ((gx / dq) * 0.5) * (stp - stx) if abs(dq) > 1.0e-30 else 0.5 * (stx + stp)
            stpf = stpc if abs(stpc - stx) < abs(stpq - stx) else stpc + 0.5 * (stpq - stpc)
        elif sign < 0.0:
            bracket = True
            denom_d = math.copysign(max(abs(stp - stx), 1.0e-30), stp - stx)
            theta = 3.0 * (fx - fp) / denom_d + gx + gp
            s = max(abs(theta), abs(gx), abs(gp), 1.0e-30)
            gamma = s * math.sqrt(max(0.0, (theta / s) ** 2 - (gx / s) * (gp / s)))
            if stp > stx:
                gamma = -gamma
            p = (gamma - gp) + theta
            q = ((gamma - gp) + gamma) + gx
            stpc = stp + (p / q) * (stx - stp) if abs(q) > 1.0e-30 else 0.5 * (stx + stp)
            dg = gp - gx
            stpq = stp + (gp / dg) * (stx - stp) if abs(dg) > 1.0e-30 else 0.5 * (stx + stp)
            stpf = stpc if abs(stpc - stp) > abs(stpq - stp) else stpq
        elif abs(gp) < abs(gx):
            denom_d = math.copysign(max(abs(stp - stx), 1.0e-30), stp - stx)
            theta = 3.0 * (fx - fp) / denom_d + gx + gp
            s = max(abs(theta), abs(gx), abs(gp), 1.0e-30)
            gamma = s * math.sqrt(max(0.0, (theta / s) ** 2 - (gx / s) * (gp / s)))
            if stp > stx:
                gamma = -gamma
            p = (gamma - gp) + theta
            q = (gamma + (gx - gp)) + gamma
            if abs(q) > 1.0e-30 and (p / q) < 0.0 and gamma != 0.0:
                stpc = stp + (p / q) * (stx - stp)
            else:
                stpc = stmax if stp > stx else stmin
            dg = gp - gx
            stpq = stp + (gp / dg) * (stx - stp) if abs(dg) > 1.0e-30 else (stmax if stp > stx else stmin)
            if bracket:
                cand = stpc if abs(stpc - stp) < abs(stpq - stp) else stpq
                stpf = min(stp + 0.66 * (sty - stp), cand) if stp > stx else max(stp + 0.66 * (sty - stp), cand)
            else:
                cand = stpc if abs(stpc - stp) > abs(stpq - stp) else stpq
                stpf = max(stmin, min(stmax, cand))
        else:
            if bracket:
                denom_d = math.copysign(max(abs(sty - stp), 1.0e-30), sty - stp)
                theta = 3.0 * (fp - fy) / denom_d + gy + gp
                s = max(abs(theta), abs(gy), abs(gp), 1.0e-30)
                gamma = s * math.sqrt(max(0.0, (theta / s) ** 2 - (gy / s) * (gp / s)))
                if stp > sty:
                    gamma = -gamma
                p = (gamma - gp) + theta
                q = ((gamma - gp) + gamma) + gy
                stpf = stp + (p / q) * (sty - stp) if abs(q) > 1.0e-30 else 0.5 * (stp + sty)
            else:
                stpf = stmax if stp > stx else stmin

        if fp > fx:
            sty, fy, gy = stp, fp, gp
        else:
            if sign < 0.0:
                sty, fy, gy = stx, fx, gx
            stx, fx, gx = stp, fp, gp
            best_x = (trial, fp, g_trial)

        next_stp = determine_step(old_stp, stpf)
        if bracket:
            if abs(sty - stx) >= 0.66 * width1:
                next_stp = stx + 0.5 * (sty - stx)
            width1 = width
            width = abs(sty - stx)
            stmin, stmax = min(stx, sty), max(stx, sty)
        else:
            stmin = next_stp + xtrapl * (next_stp - stx)
            stmax = next_stp + xtrapu * (next_stp - stx)
        next_stp = max(stpmin, min(stpmax, next_stp))

        if stx == next_stp and next_stp >= stpmax and stmin > stpmax:
            if best_x is not None:
                return best_x[0], best_x[1], best_x[2], False
            break
        if bracket and (next_stp <= stmin or next_stp >= stmax or (stmax - stmin) < xtol * stmax):
            if best_x is not None:
                return best_x[0], best_x[1], best_x[2], False
            next_stp = max(stx, stpmin)
        if not math.isfinite(next_stp) or abs(next_stp - old_stp) < 1.0e-15:
            if best_x is not None:
                return best_x[0], best_x[1], best_x[2], False
            break
        stp = next_stp

    if best_x is not None and best_x[1] <= finit:
        return best_x[0], best_x[1], best_x[2], False
    return backtrack(-g0 / alpha)


def lbfgs(
    compute: Callable[[np.ndarray], dict],
    pos,
    fmax: float = 0.02,
    max_steps: int = 500,
    memory: int = 100,
    maxstep: float = 0.2,
    callback=None,
    *,
    alpha: float = 70.0,
    use_line_search: bool = True,
    c1: float = 0.23,
    c2: float = 0.46,
) -> dict:
    """Minimise E(pos) with ASE-style LBFGSLineSearch.

    ``callback(step, energy, fmax, pos) -> False`` stops early. Returns dict like ``msp_core.optimize``.
    """
    x = np.asarray(pos, dtype=np.float64).copy()
    shape = x.shape
    r = compute(x)
    e, g = float(r["energy"]), -np.asarray(r["forces"], dtype=np.float64).ravel()
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []
    h0 = 1.0 / float(alpha)
    step = 0
    fm = _max_atom_norm(g)
    if callback is not None and callback(0, e, fm, x.copy()) is False:
        return {"pos": x, "energy": e, "steps": 0, "converged": fm < fmax, "fmax": fm}
    while fm >= fmax and step < max_steps:
        q = g.copy()
        alphas = []
        for s, y, rho in reversed(list(zip(s_hist, y_hist, rho_hist))):
            a = rho * float(s @ q)
            alphas.append((a, rho, s, y))
            q -= a * y
        z = h0 * q
        for a, rho, s, y in reversed(alphas):
            b = rho * float(y @ z)
            z += s * (a - b)
        d = -z
        if float(d @ g) >= 0.0:
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            d = -h0 * g

        x_flat = x.ravel()
        if use_line_search:
            p_size = float(np.linalg.norm(d))
            min_p = math.sqrt((x.size / 3.0) * 1.0e-10)
            if 0.0 < p_size <= min_p:
                d *= min_p / p_size
            x_new, e_new, g_new, reset_hist = _wolfe_line_search(
                compute, x_flat, shape, e, g, d, maxstep, c1, c2, alpha
            )
            if reset_hist:
                s_hist.clear()
                y_hist.clear()
                rho_hist.clear()
        else:
            reset_hist = False
            longest = _max_atom_norm(d)
            if longest > maxstep and longest > 0.0:
                d *= maxstep / longest
            for _ in range(10):
                x_new = x_flat + d
                r_new = compute(x_new.reshape(shape))
                e_new = float(r_new["energy"])
                if e_new <= e + 1.0e-6 or float(np.linalg.norm(d)) < 1.0e-4:
                    break
                d *= 0.5
                s_hist.clear()
                y_hist.clear()
                rho_hist.clear()
                reset_hist = True
            g_new = -np.asarray(r_new["forces"], dtype=np.float64).ravel()

        if not reset_hist:
            s, y = x_new - x_flat, g_new - g
            sy = float(s @ y)
            if sy > 1.0e-12:
                s_hist.append(s)
                y_hist.append(y)
                rho_hist.append(1.0 / sy)
                if len(s_hist) > memory:
                    s_hist.pop(0)
                    y_hist.pop(0)
                    rho_hist.pop(0)
        x, e, g = x_new.reshape(shape), e_new, g_new
        step += 1
        fm = _max_atom_norm(g)
        if callback is not None and callback(step, e, fm, x.copy()) is False:
            break
    return {"pos": x, "energy": float(e), "steps": step, "converged": fm < fmax, "fmax": fm}
