"""Two-tier intramolecular reference-geometry resolver for ``shellff``.

``ShellffModel`` anchors each covalent fragment's bond equilibria ``r0``, angle equilibria
``theta0``, Urey-Bradley ``r0``, and isolated reference charges ``v0`` at ``ref_pos``. Passing an
unrelaxed input geometry directly as ``ref_pos`` would lock those equilibria to whatever distorted
bond lengths and angles the input happened to have.

When ``ref_pos`` is omitted (`None`), this module resolves each covalent fragment independently:

1. **Tier 1 (Exact catalog graph-isomorphism match)**: matches the fragment's valence-safe covalent
   bond graph and integer formal charge against OrbMol-v2-optimised reference molecules (covering
   all 68 ``shellff-typing-2`` atom types across 21 elements) and aligns the matched template onto
   the input fragment via optimal ``O(3)`` Procrustes (handling arbitrary atom orderings, both
   enantiomers of chiral molecules, and conformer-preserving internal-coordinate transfer).
2. **Tier 2 (Vectorised typed internal-coordinate idealisation for unseen molecules)**: types the
   fragment with ``shellff-typing-2`` and relaxes its bond lengths, bond angles, and conjugated
   ``sp2`` planar centres (with automatic bicyclic small-ring bridgehead exemption and non-bonded
   steric clash guard) toward OrbMol-v2 typed equilibrium medians while tethering rotatable
   dihedrals so the input conformer is preserved. Vectorised NumPy evaluation solves 600-3,000+
   atom macromolecules in tens of milliseconds.
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import optim

REF_DATA_PATH = Path(__file__).resolve().parent / "data" / "reference_geometries.json"

# Exact shellff covalent radii (Angstrom) and valence-safe bond rule from provisional.rs (Z = 1..86)
_COV_SHELLFF = {
    1: 0.31, 2: 0.28, 3: 1.28, 4: 0.96, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 10: 0.58,
    11: 1.66, 12: 1.41, 13: 1.21, 14: 1.11, 15: 1.07, 16: 1.05, 17: 1.02, 18: 1.06, 19: 2.03, 20: 1.76,
    21: 1.70, 22: 1.60, 23: 1.53, 24: 1.39, 25: 1.50, 26: 1.42, 27: 1.38, 28: 1.24, 29: 1.32, 30: 1.22,
    31: 1.22, 32: 1.20, 33: 1.19, 34: 1.20, 35: 1.20, 36: 1.16, 37: 2.20, 38: 1.95, 39: 1.90, 40: 1.75,
    41: 1.64, 42: 1.54, 43: 1.47, 44: 1.46, 45: 1.42, 46: 1.39, 47: 1.45, 48: 1.44, 49: 1.42, 50: 1.39,
    51: 1.39, 52: 1.38, 53: 1.39, 54: 1.40, 55: 2.44, 56: 2.15, 57: 2.07, 58: 2.04, 59: 2.03, 60: 2.01,
    61: 1.99, 62: 1.98, 63: 1.98, 64: 1.96, 65: 1.94, 66: 1.92, 67: 1.92, 68: 1.89, 69: 1.90, 70: 1.87,
    71: 1.87, 72: 1.75, 73: 1.70, 74: 1.62, 75: 1.51, 76: 1.44, 77: 1.41, 78: 1.36, 79: 1.36, 80: 1.32,
    81: 1.45, 82: 1.46, 83: 1.48, 84: 1.40, 85: 1.50, 86: 1.50,
}
_ALKALI = {3, 11, 12, 19, 20, 30, 37, 55}
_METAL_CENTERS = {4, 13, 31, 38, 49, 50, 56, 81, 82} | set(range(21, 30)) | set(range(39, 49)) | set(range(57, 81))
BOND_TOLERANCE = 1.3
_PLANAR_SP2_TYPES = frozenset({"B3", "C2", "Cco", "Car", "N2", "Nam", "Nar", "Nar+", "Nno2"})
_AROMATIC_SP2_TYPES = frozenset({"Car", "Nar", "Nar+"})
_LINEAR_SP_TYPES = frozenset({"C1", "N1"})
_UNSAT_TYPES = frozenset({"B3", "C1", "C2", "Cco", "Car", "N1", "N2", "Nar", "Nar+", "Nno2", "Oco", "Oco2-", "Ono2", "S1"})
_R_COV2 = {5: 0.78, 6: 0.67, 7: 0.60, 8: 0.57, 15: 1.02, 16: 0.94, 34: 1.07}
_R_COV3 = {6: 0.60, 7: 0.54, 8: 0.53}

_HALF_SPACE_OFFSETS = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) > (0, 0, 0)
)


@dataclass(frozen=True)
class _Template:
    key: str
    z: np.ndarray
    charge: int
    bonds: tuple[tuple[int, int], ...]
    adj: tuple[tuple[int, ...], ...]
    coords: np.ndarray
    wl_colors: tuple[int, ...]
    wl_sig: tuple[int, ...]


def _close_pairs(pos: np.ndarray, cutoff: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(i_idx, j_idx, dist)`` with ``i < j`` and ``dist < cutoff`` in pure NumPy."""
    n = len(pos)
    if n < 2:
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, empty_i, np.empty(0, dtype=np.float64)
    if n <= 300:
        diff = pos[:, None, :] - pos[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        iu, ju = np.where(np.triu((d2 < cutoff * cutoff) & (d2 >= 0.0), 1))
        return iu.astype(np.int64), ju.astype(np.int64), np.sqrt(d2[iu, ju])

    cell_sz = float(cutoff)
    cells = np.floor(pos / cell_sz).astype(np.int64)
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for idx, (cx, cy, cz) in enumerate(cells.tolist()):
        buckets.setdefault((cx, cy, cz), []).append(idx)

    i_chunks: list[np.ndarray] = []
    j_chunks: list[np.ndarray] = []
    c2 = cutoff * cutoff
    for key, idxs in buckets.items():
        arr_a = np.asarray(idxs, dtype=np.int64)
        if len(arr_a) > 1:
            pa = pos[arr_a]
            diff = pa[:, None, :] - pa[None, :, :]
            d2 = np.einsum("ijk,ijk->ij", diff, diff)
            la, lb = np.where(np.triu(d2 < c2, 1))
            if len(la):
                i_chunks.append(arr_a[la])
                j_chunks.append(arr_a[lb])
        cx, cy, cz = key
        for dx, dy, dz in _HALF_SPACE_OFFSETS:
            nb_idxs = buckets.get((cx + dx, cy + dy, cz + dz))
            if not nb_idxs:
                continue
            arr_b = np.asarray(nb_idxs, dtype=np.int64)
            diff = pos[arr_a][:, None, :] - pos[arr_b][None, :, :]
            d2 = np.einsum("ijk,ijk->ij", diff, diff)
            la, lb = np.where(d2 < c2)
            if len(la):
                ia = arr_a[la]
                jb = arr_b[lb]
                lo = np.minimum(ia, jb)
                hi = np.maximum(ia, jb)
                i_chunks.append(lo)
                j_chunks.append(hi)
    if not i_chunks:
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, empty_i, np.empty(0, dtype=np.float64)
    iu = np.concatenate(i_chunks)
    ju = np.concatenate(j_chunks)
    d = np.linalg.norm(pos[iu] - pos[ju], axis=1)
    return iu, ju, d


def _max_covalent_valence(zi: int, oxf_close: int) -> int:
    if zi in _ALKALI:
        return 0
    if zi in (2, 10, 18, 36, 86):
        return 0
    if zi == 54:
        return 6 if oxf_close >= 2 else 0
    if zi in (1, 9):
        return 1
    if zi in (17, 35, 53, 85):
        return 6 if oxf_close >= 2 else 1
    if zi == 8:
        return 3
    if zi in (4, 5, 6, 7):
        return 4
    if zi == 14:
        return 5
    if zi in (38, 56):
        return 8
    if (21 <= zi <= 29) or (39 <= zi <= 48) or (72 <= zi <= 80):
        return 10
    if 57 <= zi <= 71:
        return 12
    return 6


def shellff_bonds(z: np.ndarray, pos: np.ndarray) -> list[tuple[int, int]]:
    """Valence-safe covalent bonds within one fragment matching ``provisional.rs::detect_bonds``."""
    z_a = np.asarray(z, dtype=np.int64)
    pos_a = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    n = len(z_a)
    if n < 2:
        return []
    rcov = np.array([_COV_SHELLFF.get(int(zi), 1.5) for zi in z_a], dtype=np.float64)
    max_rcov = float(rcov.max())
    iu, ju, d = _close_pairs(pos_a, BOND_TOLERANCE * 2.0 * max_rcov + 1.0e-9)
    if len(iu) == 0:
        return []

    non_metal = np.array([int(zi) not in _ALKALI for zi in z_a], dtype=bool)
    rsum = rcov[iu] + rcov[ju]
    mask = non_metal[iu] & non_metal[ju] & (d < BOND_TOLERANCE * rsum)
    if not np.any(mask):
        return []
    iu = iu[mask]
    ju = ju[mask]
    rho = d[mask] / rsum[mask]

    oxf_close = [0] * n
    z_list = z_a.tolist()
    for idx in range(len(iu)):
        if rho[idx] < 1.22:
            a, b = int(iu[idx]), int(ju[idx])
            if z_list[b] in (8, 9):
                oxf_close[a] += 1
            if z_list[a] in (8, 9):
                oxf_close[b] += 1

    max_v = [_max_covalent_valence(z_list[a], oxf_close[a]) for a in range(n)]
    order = np.lexsort((ju, iu, rho))
    deg = [0] * n
    out: list[tuple[int, int]] = []
    for idx in order.tolist():
        a, b = int(iu[idx]), int(ju[idx])
        if z_list[a] == 8 and z_list[b] == 8 and (deg[a] >= 2 or deg[b] >= 2):
            continue
        if deg[a] < max_v[a] and deg[b] < max_v[b]:
            deg[a] += 1
            deg[b] += 1
            out.append((a, b))
    out.sort()
    return out


def _adj_list(n: int, bonds) -> tuple[tuple[int, ...], ...]:
    adj: list[list[int]] = [[] for _ in range(n)]
    for i, j in bonds:
        adj[i].append(j)
        adj[j].append(i)
    return tuple(tuple(sorted(nb)) for nb in adj)


def _wl_colors(z, adj: tuple[tuple[int, ...], ...], rounds: int = 4) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Deterministic Weisfeiler-Lehman node labels invariant across isomorphic graphs."""
    colors = [hash((int(z[i]), len(adj[i]))) for i in range(len(z))]
    for _ in range(rounds):
        colors = [
            hash((colors[i], tuple(sorted(colors[nb] for nb in adj[i]))))
            for i in range(len(z))
        ]
    c_tup = tuple(colors)
    return c_tup, tuple(sorted(c_tup))


def _symmetrise_terminal_tops(
    z: np.ndarray,
    adj: tuple[tuple[int, ...], ...],
    coords: np.ndarray,
) -> np.ndarray:
    """Enforce exact C_3v / C_2v orbit symmetry on terminal symmetric rotor tops (``-CX3``,
    ``-SO3-``, ``-NH3+``, ``-BH3``, ``-CO2-``, ``-NO2``) in catalog templates so ``r0``,
    ``theta0``, and ``q0`` are strictly invariant to rotor rotation and leaf permutation."""
    n = len(z)
    if n < 4:
        return coords
    out = coords.copy()
    for center in range(n):
        nbs = adj[center]
        if len(nbs) not in (3, 4):
            continue
        non_leaves = [nb for nb in nbs if len(adj[nb]) > 1]
        if len(non_leaves) == 1:
            axis_nb = non_leaves[0]
        elif len(non_leaves) == 0:
            by_z: dict[int, list[int]] = {}
            for nb in nbs:
                by_z.setdefault(int(z[nb]), []).append(nb)
            singles = [v[0] for v in by_z.values() if len(v) == 1]
            if len(singles) != 1:
                continue
            axis_nb = singles[0]
        else:
            continue
        leaves = [nb for nb in nbs if nb != axis_nb]
        m = len(leaves)
        if m not in (2, 3) or len({int(z[d]) for d in leaves}) != 1:
            continue
        if m == 2 and int(z[leaves[0]]) != 8:
            continue
        axis = out[center] - out[axis_nb]
        anorm = float(np.linalg.norm(axis))
        if anorm < 1.0e-8:
            continue
        u_hat = axis / anorm
        d_vecs = [out[d] - out[center] for d in leaves]
        r_vals = [float(np.linalg.norm(dv)) for dv in d_vecs]
        if min(r_vals) < 1.0e-8:
            continue
        r_mean = float(np.mean(r_vals))
        alphas = [math.acos(max(-1.0, min(1.0, float(np.dot(dv, -u_hat)) / rv))) for dv, rv in zip(d_vecs, r_vals)]
        alpha_mean = float(np.mean(alphas))
        axial = -r_mean * math.cos(alpha_mean) * u_hat
        r_perp = r_mean * math.sin(alpha_mean)
        if r_perp < 1.0e-8:
            continue

        if m == 3:
            ref_perp = np.array([1.0, 0.0, 0.0]) if abs(float(u_hat[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
            ex = np.cross(u_hat, ref_perp)
            ex /= float(np.linalg.norm(ex))
            ey = np.cross(u_hat, ex)
            psis = [math.atan2(float(np.dot(dv, ey)), float(np.dot(dv, ex))) for dv in d_vecs]
            order = sorted(range(3), key=lambda k: psis[k])
            s_sin = sum(math.sin(psis[order[j]] - 2.0 * math.pi * j / 3.0) for j in range(3))
            s_cos = sum(math.cos(psis[order[j]] - 2.0 * math.pi * j / 3.0) for j in range(3))
            phi0 = math.atan2(s_sin, s_cos)
            for j, idx_k in enumerate(order):
                ang = phi0 + 2.0 * math.pi * j / 3.0
                out[leaves[idx_k]] = out[center] + axial + r_perp * (math.cos(ang) * ex + math.sin(ang) * ey)
        else:
            p1 = d_vecs[0] - float(np.dot(d_vecs[0], u_hat)) * u_hat
            p2 = d_vecs[1] - float(np.dot(d_vecs[1], u_hat)) * u_hat
            n1, n2 = float(np.linalg.norm(p1)), float(np.linalg.norm(p2))
            if n1 < 1.0e-8 or n2 < 1.0e-8:
                continue
            e1, e2 = p1 / n1, p2 / n2
            diff = e1 - e2
            dn = float(np.linalg.norm(diff))
            if dn < 1.0e-8:
                continue
            s_hat = diff / dn
            b_hat = np.cross(u_hat, s_hat)
            if float(np.dot(b_hat, e1 + e2)) < 0.0:
                b_hat = -b_hat
            cos12 = max(-1.0, min(1.0, float(np.dot(d_vecs[0], d_vecs[1])) / (r_vals[0] * r_vals[1])))
            sin2_a = max(math.sin(alpha_mean) ** 2, 1.0e-12)
            cos_dphi = max(-1.0, min(1.0, (cos12 - math.cos(alpha_mean) ** 2) / sin2_a))
            half_dphi = 0.5 * math.acos(cos_dphi)
            cb, sb = math.cos(half_dphi), math.sin(half_dphi)
            out[leaves[0]] = out[center] + axial + r_perp * (cb * b_hat + sb * s_hat)
            out[leaves[1]] = out[center] + axial + r_perp * (cb * b_hat - sb * s_hat)
    return out - out.mean(axis=0)


@lru_cache(maxsize=1)
def _load_db() -> dict:
    raw = json.loads(REF_DATA_PATH.read_text(encoding="utf-8"))
    buckets: dict[tuple, list[_Template]] = {}
    for m in raw["molecules"]:
        z = np.asarray(m["z"], dtype=np.int64)
        charge = int(m["charge"])
        bonds = tuple((int(b[0]), int(b[1])) for b in m["bonds"])
        adj = _adj_list(len(z), bonds)
        coords = np.asarray(m["coords"], dtype=np.float64).reshape(-1, 3)
        coords = _symmetrise_terminal_tops(z, adj, coords - coords.mean(axis=0))
        wl_c, wl_s = _wl_colors(z, adj)
        deg_sig = tuple(sorted(len(nb) for nb in adj))
        bkey = (tuple(sorted(int(x) for x in z)), charge, len(bonds), deg_sig)
        buckets.setdefault(bkey, []).append(
            _Template(
                key=m["key"],
                z=z,
                charge=charge,
                bonds=bonds,
                adj=adj,
                coords=coords,
                wl_colors=wl_c,
                wl_sig=wl_s,
            )
        )
    return {
        "buckets": buckets,
        "r0_by_bond_type": dict(raw["r0_by_bond_type"]),
        "r0_by_elements": dict(raw["r0_by_elements"]),
        "theta0_by_angle_type": dict(raw["theta0_by_angle_type"]),
        "theta0_by_center_type": dict(raw["theta0_by_center_type"]),
    }


def _o3_procrustes(src: np.ndarray, dst: np.ndarray, allow_reflection: bool = True) -> tuple[np.ndarray, np.ndarray, float]:
    """Optimal orthogonal map ``src @ R + t ~ dst`` (preferring ``det(R) = +1`` on ties)."""
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    x = src - c_src
    y = dst - c_dst
    h = x.T @ y
    u, _, vt = np.linalg.svd(h)
    r_orth = u @ vt
    det = float(np.linalg.det(r_orth))
    if det >= 0.0:
        r_plus = r_orth
        u_m = u.copy()
        u_m[:, -1] *= -1.0
        r_minus = u_m @ vt
    else:
        r_minus = r_orth
        u_p = u.copy()
        u_p[:, -1] *= -1.0
        r_plus = u_p @ vt

    diff_p = x @ r_plus - y
    rmsd_p = math.sqrt(float(np.mean(np.sum(diff_p * diff_p, axis=1))))
    if not allow_reflection:
        return r_plus, c_dst - c_src @ r_plus, rmsd_p

    diff_m = x @ r_minus - y
    rmsd_m = math.sqrt(float(np.mean(np.sum(diff_m * diff_m, axis=1))))
    if rmsd_m < rmsd_p - 1.0e-6:
        return r_minus, c_dst - c_src @ r_minus, rmsd_m
    return r_plus, c_dst - c_src @ r_plus, rmsd_p


def _both_o3_rotations(src: np.ndarray, dst: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Both proper (``det = +1``) and improper (``det = -1``) Procrustes maps ``src -> dst``."""
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    x = src - c_src
    y = dst - c_dst
    u, _, vt = np.linalg.svd(x.T @ y)
    r1 = u @ vt
    u2 = u.copy()
    u2[:, -1] *= -1.0
    r2 = u2 @ vt
    return [(r1, c_dst - c_src @ r1), (r2, c_dst - c_src @ r2)]


def _is_non_collinear(pts: np.ndarray) -> bool:
    if len(pts) < 3:
        return False
    x = pts - pts.mean(axis=0)
    s = np.linalg.svd(x, compute_uv=False)
    return len(s) >= 2 and float(s[1]) > 1.0e-2


def _best_leaf_bijection(src_pts: np.ndarray, dst_pts: np.ndarray) -> tuple[int, ...]:
    """Indices ``perm`` of ``range(m)`` minimising ``sum_k ||src_pts[k] - dst_pts[perm[k]]||^2``."""
    m = len(src_pts)
    if m == 1:
        return (0,)
    d2 = np.sum((src_pts[:, None, :] - dst_pts[None, :, :]) ** 2, axis=-1)
    if m <= 5:
        best_p = tuple(range(m))
        best_c = float("inf")
        for p in itertools.permutations(range(m)):
            c = sum(float(d2[k, p[k]]) for k in range(m))
            if c < best_c:
                best_c = c
                best_p = p
        return best_p
    used = set()
    perm = []
    for k in range(m):
        j = min((j for j in range(m) if j not in used), key=lambda col: float(d2[k, col]))
        used.add(j)
        perm.append(j)
    improved = True
    while improved:
        improved = False
        for a in range(m):
            for b in range(a + 1, m):
                cur = d2[a, perm[a]] + d2[b, perm[b]]
                swp = d2[a, perm[b]] + d2[b, perm[a]]
                if swp + 1.0e-12 < cur:
                    perm[a], perm[b] = perm[b], perm[a]
                    improved = True
    return tuple(perm)


def _core_isomorphisms(
    tmpl: _Template,
    z_sub: np.ndarray,
    adj_sub: tuple[tuple[int, ...], ...],
    wl_sub: tuple[int, ...],
    core_t: list[int],
    core_s: list[int],
    max_iso: int = 64,
) -> list[dict[int, int]]:
    """Backtracking graph isomorphisms on non-leaf core nodes ``core_t -> core_s``."""
    core_t_set = set(core_t)
    core_s_set = set(core_s)
    adj_s_sets = [set(nb) for nb in adj_sub]

    def leaf_hist(z_arr, adj_arr, core_set, u: int) -> tuple[tuple[int, int], ...]:
        counts: dict[int, int] = {}
        for nb in adj_arr[u]:
            if nb not in core_set:
                zk = int(z_arr[nb])
                counts[zk] = counts.get(zk, 0) + 1
        return tuple(sorted(counts.items()))

    hist_t = {u: leaf_hist(tmpl.z, tmpl.adj, core_t_set, u) for u in core_t}
    hist_s = {v: leaf_hist(z_sub, adj_sub, core_s_set, v) for v in core_s}

    cands: dict[int, list[int]] = {}
    for u in core_t:
        cu = [
            v for v in core_s
            if wl_sub[v] == tmpl.wl_colors[u]
            and int(z_sub[v]) == int(tmpl.z[u])
            and len(adj_sub[v]) == len(tmpl.adj[u])
            and hist_s[v] == hist_t[u]
        ]
        if not cu:
            return []
        cands[u] = cu

    ordered: list[int] = []
    placed: set[int] = set()
    while len(ordered) < len(core_t):
        rem = [u for u in core_t if u not in placed]
        nxt = min(
            rem,
            key=lambda u: (-sum(1 for nb in tmpl.adj[u] if nb in placed), len(cands[u]), u),
        )
        ordered.append(nxt)
        placed.add(nxt)

    prev_core_nbs = [
        [nb for nb in tmpl.adj[u] if nb in set(ordered[:idx])]
        for idx, u in enumerate(ordered)
    ]

    results: list[dict[int, int]] = []
    mapping: dict[int, int] = {}
    used_s: set[int] = set()

    def dfs(idx: int) -> None:
        if len(results) >= max_iso:
            return
        if idx == len(ordered):
            results.append(dict(mapping))
            return
        u = ordered[idx]
        req_nbs = prev_core_nbs[idx]
        for v in cands[u]:
            if v in used_s:
                continue
            sv_nbs = adj_s_sets[v]
            if all(mapping[nb] in sv_nbs for nb in req_nbs):
                mapping[u] = v
                used_s.add(v)
                dfs(idx + 1)
                used_s.remove(v)
                del mapping[u]

    dfs(0)
    return results


def _batch_best_permutation(t_coords: np.ndarray, pos_sub: np.ndarray, perms: np.ndarray) -> tuple[np.ndarray, float]:
    """Vectorised O(3) Procrustes over ``(P, N)`` permutations for small/collinear-core molecules."""
    x = t_coords - t_coords.mean(axis=0)
    y_all = pos_sub[perms]
    y_mean = y_all.mean(axis=1, keepdims=True)
    y = y_all - y_mean
    h = np.einsum("ni,pnj->pij", x, y)
    u, _, vt = np.linalg.svd(h)
    r = np.einsum("pik,pkj->pij", u, vt)
    diff = np.einsum("ni,pij->pnj", x, r) - y
    rmsd = np.sqrt(np.mean(np.sum(diff * diff, axis=2), axis=1))
    best_idx = int(np.argmin(rmsd))
    best_pi = perms[best_idx]
    r_opt, t_opt, best_rmsd = _o3_procrustes(t_coords, pos_sub[best_pi], allow_reflection=True)
    aligned = t_coords @ r_opt + t_opt
    out = np.empty_like(pos_sub)
    out[best_pi] = aligned
    return out, best_rmsd


def _match_catalog_raw(
    z_sub: np.ndarray,
    pos_sub: np.ndarray,
    bonds_sub: list[tuple[int, int]],
    frag_q: int,
) -> tuple[np.ndarray, _Template, np.ndarray, tuple[tuple[int, ...], ...]] | None:
    """Return ``(aligned_template_coords, template, pi_arr, adj_sub)`` on exact graph match, or ``None``."""
    db = _load_db()
    n = len(z_sub)
    adj_sub = _adj_list(n, bonds_sub)
    deg_sig = tuple(sorted(len(nb) for nb in adj_sub))
    bkey = (tuple(sorted(int(x) for x in z_sub)), int(frag_q), len(bonds_sub), deg_sig)
    candidates = db["buckets"].get(bkey)
    if not candidates:
        return None

    wl_sub, sig_sub = _wl_colors(z_sub, adj_sub)
    wl_matches = [t for t in candidates if t.wl_sig == sig_sub]
    if not wl_matches:
        return None

    if n <= 2:
        for tmpl in wl_matches:
            perms = [p for p in itertools.permutations(range(n)) if all(int(tmpl.z[k]) == int(z_sub[p[k]]) for k in range(n))]
            if perms:
                perms_np = np.asarray(perms, dtype=np.int64)
                out, _ = _batch_best_permutation(tmpl.coords, pos_sub, perms_np)
                return out, tmpl, perms_np[0], adj_sub
        return None

    best_out: np.ndarray | None = None
    best_tmpl: _Template | None = None
    best_pi_arr: np.ndarray | None = None
    best_rmsd = float("inf")

    for tmpl in wl_matches:
        core_t = [i for i in range(n) if len(tmpl.adj[i]) > 1]
        core_s = [i for i in range(n) if len(adj_sub[i]) > 1]
        if len(core_t) != len(core_s) or not core_t:
            continue

        core_isos = _core_isomorphisms(tmpl, z_sub, adj_sub, wl_sub, core_t, core_s)
        if not core_isos:
            continue

        core_t_set = set(core_t)
        core_s_set = set(core_s)
        t_leaves_by_u: dict[tuple[int, int], list[int]] = {}
        for u in core_t:
            for nb in tmpl.adj[u]:
                if nb not in core_t_set:
                    t_leaves_by_u.setdefault((u, int(tmpl.z[nb])), []).append(nb)

        non_collinear_core = _is_non_collinear(tmpl.coords[core_t])

        for cmap in core_isos:
            s_leaves_by_v: dict[tuple[int, int], list[int]] = {}
            for v in core_s:
                for nb in adj_sub[v]:
                    if nb not in core_s_set:
                        s_leaves_by_v.setdefault((v, int(z_sub[nb])), []).append(nb)

            if not non_collinear_core:
                groups_t: list[list[int]] = []
                group_perms: list[list[tuple[int, ...]]] = []
                total_p = 1
                for (u, zk), t_lvs in t_leaves_by_u.items():
                    s_lvs = s_leaves_by_v[(cmap[u], zk)]
                    groups_t.append(t_lvs)
                    ps = list(itertools.permutations(s_lvs))
                    group_perms.append(ps)
                    total_p *= len(ps)
                if total_p <= 1440:
                    perms_list = []
                    base_pi = [0] * n
                    for u, v in cmap.items():
                        base_pi[u] = v
                    for combo in itertools.product(*group_perms):
                        pi = list(base_pi)
                        for t_lvs, s_perm in zip(groups_t, combo):
                            for tu, sv in zip(t_lvs, s_perm):
                                pi[tu] = sv
                        perms_list.append(pi)
                    perms_np = np.asarray(perms_list, dtype=np.int64)
                    out_cand, rmsd_cand = _batch_best_permutation(tmpl.coords, pos_sub, perms_np)
                    if rmsd_cand < best_rmsd:
                        best_rmsd = rmsd_cand
                        best_out = out_cand
                        best_tmpl = tmpl
                        x_t = tmpl.coords - tmpl.coords.mean(axis=0)
                        y_all = pos_sub[perms_np]
                        y_c = y_all - y_all.mean(axis=1, keepdims=True)
                        u_b, _, vt_b = np.linalg.svd(np.einsum("ni,pnj->pij", x_t, y_c))
                        r_b = np.einsum("pik,pkj->pij", u_b, vt_b)
                        d_b = np.einsum("ni,pij->pnj", x_t, r_b) - y_c
                        best_pi_arr = perms_np[int(np.argmin(np.mean(np.sum(d_b * d_b, axis=2), axis=1)))]
                    continue

            src_core = tmpl.coords[core_t]
            dst_core = pos_sub[[cmap[u] for u in core_t]]
            for r_core, t_core in _both_o3_rotations(src_core, dst_core):
                mapped_t = tmpl.coords @ r_core + t_core
                pi = [0] * n
                for u, v in cmap.items():
                    pi[u] = v
                for (u, zk), t_lvs in t_leaves_by_u.items():
                    s_lvs = s_leaves_by_v[(cmap[u], zk)]
                    perm = _best_leaf_bijection(mapped_t[t_lvs], pos_sub[s_lvs])
                    for k_idx, tu in enumerate(t_lvs):
                        pi[tu] = s_lvs[perm[k_idx]]
                pi_arr = np.asarray(pi, dtype=np.int64)
                r_full, t_full, rmsd_full = _o3_procrustes(tmpl.coords, pos_sub[pi_arr], allow_reflection=True)
                if rmsd_full < best_rmsd:
                    best_rmsd = rmsd_full
                    aligned = tmpl.coords @ r_full + t_full
                    out_cand = np.empty_like(pos_sub)
                    out_cand[pi_arr] = aligned
                    best_out = out_cand
                    best_tmpl = tmpl
                    best_pi_arr = pi_arr

    if best_out is not None and best_tmpl is not None and best_pi_arr is not None:
        return best_out, best_tmpl, best_pi_arr, adj_sub
    return None


def _match_catalog(z_sub: np.ndarray, pos_sub: np.ndarray, bonds_sub: list[tuple[int, int]], frag_q: int) -> np.ndarray | None:
    """Return OrbMol-v2 reference coordinates mapped & aligned onto ``pos_sub``, or ``None``."""
    hit = _match_catalog_raw(z_sub, pos_sub, bonds_sub, frag_q)
    if hit is None:
        return None
    best_out, best_tmpl, best_pi_arr, adj_sub = hit
    if _has_distinct_conformer(z_sub, pos_sub, best_out, bonds_sub, adj_sub):
        return _transfer_template_internals_to_conformer(best_tmpl, best_pi_arr, z_sub, pos_sub, bonds_sub, adj_sub)
    return best_out


def _shortest_cycle_through_edge(adj_sub: tuple[tuple[int, ...], ...], j: int, k: int, max_len: int = 8) -> int | None:
    """Length of shortest cycle containing edge ``(j, k)`` (up to ``max_len``), or ``None`` if acyclic."""
    from collections import deque

    dist = {j: 0}
    q = deque([j])
    while q:
        u = q.popleft()
        du = dist[u]
        if du + 1 >= max_len:
            continue
        for nb in adj_sub[u]:
            if (u == j and nb == k) or (u == k and nb == j):
                continue
            if nb == k:
                return du + 2
            if nb not in dist:
                dist[nb] = du + 1
                q.append(nb)
    return None


def _has_rotatable_heavy_torsion(
    z_sub: np.ndarray,
    bonds_sub: list[tuple[int, int]],
    adj_sub: tuple[tuple[int, ...], ...],
) -> bool:
    """Purely topological test: True when the fragment has a genuinely flexible heavy-atom
    dihedral capable of forming distinct conformers (acyclic non-terminal heavy-atom bonds,
    or puckerable >=5-membered rings containing an sp3 centre). Planar/aromatic rings such as
    benzene, toluene, pyridine, or uracil return False."""
    for j, k in bonds_sub:
        if len(adj_sub[j]) < 2 or len(adj_sub[k]) < 2:
            continue
        if _is_symmetric_terminal_top(z_sub, adj_sub, j, k) or _is_symmetric_terminal_top(z_sub, adj_sub, k, j):
            continue
        heavy_i = [a for a in adj_sub[j] if a != k and int(z_sub[a]) > 1]
        heavy_l = [d for d in adj_sub[k] if d != j and int(z_sub[d]) > 1]
        if not (heavy_i and any(d != heavy_i[0] for d in heavy_l)):
            continue
        cyc = _shortest_cycle_through_edge(adj_sub, j, k)
        if cyc is None:
            return True
        if cyc >= 5:
            def _is_sp3(u: int) -> bool:
                zu, du = int(z_sub[u]), len(adj_sub[u])
                if zu in (6, 14, 15) and du >= 4:
                    return True
                if zu in (7, 8, 16) and any(int(z_sub[w]) in (6, 14) and len(adj_sub[w]) >= 4 for w in adj_sub[u]):
                    return True
                return False
            if _is_sp3(j) or _is_sp3(k):
                return True
    return False


def _catalog_orbit_graph_targets(
    tmpl: _Template,
    pi_arr: np.ndarray,
) -> tuple[list[tuple[int, int, float]], list[tuple[int, int, int, float]]]:
    """WL-orbit-averaged OrbMol bond lengths (Angstrom) and angles (rad) from ``tmpl`` mapped
    onto the fragment atom ordering via ``pi_arr`` (conformer-invariant & automorphism-symmetric)."""
    n = len(tmpl.z)
    wl = tmpl.wl_colors
    bond_orbits: dict[tuple[int, int], list[float]] = {}
    for ua, ub in tmpl.bonds:
        ok = (min(wl[ua], wl[ub]), max(wl[ua], wl[ub]))
        bond_orbits.setdefault(ok, []).append(float(np.linalg.norm(tmpl.coords[ua] - tmpl.coords[ub])))
    bond_r0_by_orbit = {ok: float(np.mean(vals)) for ok, vals in bond_orbits.items()}

    angle_orbits: dict[tuple[int, int, int], list[float]] = {}
    for ub in range(n):
        nbs = tmpl.adj[ub]
        deg = len(nbs)
        for idx1 in range(deg):
            for idx2 in range(idx1 + 1, deg):
                ua, uc = nbs[idx1], nbs[idx2]
                ak = (min(wl[ua], wl[uc]), wl[ub], max(wl[ua], wl[uc]))
                angle_orbits.setdefault(ak, []).append(_angle_rad(tmpl.coords, ua, ub, uc))
    angle_th0_by_orbit = {ak: float(np.mean(vals)) for ak, vals in angle_orbits.items()}

    bond_targets = [
        (int(pi_arr[ua]), int(pi_arr[ub]), bond_r0_by_orbit[(min(wl[ua], wl[ub]), max(wl[ua], wl[ub]))])
        for ua, ub in tmpl.bonds
    ]
    angle_targets = []
    for ub in range(n):
        nbs = tmpl.adj[ub]
        deg = len(nbs)
        for idx1 in range(deg):
            for idx2 in range(idx1 + 1, deg):
                ua, uc = nbs[idx1], nbs[idx2]
                ak = (min(wl[ua], wl[uc]), wl[ub], max(wl[ua], wl[uc]))
                angle_targets.append((int(pi_arr[ua]), int(pi_arr[ub]), int(pi_arr[uc]), angle_th0_by_orbit[ak]))
    return bond_targets, angle_targets


def _angle_rad(coords: np.ndarray, a: int, b: int, c: int) -> float:
    u = coords[a] - coords[b]
    v = coords[c] - coords[b]
    ru = max(float(np.linalg.norm(u)), 1.0e-12)
    rv = max(float(np.linalg.norm(v)), 1.0e-12)
    return math.acos(max(-1.0, min(1.0, float(np.dot(u, v)) / (ru * rv))))


def _wrap_angle(dphi: float) -> float:
    return math.atan2(math.sin(dphi), math.cos(dphi))


def _is_symmetric_terminal_top(
    z_sub: np.ndarray,
    adj_sub: tuple[tuple[int, ...], ...],
    center: int,
    axis_nb: int,
) -> bool:
    """True when ``center`` is a terminal symmetric top ``-X_m`` (``m >= 2`` identical degree-1
    leaf atoms, e.g. ``-CH3``, ``-CF3``, ``-CCl3``, ``-NO2``, ``-CO2-``, ``-SO3-``)."""
    leaves = [d for d in adj_sub[center] if d != axis_nb]
    return (
        len(leaves) >= 2
        and all(len(adj_sub[d]) == 1 for d in leaves)
        and len({int(z_sub[d]) for d in leaves}) == 1
    )


def _has_distinct_conformer(
    z_sub: np.ndarray,
    pos_sub: np.ndarray,
    aligned_tmpl: np.ndarray,
    bonds_sub: list[tuple[int, int]],
    adj_sub: tuple[tuple[int, ...], ...],
) -> bool:
    """True when ``pos_sub`` differs from ``aligned_tmpl`` by a non-trivial heavy-atom conformer
    rotation (> 25 deg on any non-terminal heavy-atom dihedral)."""
    thresh = math.radians(25.0)
    for j, k in bonds_sub:
        if len(adj_sub[j]) < 2 or len(adj_sub[k]) < 2:
            continue
        if _is_symmetric_terminal_top(z_sub, adj_sub, j, k) or _is_symmetric_terminal_top(z_sub, adj_sub, k, j):
            continue
        heavy_i = [a for a in adj_sub[j] if a != k and int(z_sub[a]) > 1]
        heavy_l = [d for d in adj_sub[k] if d != j and int(z_sub[d]) > 1]
        if not heavy_i or not heavy_l:
            continue
        i = heavy_i[0]
        l = next((d for d in heavy_l if d != i), None)
        if l is None:
            continue
        dg_s = _dihedral_val_grad(pos_sub, i, j, k, l)
        dg_t = _dihedral_val_grad(aligned_tmpl, i, j, k, l)
        if dg_s is None or dg_t is None:
            continue
        if abs(_wrap_angle(dg_s[0] - dg_t[0])) > thresh:
            return True
    return False


def _transfer_template_internals_to_conformer(
    tmpl: _Template,
    pi_arr: np.ndarray,
    z_sub: np.ndarray,
    pos_sub: np.ndarray,
    bonds_sub: list[tuple[int, int]],
    adj_sub: tuple[tuple[int, ...], ...],
) -> np.ndarray:
    """Transfer graph-orbit-averaged OrbMol bond lengths ``r0`` and angles ``theta0`` of ``tmpl``
    onto the user's conformer ``pos_sub`` while preserving ``pos_sub``'s dihedrals."""
    n = len(z_sub)
    wl = tmpl.wl_colors
    bond_orbits: dict[tuple[int, int], list[float]] = {}
    for ua, ub in tmpl.bonds:
        ok = (min(wl[ua], wl[ub]), max(wl[ua], wl[ub]))
        bond_orbits.setdefault(ok, []).append(float(np.linalg.norm(tmpl.coords[ua] - tmpl.coords[ub])))
    bond_r0_by_orbit = {ok: float(np.mean(vals)) for ok, vals in bond_orbits.items()}

    angle_orbits: dict[tuple[int, int, int], list[float]] = {}
    planar_centres_s: list[tuple[int, int, int, int]] = []
    for ub in range(n):
        nbs = tmpl.adj[ub]
        deg = len(nbs)
        if deg < 2:
            continue
        if deg == 3:
            da = tmpl.coords[nbs[0]] - tmpl.coords[ub]
            db_v = tmpl.coords[nbs[1]] - tmpl.coords[ub]
            dc = tmpl.coords[nbs[2]] - tmpl.coords[ub]
            ua_v = da / max(float(np.linalg.norm(da)), 1.0e-12)
            ub_v = db_v / max(float(np.linalg.norm(db_v)), 1.0e-12)
            uc_v = dc / max(float(np.linalg.norm(dc)), 1.0e-12)
            if abs(float(np.dot(np.cross(ua_v, ub_v), uc_v))) < 0.03:
                planar_centres_s.append((int(pi_arr[ub]), int(pi_arr[nbs[0]]), int(pi_arr[nbs[1]]), int(pi_arr[nbs[2]])))
        for idx1 in range(deg):
            for idx2 in range(idx1 + 1, deg):
                ua, uc = nbs[idx1], nbs[idx2]
                ak = (min(wl[ua], wl[uc]), wl[ub], max(wl[ua], wl[uc]))
                angle_orbits.setdefault(ak, []).append(_angle_rad(tmpl.coords, ua, ub, uc))
    angle_th0_by_orbit = {ak: float(np.mean(vals)) for ak, vals in angle_orbits.items()}

    bond_targets = []
    for ua, ub in tmpl.bonds:
        ok = (min(wl[ua], wl[ub]), max(wl[ua], wl[ub]))
        bond_targets.append((int(pi_arr[ua]), int(pi_arr[ub]), bond_r0_by_orbit[ok]))

    angle_targets = []
    for ub in range(n):
        nbs = tmpl.adj[ub]
        deg = len(nbs)
        for idx1 in range(deg):
            for idx2 in range(idx1 + 1, deg):
                ua, uc = nbs[idx1], nbs[idx2]
                ak = (min(wl[ua], wl[uc]), wl[ub], max(wl[ua], wl[uc]))
                th0 = angle_th0_by_orbit[ak]
                is_lin = th0 >= math.radians(170.0)
                angle_targets.append((int(pi_arr[ua]), int(pi_arr[ub]), int(pi_arr[uc]), th0, 14.0, is_lin))

    snap_tol = math.radians(3.0)
    dih_targets: list[tuple[int, int, int, int, float]] = []
    for ua, ub in tmpl.bonds:
        j, k = int(pi_arr[ua]), int(pi_arr[ub])
        if len(adj_sub[j]) < 2 or len(adj_sub[k]) < 2:
            continue
        for i in adj_sub[j]:
            if i == k:
                continue
            for l in adj_sub[k]:
                if l == j or l == i:
                    continue
                dg = _dihedral_val_grad(pos_sub, i, j, k, l)
                if dg is None:
                    continue
                phi0 = dg[0]
                if abs(phi0) < snap_tol:
                    phi0 = 0.0
                elif abs(abs(phi0) - math.pi) < snap_tol:
                    phi0 = math.pi if phi0 >= 0.0 else -math.pi
                dih_targets.append((i, j, k, l, phi0))

    return _solve_ic_lbfgs(
        n, pos_sub, bond_targets, angle_targets, planar_centres_s, dih_targets,
        z_sub=z_sub, bonds_sub=bonds_sub, adj_sub=adj_sub,
        k_bond=80.0, k_imp=8.0, k_dih=0.06, fmax=1.0e-5, max_steps=160,
    )


def _smallest_ring_for_angle(adj: tuple[tuple[int, ...], ...], i: int, j: int, k: int) -> int | None:
    """Size (3, 4, or 5) of the smallest ring containing path ``i - j - k``, or ``None``."""
    queue = [(i, 0)]
    seen = {i, j}
    while queue:
        cur, dist = queue.pop(0)
        if dist >= 3:
            continue
        for nxt in adj[cur]:
            if nxt == k:
                return dist + 3
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, dist + 1))
    return None


def _in_small_ring(n: int, adj: tuple[tuple[int, ...], ...], j: int, max_ring: int = 5) -> bool:
    for nb in adj[j]:
        queue = [(nb, 1)]
        seen = {nb}
        while queue:
            cur, d = queue.pop(0)
            if d >= max_ring:
                continue
            for nxt in adj[cur]:
                if cur == nb and nxt == j:
                    continue
                if nxt == j:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, d + 1))
    return False


def _dihedral_val_grad(pos: np.ndarray, i: int, j: int, k: int, l: int):
    b1 = pos[j] - pos[i]
    b2 = pos[k] - pos[j]
    b3 = pos[l] - pos[k]
    m = np.cross(b1, b2)
    n = np.cross(b2, b3)
    m2 = float(np.dot(m, m))
    n2 = float(np.dot(n, n))
    b22 = float(np.dot(b2, b2))
    if b22 < 1.0e-16 or m2 <= 1.0e-14 * b22 or n2 <= 1.0e-14 * b22:
        return None
    b2n = math.sqrt(b22)
    phi = math.atan2(b2n * float(np.dot(b1, n)), float(np.dot(m, n)))
    gi = (-b2n / m2) * m
    gl = (b2n / n2) * n
    s1 = float(np.dot(b1, b2)) / b22
    s3 = float(np.dot(b3, b2)) / b22
    gj = -(1.0 + s1) * gi + s3 * gl
    gk = s1 * gi - (1.0 + s3) * gl
    return phi, (gi, gj, gk, gl)


def _atom_types_for_unseen(z_sub: np.ndarray, pos_sub: np.ndarray, fc_sub: np.ndarray) -> list[str] | None:
    try:
        import msp_core

        if hasattr(msp_core, "atom_types"):
            return list(msp_core.atom_types(z_sub, pos_sub, fc_sub))
        from .engines.shellff import load_table

        frag0 = np.zeros(len(z_sub), dtype=np.int64)
        m = msp_core.ShellffModel(load_table(), z_sub, pos_sub, frag0, fc_sub)
        return list(m.atom_types) if m.atom_types is not None else None
    except Exception:  # noqa: BLE001
        return None


def _canonical_unseen_targets(
    z_sub: np.ndarray,
    pos_sub: np.ndarray,
    bonds_sub: list[tuple[int, int]],
    fc_sub: np.ndarray,
) -> tuple[
    list[tuple[int, int, float]],
    list[tuple[int, int, int, float, float, bool]],
    list[tuple[int, int, int, int]],
    tuple[tuple[int, ...], ...],
]:
    """Graph-only canonical bond lengths (Angstrom) and angles (rad) for an unseen fragment."""
    n = len(z_sub)
    db = _load_db()
    adj = _adj_list(n, bonds_sub)
    types = _atom_types_for_unseen(z_sub, pos_sub, fc_sub)

    bond_targets: list[tuple[int, int, float]] = []
    for i, j in bonds_sub:
        zi, zj = int(z_sub[i]), int(z_sub[j])
        r0 = None
        # Metal-coordinated carbonyl (M-C#O) and cyanide (M-C#N) triple bonds
        if {zi, zj} == {6, 8}:
            c_idx, o_idx = (i, j) if zi == 6 else (j, i)
            if len(adj[o_idx]) == 1 and len(adj[c_idx]) == 2 and any(
                int(z_sub[nb]) in _METAL_CENTERS for nb in adj[c_idx] if nb != o_idx
            ):
                r0 = 1.145
        elif {zi, zj} == {6, 7}:
            c_idx, n_idx = (i, j) if zi == 6 else (j, i)
            if len(adj[n_idx]) == 1 and len(adj[c_idx]) == 2 and any(
                int(z_sub[nb]) in _METAL_CENTERS for nb in adj[c_idx] if nb != n_idx
            ):
                r0 = 1.160
        if r0 is None and types is not None:
            ti, tj = types[i], types[j]
            bk = f"{ti}-{tj}" if ti <= tj else f"{tj}-{ti}"
            r0 = db["r0_by_bond_type"].get(bk)
            if r0 is None and ti in _UNSAT_TYPES and tj in _UNSAT_TYPES:
                is_triple = (
                    (len(adj[i]) == 1 and len(adj[j]) == 1)
                    or (ti in _LINEAR_SP_TYPES and len(adj[i]) == 1 and len(adj[j]) <= 2)
                    or (tj in _LINEAR_SP_TYPES and len(adj[j]) == 1 and len(adj[i]) <= 2)
                )
                if is_triple and zi in _R_COV3 and zj in _R_COV3:
                    r0 = _R_COV3[zi] + _R_COV3[zj]
                elif zi in _R_COV2 and zj in _R_COV2:
                    r0 = _R_COV2[zi] + _R_COV2[zj]
        if r0 is None:
            # Terminal metal-oxo (M=O) and polar metal-fluoride (M-F) multiple-bond / ionic contraction
            if (zi in _METAL_CENTERS and zj == 8 and len(adj[j]) == 1) or (
                zj in _METAL_CENTERS and zi == 8 and len(adj[i]) == 1
            ):
                r0 = 0.81 * (_COV_SHELLFF.get(zi, 1.45) + _COV_SHELLFF.get(zj, 0.66))
            elif (zi in _METAL_CENTERS and zj == 9 and len(adj[j]) == 1) or (
                zj in _METAL_CENTERS and zi == 9 and len(adj[i]) == 1
            ):
                r0 = 0.86 * (_COV_SHELLFF.get(zi, 1.45) + _COV_SHELLFF.get(zj, 0.57))
        if r0 is None:
            ek = f"{min(zi, zj)}-{max(zi, zj)}"
            r0 = db["r0_by_elements"].get(ek)
        if r0 is None:
            r0 = 0.97 * (_COV_SHELLFF.get(zi, 0.76) + _COV_SHELLFF.get(zj, 0.76))
        bond_targets.append((i, j, float(r0)))

    angle_targets: list[tuple[int, int, int, float, float, bool]] = []
    improper_centres: list[tuple[int, int, int, int]] = []
    for j in range(n):
        nbs = adj[j]
        deg = len(nbs)
        if deg < 2:
            continue
        small_ring = _in_small_ring(n, adj, j, max_ring=5)
        tj = types[j] if types is not None else ""
        local_angles: list[list] = []
        n_small_angles = 0
        for a_idx in range(deg):
            for c_idx in range(a_idx + 1, deg):
                i, k = nbs[a_idx], nbs[c_idx]
                th0 = None
                zj = int(z_sub[j])
                if types is not None and zj not in _METAL_CENTERS:
                    ti, tk = types[i], types[k]
                    ak = f"{ti}-{tj}-{tk}" if ti <= tk else f"{tk}-{tj}-{ti}"
                    th0 = db["theta0_by_angle_type"].get(ak)
                    if th0 is None:
                        th0 = db["theta0_by_center_type"].get(tj)
                if th0 is None:
                    if zj in _METAL_CENTERS:
                        u = pos_sub[i] - pos_sub[j]
                        v = pos_sub[k] - pos_sub[j]
                        nu = float(np.linalg.norm(u))
                        nv = float(np.linalg.norm(v))
                        ang_in = math.acos(max(-1.0, min(1.0, float(np.dot(u, v)) / max(nu * nv, 1.0e-12))))
                        if deg == 2:
                            th0 = math.pi if ang_in >= math.radians(150.0) else 1.910633
                        elif deg == 3:
                            th0 = 2.0 * math.pi / 3.0
                        elif deg == 4:
                            has_trans = False
                            for a2 in range(deg):
                                for c2 in range(a2 + 1, deg):
                                    u2 = pos_sub[nbs[a2]] - pos_sub[j]
                                    v2 = pos_sub[nbs[c2]] - pos_sub[j]
                                    c_val = float(np.dot(u2, v2)) / max(
                                        float(np.linalg.norm(u2) * np.linalg.norm(v2)), 1.0e-12
                                    )
                                    if c_val <= math.cos(math.radians(150.0)):
                                        has_trans = True
                                        break
                                if has_trans:
                                    break
                            if has_trans:
                                th0 = math.pi if ang_in >= math.radians(150.0) else 0.5 * math.pi
                            else:
                                th0 = 1.910633
                        elif deg in (5, 6):
                            if ang_in >= math.radians(150.0):
                                th0 = math.pi
                            elif deg == 5 and ang_in >= math.radians(110.0):
                                th0 = 2.0 * math.pi / 3.0
                            else:
                                th0 = 0.5 * math.pi
                        else:
                            th0 = max(math.radians(35.0), min(math.pi, ang_in))
                    elif deg == 2 and (tj in _LINEAR_SP_TYPES or zj in (6, 7)):
                        th0 = math.pi if tj in _LINEAR_SP_TYPES else 1.910633
                    elif deg == 3 and tj in _PLANAR_SP2_TYPES:
                        th0 = 2.0 * math.pi / 3.0
                    else:
                        th0 = 1.910633
                is_lin = float(th0) >= math.radians(170.0)
                ring_sz = _smallest_ring_for_angle(adj, i, j, k)
                if ring_sz == 3:
                    th0 = math.radians(60.0)
                    is_lin = False
                    k_ang = 10.0
                    n_small_angles += 1
                elif ring_sz == 4:
                    th0 = math.radians(90.5)
                    is_lin = False
                    k_ang = 8.0
                    n_small_angles += 1
                elif ring_sz == 5:
                    th0 = min(float(th0), math.radians(108.5))
                    k_ang = 3.0
                    n_small_angles += 1
                else:
                    k_ang = 2.5 if small_ring else 8.0
                local_angles.append([i, j, k, float(th0), k_ang, is_lin, ring_sz])

        if deg == 3 and tj in _PLANAR_SP2_TYPES:
            # Exempt non-aromatic bicyclic small-ring bridgeheads (e.g. beta-lactam/thiazolidine Nam in bpn)
            # where >= 2 angles are locked inside <= 5-membered rings so planarity (sum = 360 deg) is impossible.
            is_bridgehead = (n_small_angles >= 2) and (tj not in _AROMATIC_SP2_TYPES)
            if not is_bridgehead:
                if n_small_angles == 1:
                    # Exocyclic sp2 centre on a single 3/4/5-membered ring (e.g. beta-lactam / cyclobutanone C=O):
                    # open the two exocyclic angles symmetrically so the 3 target angles sum cleanly to 2*pi.
                    th_sum = sum(a[3] for a in local_angles)
                    if th_sum < 2.0 * math.pi - 1.0e-3:
                        deficit = 0.5 * (2.0 * math.pi - th_sum)
                        for a in local_angles:
                            if a[6] is None:
                                a[3] = min(math.radians(152.0), a[3] + deficit)
                th_sum_final = sum(a[3] for a in local_angles)
                if th_sum_final >= math.radians(352.0):
                    improper_centres.append((j, nbs[0], nbs[1], nbs[2]))

        for i, jc, k, th0_f, k_ang, is_lin, _rsz in local_angles:
            angle_targets.append((i, jc, k, th0_f, k_ang, is_lin))

    return bond_targets, angle_targets, improper_centres, adj


def _idealise_unseen(
    z_sub: np.ndarray,
    pos_sub: np.ndarray,
    bonds_sub: list[tuple[int, int]],
    fc_sub: np.ndarray,
) -> np.ndarray:
    """Tier-2 internal-coordinate idealisation for molecules outside the catalog."""
    n = len(z_sub)
    if n <= 1 or not bonds_sub:
        return pos_sub.copy()

    bond_targets, angle_targets, improper_centres, adj = _canonical_unseen_targets(
        z_sub, pos_sub, bonds_sub, fc_sub
    )

    # Dihedral tethering (up to 2 heavy-atom quadruples per internal bond) to keep conformer without twisting clashes
    dih_targets: list[tuple[int, int, int, int, float]] = []
    for j, k in bonds_sub:
        if len(adj[j]) < 2 or len(adj[k]) < 2:
            continue
        i_cands = sorted((a for a in adj[j] if a != k), key=lambda a: (int(z_sub[a]) == 1, a))
        l_cands = sorted((d for d in adj[k] if d != j), key=lambda a: (int(z_sub[a]) == 1, a))
        added = 0
        for i in i_cands[:2]:
            for l in l_cands[:2]:
                if i == l:
                    continue
                dg = _dihedral_val_grad(pos_sub, i, j, k, l)
                if dg is not None:
                    dih_targets.append((i, j, k, l, dg[0]))
                    added += 1
                    if added >= 2:
                        break
            if added >= 2:
                break

    return _solve_ic_lbfgs(
        n, pos_sub, bond_targets, angle_targets, improper_centres, dih_targets,
        z_sub=z_sub, bonds_sub=bonds_sub, adj_sub=adj,
        k_bond=65.0, k_imp=6.0, k_dih=0.14, k_clash=50.0, fmax=2.0e-4, max_steps=160,
    )


def _build_nb14p_clash_targets(
    n: int,
    z_sub: np.ndarray,
    pos_sub: np.ndarray,
    adj_sub: tuple[tuple[int, ...], ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Candidate 1-4+ non-bonded pairs ``(u, v, r_min)`` preventing steric ring collapse / fake bonds."""
    iu, ju, d_in = _close_pairs(pos_sub, 6.5 if n > 250 else 1.0e9)
    if len(iu) == 0:
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, empty_i, np.empty(0, dtype=np.float64)

    # Filter out 1-2 bonded and 1-3 geminal pairs via fast integer pair hash
    excl: set[int] = set()
    for center in range(n):
        nbs = adj_sub[center]
        m = len(nbs)
        for a in nbs:
            lo, hi = (center, a) if center < a else (a, center)
            excl.add(lo * n + hi)
        for idx1 in range(m):
            a = nbs[idx1]
            for idx2 in range(idx1 + 1, m):
                b = nbs[idx2]
                lo, hi = (a, b) if a < b else (b, a)
                excl.add(lo * n + hi)

    keys = iu * n + ju
    keep = np.array([int(k) not in excl for k in keys.tolist()], dtype=bool)
    if not np.any(keep):
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, empty_i, np.empty(0, dtype=np.float64)
    iu = iu[keep]
    ju = ju[keep]
    d_in = d_in[keep]

    rcov = np.array([_COV_SHELLFF.get(int(zi), 0.76) for zi in z_sub], dtype=np.float64)
    r_sum = rcov[iu] + rcov[ju]
    r_min = np.maximum(1.34 * r_sum, np.minimum(1.45 * r_sum, 0.98 * d_in))
    # Only keep pairs within 3.0 A of their clash wall so large systems evaluate in O(N)
    near_wall = d_in < (r_min + 3.0)
    return iu[near_wall], ju[near_wall], r_min[near_wall]


def _solve_ic_lbfgs(
    n: int,
    pos_sub: np.ndarray,
    bond_targets: list[tuple[int, int, float]],
    angle_targets: list[tuple[int, int, int, float, float, bool]],
    improper_centres: list[tuple[int, int, int, int]],
    dih_targets: list[tuple[int, int, int, int, float]],
    z_sub: np.ndarray | None = None,
    bonds_sub: list[tuple[int, int]] | None = None,
    adj_sub: tuple[tuple[int, ...], ...] | None = None,
    k_bond: float = 60.0,
    k_imp: float = 6.0,
    k_dih: float = 0.08,
    k_clash: float = 50.0,
    fmax: float = 2.0e-4,
    max_steps: int = 160,
) -> np.ndarray:
    """Fully vectorised NumPy internal-coordinate L-BFGS solver with non-bonded clash protection."""
    # Pre-pack bond arrays
    if bond_targets:
        b_i = np.array([t[0] for t in bond_targets], dtype=np.int64)
        b_j = np.array([t[1] for t in bond_targets], dtype=np.int64)
        b_r0 = np.array([t[2] for t in bond_targets], dtype=np.float64)
    else:
        b_i = b_j = np.empty(0, dtype=np.int64)
        b_r0 = np.empty(0, dtype=np.float64)

    # Pre-pack angle arrays
    if angle_targets:
        a_i = np.array([t[0] for t in angle_targets], dtype=np.int64)
        a_j = np.array([t[1] for t in angle_targets], dtype=np.int64)
        a_k = np.array([t[2] for t in angle_targets], dtype=np.int64)
        a_th0 = np.array([t[3] for t in angle_targets], dtype=np.float64)
        a_kang = np.array([t[4] for t in angle_targets], dtype=np.float64)
        a_lin = np.array([t[5] for t in angle_targets], dtype=bool)
        a_c0 = np.cos(a_th0)
        a_s0 = np.maximum(np.sin(a_th0), 0.15)
        a_kc = a_kang / (a_s0 * a_s0)
    else:
        a_i = a_j = a_k = np.empty(0, dtype=np.int64)
        a_kang = a_c0 = a_kc = np.empty(0, dtype=np.float64)
        a_lin = np.empty(0, dtype=bool)

    # Pre-pack improper arrays
    if improper_centres:
        imp_c = np.array([t[0] for t in improper_centres], dtype=np.int64)
        imp_a = np.array([t[1] for t in improper_centres], dtype=np.int64)
        imp_b = np.array([t[2] for t in improper_centres], dtype=np.int64)
        imp_d = np.array([t[3] for t in improper_centres], dtype=np.int64)
    else:
        imp_c = imp_a = imp_b = imp_d = np.empty(0, dtype=np.int64)

    # Pre-pack dihedral arrays
    if dih_targets:
        d_i = np.array([t[0] for t in dih_targets], dtype=np.int64)
        d_j = np.array([t[1] for t in dih_targets], dtype=np.int64)
        d_k = np.array([t[2] for t in dih_targets], dtype=np.int64)
        d_l = np.array([t[3] for t in dih_targets], dtype=np.int64)
        d_phi0 = np.array([t[4] for t in dih_targets], dtype=np.float64)
    else:
        d_i = d_j = d_k = d_l = np.empty(0, dtype=np.int64)
        d_phi0 = np.empty(0, dtype=np.float64)

    # Pre-pack 1-4+ non-bonded clash guard arrays
    if z_sub is not None and adj_sub is not None and k_clash > 0.0:
        nb_u, nb_v, nb_rmin = _build_nb14p_clash_targets(n, z_sub, pos_sub, adj_sub)
    else:
        nb_u = nb_v = np.empty(0, dtype=np.int64)
        nb_rmin = np.empty(0, dtype=np.float64)

    def run_pass(kb: float, ki: float, kd: float, kc_nb: float) -> np.ndarray:
        def eval_ic(x: np.ndarray) -> dict:
            p = x.reshape(n, 3)
            e = 0.0
            g = np.zeros((n, 3), dtype=np.float64)

            if len(b_i):
                d_vec = p[b_i] - p[b_j]
                r = np.maximum(np.linalg.norm(d_vec, axis=1), 1.0e-8)
                dr = r - b_r0
                e += 0.5 * kb * float(np.dot(dr, dr))
                gv = ((kb * dr / r)[:, None]) * d_vec
                np.add.at(g, b_i, gv)
                np.add.at(g, b_j, -gv)

            if len(a_i):
                u = p[a_i] - p[a_j]
                v = p[a_k] - p[a_j]
                ru = np.maximum(np.linalg.norm(u, axis=1), 1.0e-8)
                rv = np.maximum(np.linalg.norm(v, axis=1), 1.0e-8)
                c = np.clip(np.einsum("ij,ij->i", u, v) / (ru * rv), -1.0, 1.0)
                dc = c - a_c0
                e_nonlin = 0.5 * a_kc * dc * dc
                e_lin = a_kang * (1.0 + c)
                e += float(np.sum(np.where(a_lin, e_lin, e_nonlin)))
                de_dc = np.where(a_lin, a_kang, a_kc * dc)
                inv_rurv = 1.0 / (ru * rv)
                gi = de_dc[:, None] * (v * inv_rurv[:, None] - (c / (ru * ru))[:, None] * u)
                gk = de_dc[:, None] * (u * inv_rurv[:, None] - (c / (rv * rv))[:, None] * v)
                np.add.at(g, a_i, gi)
                np.add.at(g, a_k, gk)
                np.add.at(g, a_j, -(gi + gk))

            if len(imp_c):
                da = p[imp_a] - p[imp_c]
                db_v = p[imp_b] - p[imp_c]
                dc_v = p[imp_d] - p[imp_c]
                la = np.maximum(np.linalg.norm(da, axis=1), 1.0e-8)
                lb = np.maximum(np.linalg.norm(db_v, axis=1), 1.0e-8)
                lc = np.maximum(np.linalg.norm(dc_v, axis=1), 1.0e-8)
                ua = da / la[:, None]
                ub = db_v / lb[:, None]
                uc = dc_v / lc[:, None]
                axb = np.cross(ua, ub)
                s = np.einsum("ij,ij->i", axb, uc)
                e += 0.5 * ki * float(np.dot(s, s))
                de_ds = ki * s
                bxc = np.cross(ub, uc)
                cxa = np.cross(uc, ua)
                ga = (de_ds / la)[:, None] * (bxc - np.einsum("ij,ij->i", bxc, ua)[:, None] * ua)
                gb = (de_ds / lb)[:, None] * (cxa - np.einsum("ij,ij->i", cxa, ub)[:, None] * ub)
                gd = (de_ds / lc)[:, None] * (axb - np.einsum("ij,ij->i", axb, uc)[:, None] * uc)
                np.add.at(g, imp_a, ga)
                np.add.at(g, imp_b, gb)
                np.add.at(g, imp_d, gd)
                np.add.at(g, imp_c, -(ga + gb + gd))

            if len(d_i):
                b1 = p[d_j] - p[d_i]
                b2 = p[d_k] - p[d_j]
                b3 = p[d_l] - p[d_k]
                m_v = np.cross(b1, b2)
                n_v = np.cross(b2, b3)
                m2 = np.einsum("ij,ij->i", m_v, m_v)
                n2 = np.einsum("ij,ij->i", n_v, n_v)
                b22 = np.einsum("ij,ij->i", b2, b2)
                valid = (b22 >= 1.0e-16) & (m2 > 1.0e-14 * b22) & (n2 > 1.0e-14 * b22)
                if np.any(valid):
                    b1v, b2v, b3v = b1[valid], b2[valid], b3[valid]
                    mv, nv = m_v[valid], n_v[valid]
                    m2v, n2v, b22v = m2[valid], n2[valid], b22[valid]
                    b2n = np.sqrt(b22v)
                    phi = np.arctan2(b2n * np.einsum("ij,ij->i", b1v, nv), np.einsum("ij,ij->i", mv, nv))
                    dphi = phi - d_phi0[valid]
                    e += kd * float(np.sum(1.0 - np.cos(dphi)))
                    de_dphi = (kd * np.sin(dphi))[:, None]
                    gi = (-b2n / m2v)[:, None] * mv
                    gl = (b2n / n2v)[:, None] * nv
                    s1 = (np.einsum("ij,ij->i", b1v, b2v) / b22v)[:, None]
                    s3 = (np.einsum("ij,ij->i", b3v, b2v) / b22v)[:, None]
                    gj = -(1.0 + s1) * gi + s3 * gl
                    gk = s1 * gi - (1.0 + s3) * gl
                    np.add.at(g, d_i[valid], de_dphi * gi)
                    np.add.at(g, d_j[valid], de_dphi * gj)
                    np.add.at(g, d_k[valid], de_dphi * gk)
                    np.add.at(g, d_l[valid], de_dphi * gl)

            if len(nb_u) and kc_nb > 0.0:
                d_nb = p[nb_u] - p[nb_v]
                r_nb = np.maximum(np.linalg.norm(d_nb, axis=1), 1.0e-6)
                pen = nb_rmin - r_nb
                hit = pen > 0.0
                if np.any(hit):
                    pen_h = pen[hit]
                    e += 0.5 * kc_nb * float(np.dot(pen_h, pen_h))
                    gv_nb = ((-kc_nb * pen_h / r_nb[hit])[:, None]) * d_nb[hit]
                    np.add.at(g, nb_u[hit], gv_nb)
                    np.add.at(g, nb_v[hit], -gv_nb)

            return {"energy": e, "forces": -g}

        res = optim.lbfgs(eval_ic, pos_sub, fmax=fmax, max_steps=max_steps, maxstep=0.15)
        ideal_p = np.asarray(res["pos"], dtype=np.float64).reshape(n, 3)
        r_so3, t_so3, _ = _o3_procrustes(ideal_p, pos_sub, allow_reflection=False)
        return ideal_p @ r_so3 + t_so3

    aligned = run_pass(k_bond, k_imp, k_dih, k_clash)
    if z_sub is not None and bonds_sub is not None:
        if shellff_bonds(z_sub, aligned) != bonds_sub:
            aligned = run_pass(k_bond, k_imp, max(k_dih, 0.45), max(k_clash, 150.0))
    return aligned


def _resolve_fragment(z_sub: np.ndarray, pos_sub: np.ndarray, fc_sub: np.ndarray) -> np.ndarray:
    if len(z_sub) <= 1:
        return pos_sub.copy()
    bonds_sub = shellff_bonds(z_sub, pos_sub)
    if not bonds_sub:
        return pos_sub.copy()
    frag_q = int(round(float(fc_sub.sum())))
    matched = _match_catalog(z_sub, pos_sub, bonds_sub, frag_q)
    if matched is not None:
        return matched
    return _idealise_unseen(z_sub, pos_sub, bonds_sub, fc_sub)


def resolve_reference_positions(
    z,
    pos,
    fragment_ids,
    formal_charges,
    spacing: float = 60.0,
) -> np.ndarray:
    """Resolve isolated equilibrium ``ref_pos`` for every covalent fragment of ``(z, pos)``."""
    z_a = np.asarray(z, dtype=np.int64)
    pos_a = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    frag_a = np.asarray(fragment_ids, dtype=np.int64)
    fc_a = np.asarray(formal_charges, dtype=np.float64)

    unique_frags = sorted(int(f) for f in np.unique(frag_a))
    n_frag = len(unique_frags)
    out = np.empty_like(pos_a)

    for rank, fid in enumerate(unique_frags):
        idx = np.flatnonzero(frag_a == fid)
        resolved = _resolve_fragment(z_a[idx], pos_a[idx], fc_a[idx])
        if n_frag > 1:
            resolved = (resolved - resolved.mean(axis=0)) + np.array([spacing * rank, 0.0, 0.0])
        out[idx] = resolved
    return out


def resolve_model_reference(
    z,
    pos,
    fragment_ids,
    formal_charges,
    spacing: float = 60.0,
) -> tuple[np.ndarray, list[tuple[int, int, float]], list[tuple[int, int, int, float]]]:
    """Resolve conformer-invariant model reference ``(ref_pos, graph_bonds, graph_angles)``.

    * Rigid Tier-1 catalog fragments use their exact OrbMol-v2 3D template (no graph override).
    * Flexible Tier-1 catalog fragments (having rotatable heavy-atom dihedrals) use WL-orbit-averaged
      OrbMol-v2 bond lengths and angles via ``GraphReference`` so every conformer shares a single
      exact PES and preserves molecular symmetry (e.g. ``C2h`` anti-1,2-dichloroethane).
    * Tier-2 unseen fragments use canonical typed + ring-size ``GraphReference`` targets directly,
      giving exact single-PES conformer consistency without L-BFGS setup overhead.
    """
    z_a = np.asarray(z, dtype=np.int64)
    pos_a = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    frag_a = np.asarray(fragment_ids, dtype=np.int64)
    fc_a = np.asarray(formal_charges, dtype=np.float64)

    unique_frags = sorted(int(f) for f in np.unique(frag_a))
    n_frag = len(unique_frags)
    out = np.empty_like(pos_a)
    graph_bonds: list[tuple[int, int, float]] = []
    graph_angles: list[tuple[int, int, int, float]] = []

    cursor_x = 0.0
    for rank, fid in enumerate(unique_frags):
        idx = np.flatnonzero(frag_a == fid)
        z_sub, pos_sub, fc_sub = z_a[idx], pos_a[idx], fc_a[idx]
        if len(z_sub) <= 1:
            resolved = pos_sub.copy()
        else:
            bonds_sub = shellff_bonds(z_sub, pos_sub)
            if not bonds_sub:
                resolved = pos_sub.copy()
            else:
                frag_q = int(round(float(fc_sub.sum())))
                hit = _match_catalog_raw(z_sub, pos_sub, bonds_sub, frag_q)
                if hit is not None:
                    best_out, best_tmpl, best_pi_arr, adj_sub = hit
                    if _has_rotatable_heavy_torsion(z_sub, bonds_sub, adj_sub):
                        b_t, a_t = _catalog_orbit_graph_targets(best_tmpl, best_pi_arr)
                        for i, j, r0 in b_t:
                            graph_bonds.append((int(idx[i]), int(idx[j]), float(r0)))
                        for i, j, k, th0 in a_t:
                            graph_angles.append((int(idx[i]), int(idx[j]), int(idx[k]), float(th0)))
                        resolved = pos_sub.copy()
                    else:
                        resolved = best_out
                else:
                    b_t, a_t, _, _ = _canonical_unseen_targets(z_sub, pos_sub, bonds_sub, fc_sub)
                    for i, j, r0 in b_t:
                        graph_bonds.append((int(idx[i]), int(idx[j]), float(r0)))
                    for i, j, k, th0, _, _ in a_t:
                        graph_angles.append((int(idx[i]), int(idx[j]), int(idx[k]), float(th0)))
                    resolved = pos_sub.copy()
        if n_frag > 1:
            centered = resolved - resolved.mean(axis=0)
            min_x = float(centered[:, 0].min())
            max_x = float(centered[:, 0].max())
            shift_x = 0.0 if rank == 0 else max(spacing * rank, cursor_x - min_x + 30.0)
            resolved = centered + np.array([shift_x, 0.0, 0.0])
            cursor_x = shift_x + max_x
        out[idx] = resolved
    return out, graph_bonds, graph_angles


def resolve_single_fragment(z, pos, charge: int = 0, fragment_ids=None, formal_charges=None) -> np.ndarray:
    """Resolve ``pos`` preserving every fragment's original centroid and orientation."""
    from .engines.shellff import prepare_topology

    z_a = np.asarray(z, dtype=np.int64)
    pos_a = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    frag_a, fc_a = prepare_topology(z_a, pos_a, charge, fragment_ids, formal_charges)
    out = np.empty_like(pos_a)
    for fid in sorted(int(f) for f in np.unique(frag_a)):
        idx = np.flatnonzero(frag_a == fid)
        out[idx] = _resolve_fragment(z_a[idx], pos_a[idx], fc_a[idx])
    return out
