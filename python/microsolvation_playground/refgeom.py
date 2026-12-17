"""Two-tier intramolecular reference-geometry resolver for ``shellff``.

``ShellffModel`` anchors each covalent fragment's bond equilibria ``r0``, angle equilibria
``theta0``, Urey-Bradley ``r0``, and isolated reference charges ``v0`` at ``ref_pos``. Passing an
unrelaxed input geometry directly as ``ref_pos`` would lock those equilibria to whatever distorted
bond lengths and angles the input happened to have.

When ``ref_pos`` is omitted (`None`), this module resolves each covalent fragment independently:

1. **Tier 1 (Exact catalog graph-isomorphism match)**: matches the fragment's covalent bond graph
   and integer formal charge against 206 OrbMol-v2-optimised reference molecules (catalog
   solvents/ions/solutes covering all 58/58 ``shellff-typing-1`` atom types) and aligns the matched template onto the input fragment via
   optimal ``O(3)`` Procrustes (handling arbitrary atom orderings and both enantiomers of chiral
   molecules).
2. **Tier 2 (Typed internal-coordinate idealisation for unseen molecules)**: types the fragment
   with ``shellff-typing-1`` (via ``msp_core``) and relaxes its bond lengths, bond angles, and
   conjugated ``sp2`` planar centres toward OrbMol-v2 typed equilibrium medians while gently
   tethering rotatable dihedrals so the input conformer is preserved.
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

# Exact shellff covalent radii (Angstrom) and bond tolerance from crates/msp-core/src/shellff/provisional.rs
_COV_SHELLFF = {
    1: 0.31, 3: 1.28, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57,
    11: 1.66, 15: 1.07, 16: 1.05, 17: 1.02, 19: 2.03, 35: 1.20,
}
_ALKALI = {3, 11, 19}
BOND_TOLERANCE = 1.3
_PLANAR_SP2_TYPES = frozenset({"B3", "C2", "Cco", "Car", "N2", "Nam", "Nar", "Nno2"})
_LINEAR_SP_TYPES = frozenset({"C1", "N1"})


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


def shellff_bonds(z: np.ndarray, pos: np.ndarray) -> list[tuple[int, int]]:
    """Covalent bonds within one fragment using the exact ``shellff`` rule."""
    n = len(z)
    if n < 2:
        return []
    out: list[tuple[int, int]] = []
    for i in range(n):
        zi = int(z[i])
        if zi in _ALKALI:
            continue
        ri = _COV_SHELLFF.get(zi, 1.5)
        for j in range(i + 1, n):
            zj = int(z[j])
            if zj in _ALKALI:
                continue
            rj = _COV_SHELLFF.get(zj, 1.5)
            d = float(np.linalg.norm(pos[i] - pos[j]))
            if d < BOND_TOLERANCE * (ri + rj):
                out.append((i, j))
    return out


def _adj_list(n: int, bonds) -> tuple[tuple[int, ...], ...]:
    adj: list[list[int]] = [[] for _ in range(n)]
    for i, j in bonds:
        adj[i].append(j)
        adj[j].append(i)
    return tuple(tuple(sorted(nb)) for nb in adj)


def _wl_colors(z, adj: tuple[tuple[int, ...], ...], rounds: int = 4) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Deterministic Weisfeiler-Lehman node labels invariant across isomorphic graphs."""
    # Note: to ensure canonical integer IDs across two separate graphs, hash structural tuples!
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
            # Molecule with 1 central polyvalent atom + 1 unique heavy/hetero leaf (e.g. CH3O- methoxide)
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
            # Keep non-oxygen m=2 groups (e.g. cis/trans amide -NH2) untouched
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
        # alpha = angle(axis_nb - center - leaf), so dot(d_vec, -u_hat) / r = cos(alpha)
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
    # Fallback for m >= 6: greedy + pairwise 2-opt refinement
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

    # Order core_t by fewest candidates, then BFS connectivity to prune immediately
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
    y_all = pos_sub[perms]  # (P, N, 3)
    y_mean = y_all.mean(axis=1, keepdims=True)
    y = y_all - y_mean
    h = np.einsum("ni,pnj->pij", x, y)
    u, _, vt = np.linalg.svd(h)
    r = np.einsum("pik,pkj->pij", u, vt)
    diff = np.einsum("ni,pij->pnj", x, r) - y
    rmsd = np.sqrt(np.mean(np.sum(diff * diff, axis=2), axis=1))
    best_idx = int(np.argmin(rmsd))
    best_pi = perms[best_idx]
    # Recompute with proper/improper tie-breaking so planar molecules prefer det=+1
    r_opt, t_opt, best_rmsd = _o3_procrustes(t_coords, pos_sub[best_pi], allow_reflection=True)
    aligned = t_coords @ r_opt + t_opt
    out = np.empty_like(pos_sub)
    out[best_pi] = aligned
    return out, best_rmsd


def _match_catalog(z_sub: np.ndarray, pos_sub: np.ndarray, bonds_sub: list[tuple[int, int]], frag_q: int) -> np.ndarray | None:
    """Return OrbMol-v2 reference coordinates mapped & aligned onto ``pos_sub``, or ``None``."""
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
        # Diatomic molecule (e.g. OH-, HCl, H2)
        for tmpl in wl_matches:
            perms = [p for p in itertools.permutations(range(n)) if all(int(tmpl.z[k]) == int(z_sub[p[k]]) for k in range(n))]
            if perms:
                out, _ = _batch_best_permutation(tmpl.coords, pos_sub, np.asarray(perms, dtype=np.int64))
                return out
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
                # Collinear / single-atom core (e.g. H2O, NH4+, BF4-, PF6-, CO2, ethane, methanol, MeCN):
                # enumerate exact leaf permutations in one vectorised SVD batch (<= 720 perms).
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
                        # Recover winning permutation
                        x_t = tmpl.coords - tmpl.coords.mean(axis=0)
                        y_all = pos_sub[perms_np]
                        y_c = y_all - y_all.mean(axis=1, keepdims=True)
                        u_b, _, vt_b = np.linalg.svd(np.einsum("ni,pnj->pij", x_t, y_c))
                        r_b = np.einsum("pik,pkj->pij", u_b, vt_b)
                        d_b = np.einsum("ni,pij->pnj", x_t, r_b) - y_c
                        best_pi_arr = perms_np[int(np.argmin(np.mean(np.sum(d_b * d_b, axis=2), axis=1)))]
                    continue

            # Non-collinear core (>= 3 non-collinear heavy atoms): test both det=+1 and det=-1 core frames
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
        if _has_distinct_conformer(z_sub, pos_sub, best_out, bonds_sub, adj_sub):
            return _transfer_template_internals_to_conformer(best_tmpl, best_pi_arr, z_sub, pos_sub, adj_sub)
    return best_out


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
    rotation (> 25 deg on any non-terminal heavy-atom dihedral, e.g. anti vs gauche 1,2-DCE)."""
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
    adj_sub: tuple[tuple[int, ...], ...],
) -> np.ndarray:
    """Transfer graph-orbit-averaged OrbMol bond lengths ``r0`` and angles ``theta0`` of ``tmpl``
    onto the user's conformer ``pos_sub`` while preserving ``pos_sub``'s dihedrals (snapping
    near-0 / near-180 deg dihedrals to exact symmetry)."""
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

    return _solve_ic_lbfgs(n, pos_sub, bond_targets, angle_targets, planar_centres_s, dih_targets,
                           k_bond=80.0, k_imp=8.0, k_dih=0.06, fmax=1.0e-5, max_steps=160)


def _smallest_ring_for_angle(adj: tuple[tuple[int, ...], ...], i: int, j: int, k: int) -> int | None:
    """Size (3, 4, or 5) of the smallest ring containing path ``i - j - k``, or ``None``."""
    # Shortest path from i to k avoiding vertex j: length L -> ring size L + 2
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
        from .engines.shellff import load_table

        frag0 = np.zeros(len(z_sub), dtype=np.int64)
        m = msp_core.ShellffModel(load_table(), z_sub, pos_sub, frag0, fc_sub)
        return list(m.atom_types) if m.atom_types is not None else None
    except Exception:  # noqa: BLE001
        return None


def _idealise_unseen(
    z_sub: np.ndarray,
    pos_sub: np.ndarray,
    bonds_sub: list[tuple[int, int]],
    fc_sub: np.ndarray,
) -> np.ndarray:
    """Tier-2 internal-coordinate idealisation for molecules outside the 206-molecule catalog."""
    n = len(z_sub)
    if n <= 1 or not bonds_sub:
        return pos_sub.copy()

    db = _load_db()
    adj = _adj_list(n, bonds_sub)
    types = _atom_types_for_unseen(z_sub, pos_sub, fc_sub)

    bond_targets: list[tuple[int, int, float]] = []
    for i, j in bonds_sub:
        r0 = None
        if types is not None:
            ti, tj = types[i], types[j]
            bk = f"{ti}-{tj}" if ti <= tj else f"{tj}-{ti}"
            r0 = db["r0_by_bond_type"].get(bk)
        if r0 is None:
            zi, zj = int(z_sub[i]), int(z_sub[j])
            ek = f"{min(zi, zj)}-{max(zi, zj)}"
            r0 = db["r0_by_elements"].get(ek)
        if r0 is None:
            r0 = 0.97 * (_COV_SHELLFF.get(int(z_sub[i]), 0.76) + _COV_SHELLFF.get(int(z_sub[j]), 0.76))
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
        if deg == 3 and tj in _PLANAR_SP2_TYPES:
            improper_centres.append((j, nbs[0], nbs[1], nbs[2]))
        for a_idx in range(deg):
            for c_idx in range(a_idx + 1, deg):
                i, k = nbs[a_idx], nbs[c_idx]
                th0 = None
                if types is not None:
                    ti, tk = types[i], types[k]
                    ak = f"{ti}-{tj}-{tk}" if ti <= tk else f"{tk}-{tj}-{ti}"
                    th0 = db["theta0_by_angle_type"].get(ak)
                    if th0 is None:
                        th0 = db["theta0_by_center_type"].get(tj)
                if th0 is None:
                    if deg == 2 and (tj in _LINEAR_SP_TYPES or int(z_sub[j]) in (6, 7)):
                        th0 = math.pi if tj in _LINEAR_SP_TYPES else 1.910633
                    elif deg == 3 and tj in _PLANAR_SP2_TYPES:
                        th0 = 2.0 * math.pi / 3.0
                    else:
                        th0 = 1.910633  # 109.47 deg
                is_lin = float(th0) >= math.radians(170.0)
                ring_sz = _smallest_ring_for_angle(adj, i, j, k)
                if ring_sz == 3:
                    th0 = math.radians(60.0)
                    is_lin = False
                    k_ang = 10.0
                elif ring_sz == 4:
                    th0 = math.radians(90.5)
                    is_lin = False
                    k_ang = 8.0
                elif ring_sz == 5:
                    th0 = min(float(th0), math.radians(108.5))
                    k_ang = 3.0
                else:
                    k_ang = 2.5 if small_ring else 8.0
                angle_targets.append((i, j, k, float(th0), k_ang, is_lin))

    # Light dihedral tether (one representative proper torsion per internal bond) to keep conformer
    dih_targets: list[tuple[int, int, int, int, float]] = []
    for j, k in bonds_sub:
        if len(adj[j]) < 2 or len(adj[k]) < 2:
            continue
        i_cands = [a for a in adj[j] if a != k]
        l_cands = [d for d in adj[k] if d != j and d != i_cands[0]]
        if not i_cands or not l_cands:
            continue
        i = min(i_cands, key=lambda a: (int(z_sub[a]) == 1, a))
        l = min(l_cands, key=lambda a: (int(z_sub[a]) == 1, a))
        if i == l:
            continue
        dg = _dihedral_val_grad(pos_sub, i, j, k, l)
        if dg is not None:
            dih_targets.append((i, j, k, l, dg[0]))

    return _solve_ic_lbfgs(n, pos_sub, bond_targets, angle_targets, improper_centres, dih_targets,
                           k_bond=60.0, k_imp=6.0, k_dih=0.08, fmax=1.0e-3, max_steps=100)


def _solve_ic_lbfgs(
    n: int,
    pos_sub: np.ndarray,
    bond_targets: list[tuple[int, int, float]],
    angle_targets: list[tuple[int, int, int, float, float, bool]],
    improper_centres: list[tuple[int, int, int, int]],
    dih_targets: list[tuple[int, int, int, int, float]],
    k_bond: float = 60.0,
    k_imp: float = 6.0,
    k_dih: float = 0.08,
    fmax: float = 1.0e-3,
    max_steps: int = 100,
) -> np.ndarray:
    def eval_ic(x: np.ndarray) -> dict:
        p = x.reshape(n, 3)
        e = 0.0
        g = np.zeros((n, 3), dtype=np.float64)
        for i, j, r0 in bond_targets:
            d = p[i] - p[j]
            r = max(float(np.linalg.norm(d)), 1.0e-8)
            dr = r - r0
            e += 0.5 * k_bond * dr * dr
            gv = (k_bond * dr / r) * d
            g[i] += gv
            g[j] -= gv
        for i, j, k, th0, k_ang, is_lin in angle_targets:
            u = p[i] - p[j]
            v = p[k] - p[j]
            ru = max(float(np.linalg.norm(u)), 1.0e-8)
            rv = max(float(np.linalg.norm(v)), 1.0e-8)
            c = max(-1.0, min(1.0, float(np.dot(u, v)) / (ru * rv)))
            if is_lin:
                e += k_ang * (1.0 + c)
                de_dc = k_ang
            else:
                s0 = max(math.sin(th0), 0.15)
                c0 = math.cos(th0)
                kc = k_ang / (s0 * s0)
                e += 0.5 * kc * (c - c0) * (c - c0)
                de_dc = kc * (c - c0)
            gi = de_dc * (v / (ru * rv) - c * u / (ru * ru))
            gk = de_dc * (u / (ru * rv) - c * v / (rv * rv))
            g[i] += gi
            g[k] += gk
            g[j] -= gi + gk
        for centre, a, b, c_at in improper_centres:
            da = p[a] - p[centre]
            db_v = p[b] - p[centre]
            dc = p[c_at] - p[centre]
            la = max(float(np.linalg.norm(da)), 1.0e-8)
            lb = max(float(np.linalg.norm(db_v)), 1.0e-8)
            lc = max(float(np.linalg.norm(dc)), 1.0e-8)
            ua, ub, uc = da / la, db_v / lb, dc / lc
            s = float(np.dot(np.cross(ua, ub), uc))
            e += 0.5 * k_imp * s * s
            de_ds = k_imp * s
            for atom, u_vec, length, dsu in (
                (a, ua, la, np.cross(ub, uc)),
                (b, ub, lb, np.cross(uc, ua)),
                (c_at, uc, lc, np.cross(ua, ub)),
            ):
                gv = de_ds * (dsu - float(np.dot(dsu, u_vec)) * u_vec) / length
                g[atom] += gv
                g[centre] -= gv
        for i, j, k, l, phi0 in dih_targets:
            dg = _dihedral_val_grad(p, i, j, k, l)
            if dg is None:
                continue
            phi, grads = dg
            e += k_dih * (1.0 - math.cos(phi - phi0))
            de_dphi = k_dih * math.sin(phi - phi0)
            for atom, ga in zip((i, j, k, l), grads):
                g[atom] += de_dphi * ga
        return {"energy": e, "forces": -g}

    res = optim.lbfgs(eval_ic, pos_sub, fmax=fmax, max_steps=max_steps, maxstep=0.15)
    ideal = np.asarray(res["pos"], dtype=np.float64).reshape(n, 3)
    r_so3, t_so3, _ = _o3_procrustes(ideal, pos_sub, allow_reflection=False)
    return ideal @ r_so3 + t_so3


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
    """Resolve isolated equilibrium ``ref_pos`` for every covalent fragment of ``(z, pos)``.

    Single-fragment systems stay aligned at the input fragment's centroid and orientation;
    multi-fragment systems place fragment ``k`` centred at ``[spacing * k, 0, 0]`` so fragments in
    ``ref_pos`` are always well-separated.
    """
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


def resolve_single_fragment(z, pos, charge: int = 0, fragment_ids=None, formal_charges=None) -> np.ndarray:
    """Resolve ``pos`` preserving every fragment's original centroid and orientation (used by
    ``microsolvate`` before docking solvents around the solute)."""
    from .engines.shellff import prepare_topology

    z_a = np.asarray(z, dtype=np.int64)
    pos_a = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    frag_a, fc_a = prepare_topology(z_a, pos_a, charge, fragment_ids, formal_charges)
    out = np.empty_like(pos_a)
    for fid in sorted(int(f) for f in np.unique(frag_a)):
        idx = np.flatnonzero(frag_a == fid)
        out[idx] = _resolve_fragment(z_a[idx], pos_a[idx], fc_a[idx])
    return out
