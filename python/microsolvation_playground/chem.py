"""Elements, XYZ input/output, bond perception, fragments and a formal-charge guess.

Pure numpy; used by the server (structure parsing) and by the worker (engine setup).
"""
from __future__ import annotations

import re

import numpy as np

SYMBOLS = [
    "X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
]
Z_OF = {s.lower(): i for i, s in enumerate(SYMBOLS) if i > 0}

# IUPAC standard atomic weights (abridged, amu)
MASSES = [
    0.0, 1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.180, 22.990,
    24.305, 26.982, 28.085, 30.974, 32.06, 35.45, 39.948, 39.098, 40.078, 44.956, 47.867, 50.942,
    51.996, 54.938, 55.845, 58.933, 58.693, 63.546, 65.38, 69.723, 72.630, 74.922, 78.971, 79.904,
    83.798, 85.468, 87.62, 88.906, 91.224, 92.906, 95.95, 97.0, 101.07, 102.91, 106.42, 107.87,
    112.41, 114.82, 118.71, 121.76, 127.60, 126.90, 131.29, 132.91, 137.33, 138.91, 140.12, 140.91,
    144.24, 145.0, 150.36, 151.96, 157.25, 158.93, 162.50, 164.93, 167.26, 168.93, 173.05, 174.97,
    178.49, 180.95, 183.84, 186.21, 190.23, 192.22, 195.08, 196.97, 200.59, 204.38, 207.2, 208.98,
    209.0, 210.0, 222.0,
]

# Cordero et al. 2008 covalent radii (Angstrom), full periodic table Z = 1..86 (H..Rn)
_COV = {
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
METALS = {3, 4, 11, 12, 13, 19, 20} | set(range(21, 32)) | set(range(37, 51)) | set(range(55, 85))
# typical neutral valences used by the formal-charge guess
_VALENCE = {1: 1, 5: 3, 6: 4, 7: 3, 8: 2, 9: 1, 14: 4, 15: 3, 16: 2, 17: 1, 34: 2, 35: 1, 53: 1}


class StructureError(ValueError):
    pass


def covalent_radius(z: int) -> float:
    return _COV.get(int(z), 1.5)


def symbol_to_z(sym: str) -> int:
    s = sym.strip()
    if s.isdigit():
        z = int(s)
        if 0 < z < len(SYMBOLS):
            return z
    m = re.match(r"([A-Za-z]{1,2})", s)
    if m:
        key = m.group(1).lower()
        if key in Z_OF:
            return Z_OF[key]
        if key[:1] in Z_OF:  # labels like "C1", "Ca" handled above; "CA" etc fall back to first letter
            return Z_OF[key[:1]]
    raise StructureError(f"unknown element symbol {sym!r}")


def parse_xyz(text: str) -> dict:
    """Parse XYZ text: standard (count, comment, atoms) or bare 'El x y z' lines.

    Multi-frame files: the first frame is used. Returns {z, symbols, pos, comment, charge?}.
    """
    lines = [ln.rstrip() for ln in text.strip().splitlines()]
    if not lines:
        raise StructureError("empty structure")
    comment = ""
    first = lines[0].split()
    if len(first) == 1 and first[0].isdigit():
        n = int(first[0])
        comment = lines[1] if len(lines) > 1 else ""
        body = lines[2:2 + n]
        if len(body) < n:
            raise StructureError(f"XYZ header says {n} atoms but only {len(body)} lines follow")
    else:
        body = [ln for ln in lines if ln.strip()]
    z, pos = [], []
    for i, ln in enumerate(body):
        parts = ln.replace(",", " ").split()
        if len(parts) < 4:
            raise StructureError(f"atom line {i + 1}: expected 'El x y z', got {ln!r}")
        z.append(symbol_to_z(parts[0]))
        try:
            pos.append([float(parts[1]), float(parts[2]), float(parts[3])])
        except ValueError as exc:
            raise StructureError(f"atom line {i + 1}: bad coordinates in {ln!r}") from exc
    if not z:
        raise StructureError("no atoms found")
    pos_a = np.asarray(pos, dtype=np.float64)
    if not np.all(np.isfinite(pos_a)):
        raise StructureError("non-finite coordinates")
    out = {"z": np.asarray(z, dtype=np.int64), "symbols": [SYMBOLS[k] for k in z], "pos": pos_a,
           "comment": comment}
    m = re.search(r"\bcharge\s*=\s*(-?\d+)", comment, re.I)
    if m:
        out["charge"] = int(m.group(1))
    m = re.search(r"\b(?:spin|mult(?:iplicity)?)\s*=\s*(\d+)", comment, re.I)
    if m:
        out["spin"] = int(m.group(1))
    return out


def write_xyz(z, pos, comment: str = "") -> str:
    pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    lines = [str(len(pos)), comment.replace("\n", " ")]
    for zi, p in zip(z, pos):
        lines.append(f"{SYMBOLS[int(zi)]:<2s} {p[0]:14.8f} {p[1]:14.8f} {p[2]:14.8f}")
    return "\n".join(lines) + "\n"


def masses(z) -> np.ndarray:
    return np.array([MASSES[int(k)] for k in z], dtype=np.float64)


def bonds(z, pos, scale: float = 1.2) -> list[tuple[int, int]]:
    """Covalent bonds: d < scale * (r_i + r_j); metal contacts are kept (callers may drop them)."""
    pos = np.asarray(pos, dtype=np.float64)
    n = len(pos)
    if n < 2:
        return []
    r = np.array([covalent_radius(k) for k in z])
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    lim = scale * (r[:, None] + r[None, :])
    iu, ju = np.where(np.triu(d < lim, 1))
    return [(int(i), int(j)) for i, j in zip(iu, ju)]


def fragments(z, pos) -> np.ndarray:
    """Connected components of the covalent bond graph (metal-ligand contacts ignored)."""
    n = len(z)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in bonds(z, pos):
        if int(z[i]) in METALS or int(z[j]) in METALS:
            continue
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
    roots, ids = {}, np.zeros(n, dtype=np.int64)
    for i in range(n):
        ids[i] = roots.setdefault(find(i), len(roots))
    return ids


def guess_formal_charges(z, pos, total_charge: int = 0) -> tuple[np.ndarray, list[str]]:
    """Per-atom integer formal charges from valence counting, forced to sum to ``total_charge``.

    Heuristic only (no bond orders): isolated alkali/alkaline-earth ions get their usual charge,
    halide ions -1, an O/S with one heavy neighbour and no H next to a carbon that already has
    another such O (carboxylate, nitro-like) gets -1, a 4-connected N gets +1. Any remainder is
    put on the most suitable atom of the largest fragment. Returns (charges, notes).
    """
    z = np.asarray(z)
    n = len(z)
    fc = np.zeros(n, dtype=np.int64)
    notes: list[str] = []
    adj = [[] for _ in range(n)]
    for i, j in bonds(z, pos):
        if int(z[i]) in METALS or int(z[j]) in METALS:
            continue
        adj[i].append(j)
        adj[j].append(i)
    for i in range(n):
        zi, deg = int(z[i]), len(adj[i])
        if deg == 0:
            if zi in (3, 11, 19, 37, 55):
                fc[i] = 1
            elif zi in (4, 12, 20, 30, 38, 56):
                fc[i] = 2
            elif zi in (9, 17, 35, 53):
                fc[i] = -1
        elif zi == 7 and deg == 4:
            fc[i] = 1
        elif zi == 8 and deg == 3:
            fc[i] = 1
        elif zi in (8, 16) and deg == 1:
            nb = adj[i][0]
            if int(z[nb]) == 6:
                # carboxylate: carbon with two terminal O, three neighbours; only one O gets -1
                term_o = [k for k in adj[nb] if int(z[k]) in (8, 16) and len(adj[k]) == 1]
                if len(term_o) == 2 and len(adj[nb]) == 3 and i == max(term_o):
                    fc[i] = -1
            elif int(z[nb]) == 1 and zi == 8:
                fc[i] = -1  # hydroxide
    diff = int(total_charge) - int(fc.sum())
    if fc.any():
        notes.append(f"valence guess placed {int(np.count_nonzero(fc))} formal charge(s)")
    if diff != 0:
        frag = fragments(z, pos)
        sizes = np.bincount(frag)
        big = int(np.argmax(sizes))
        cand = [i for i in range(n) if frag[i] == big]

        def score(i):
            zi, deg = int(z[i]), len(adj[i])
            val = _VALENCE.get(zi, 0)
            if diff < 0:  # anion: prefer under-coordinated electronegative atoms
                return (zi in (8, 7, 16, 9, 17), val - deg, zi)
            return (zi == 7, deg - val, -zi)  # cation: prefer N, over-coordinated atoms
        best = max(cand, key=score)
        fc[best] += diff
        notes.append(f"remaining charge {diff:+d} placed on atom {best + 1} ({SYMBOLS[int(z[best])]})")
    return fc.astype(np.float64), notes


def describe(z, pos, total_charge: int = 0, spin: int | None = None) -> dict:
    """JSON-ready summary used by POST /api/structure."""
    z = np.asarray(z)
    pos = np.asarray(pos, dtype=np.float64)
    try:  # shellff's own rules when the Rust extension is importable
        import msp_core

        frag = np.asarray(msp_core.detect_fragments(z, pos), dtype=np.int64)
        fc = np.asarray(msp_core.formal_charges(z, pos, int(total_charge), frag), dtype=np.float64)
        notes = [f"formal charges from shellff typing on {int(np.count_nonzero(fc))} atom(s)"] if fc.any() else []
    except Exception:  # noqa: BLE001  (extension missing, or it rejects the structure)
        frag = fragments(z, pos)
        fc, notes = guess_formal_charges(z, pos, total_charge)
    n_elec = int(z.sum()) - int(total_charge)
    if spin is None:
        spin = 1 if n_elec % 2 == 0 else 2
    if (n_elec % 2 == 0) != (spin % 2 == 1):
        notes.append(f"spin multiplicity {spin} is inconsistent with {n_elec} electrons")
    formula: dict[str, int] = {}
    for k in z:
        formula[SYMBOLS[int(k)]] = formula.get(SYMBOLS[int(k)], 0) + 1
    order = sorted(formula, key=lambda s: (s != "C", s != "H", s))
    return {
        "n_atoms": int(len(z)),
        "symbols": [SYMBOLS[int(k)] for k in z],
        "z": [int(k) for k in z],
        "pos": pos.round(8).tolist(),
        "formula": "".join(f"{s}{formula[s] if formula[s] > 1 else ''}" for s in order),
        "charge": int(total_charge),
        "spin": int(spin),
        "fragment_ids": frag.tolist(),
        "n_fragments": int(frag.max()) + 1 if len(frag) else 0,
        "formal_charges": fc.tolist(),
        "bonds": bonds(z, pos),
        "notes": notes,
    }


def solute_mask(z, pos, fragment_ids=None) -> np.ndarray:
    """Solute = the fragment that contains atom 0 (microsolvation puts the solute first, fragment 0).

    Without ``fragment_ids`` the covalent fragments are used.
    """
    ids = np.asarray(fragment_ids if fragment_ids is not None else fragments(z, pos))
    return ids == ids[0]


def shell_atoms(z, pos, fragment_ids=None, cutoff: float = 3.5) -> np.ndarray:
    """Indices of the solute plus every other fragment with any atom within ``cutoff`` A of a solute atom."""
    pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    ids = np.asarray(fragment_ids if fragment_ids is not None else fragments(z, pos))
    sol = ids == ids[0]
    d = np.linalg.norm(pos[:, None, :] - pos[None, sol, :], axis=-1).min(axis=1)
    near = set(ids[(d <= cutoff) & ~sol].tolist())
    keep = sol | np.isin(ids, list(near))
    return np.flatnonzero(keep)
