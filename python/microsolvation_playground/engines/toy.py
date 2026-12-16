"""Harmonic toy engine: analytic energy/forces/dipole, used by tests and for UI checks.

E = sum_bonds k/2 (r - r0)^2 + sum_13 k13/2 (r - r0)^2 + sum_linear kb/2 |r_i + r_k - 2 r_j|^2
Dipole = sum q_i r_i with fixed charges. Reference geometry is the setup geometry, so it is a
minimum by construction. Explicit term lists can be passed for exact test cases.
"""
from __future__ import annotations

import numpy as np

from .. import chem
from .base import Engine

_CHI = {1: 2.20, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98, 15: 2.19, 16: 2.58, 17: 3.16, 35: 2.96, 53: 2.66}


class ToyEngine(Engine):
    name = "toy"

    def __init__(self, device: str = "cpu", springs=None, linear_bends=None, charges=None,
                 k_bond: float = 30.0, k_13: float = 5.0, k_lin: float = 3.0):
        self.device = device
        self._springs = springs          # list of (i, j, k, r0)
        self._lin = linear_bends         # list of (i, j, k, kb) with j the centre
        self._q = charges
        self.k_bond, self.k_13, self.k_lin = k_bond, k_13, k_lin

    def setup(self, z, pos, charge=0, spin=1, fragment_ids=None, formal_charges=None, **_ignored):
        super().setup(z, pos, charge, spin, fragment_ids, formal_charges)
        pos = np.asarray(pos, dtype=np.float64)
        n = len(pos)
        if self._springs is None:
            b = chem.bonds(self.z, pos)
            adj = [[] for _ in range(n)]
            for i, j in b:
                adj[i].append(j)
                adj[j].append(i)
            springs = [(i, j, self.k_bond, float(np.linalg.norm(pos[i] - pos[j]))) for i, j in b]
            lin = []
            seen = set(b)
            for c in range(n):
                for a in adj[c]:
                    for d in adj[c]:
                        if a < d:
                            u, v = pos[a] - pos[c], pos[d] - pos[c]
                            cosang = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
                            if cosang < -0.985:
                                lin.append((a, c, d, self.k_lin))
                            elif (a, d) not in seen:
                                seen.add((a, d))
                                springs.append((a, d, self.k_13, float(np.linalg.norm(pos[a] - pos[d]))))
            self._springs, self._lin = springs, lin
        self._lin = self._lin or []
        if self._q is None:
            chi = np.array([_CHI.get(int(k), 2.5) for k in self.z])
            q = 0.25 * (chi.mean() - chi)
            self._q = q + (self.charge - q.sum()) / n
        self._q = np.asarray(self._q, dtype=np.float64)
        return self

    def compute(self, pos) -> dict:
        pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
        e = 0.0
        f = np.zeros_like(pos)
        for i, j, k, r0 in self._springs:
            d = pos[i] - pos[j]
            r = np.linalg.norm(d)
            e += 0.5 * k * (r - r0) ** 2
            g = k * (r - r0) * d / r
            f[i] -= g
            f[j] += g
        for i, j, k, kb in self._lin:
            s = pos[i] + pos[k] - 2.0 * pos[j]
            e += 0.5 * kb * s @ s
            f[i] -= kb * s
            f[k] -= kb * s
            f[j] += 2.0 * kb * s
        return {"energy": float(e), "forces": f, "charges": self._q.copy(),
                "dipole": self.point_dipole(self._q, pos)}
