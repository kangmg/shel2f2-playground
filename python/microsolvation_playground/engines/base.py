"""Common engine interface (see DESIGN.md)."""
from __future__ import annotations

import numpy as np


class EngineUnavailable(RuntimeError):
    pass


class Engine:
    name = "base"
    label = "base"

    def setup(self, z, pos, charge: int = 0, spin: int = 1, fragment_ids=None, formal_charges=None, **_ignored):
        self.z = np.asarray(z, dtype=np.int64)
        self.charge = int(charge)
        self.spin = int(spin)
        self.fragment_ids = fragment_ids
        self.formal_charges = formal_charges
        return self

    def compute(self, pos) -> dict:  # energy, forces (N,3), dipole (3,), charges (N,) or None
        raise NotImplementedError

    @staticmethod
    def point_dipole(charges, pos):
        q = np.asarray(charges, dtype=np.float64).reshape(-1)
        return (q[:, None] * np.asarray(pos, dtype=np.float64)).sum(0)
