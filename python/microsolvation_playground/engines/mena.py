"""Mena-LAM through the ``mena-lab`` package (github.com/iatecoding/mena-lab).

Code Apache-2.0; weights CC-BY-4.0, downloaded to ~/.mena/models on first use (SHA-256 checked).
The ASE calculator's ``results`` carry ``charges`` (e) and ``dipole`` (e*A, about the origin,
including atomic dipoles); float64 is used so finite differences are clean.
"""
from __future__ import annotations

import numpy as np

from .base import Engine

DEFAULT_MODEL = "lam5-v1"   # Mena-LAM-s, the molecular model (charges, dipole, polarizability)


class MenaEngine(Engine):
    name = "mena"

    def __init__(self, device: str = "cpu", model: str = DEFAULT_MODEL, dtype: str = "float64"):
        from mena_app import calculator

        self.device = device
        self.model_id = model
        self.calc = calculator(model, device=device, dtype=dtype)

    def setup(self, z, pos, charge=0, spin=1, fragment_ids=None, formal_charges=None, **_ignored):
        from ase import Atoms

        super().setup(z, pos, charge, spin, fragment_ids, formal_charges)
        self.atoms = Atoms(numbers=self.z, positions=np.asarray(pos, dtype=np.float64))
        self.atoms.info["charge"] = int(charge)
        self.atoms.info["spin"] = int(spin)
        self.atoms.calc = self.calc
        return self

    def compute(self, pos) -> dict:
        self.atoms.set_positions(np.asarray(pos, dtype=np.float64).reshape(-1, 3))
        e = float(self.atoms.get_potential_energy())
        f = np.asarray(self.atoms.get_forces(), dtype=np.float64)
        res = self.calc.results
        q = res.get("charges")
        q = None if q is None else np.asarray(q, dtype=np.float64).reshape(-1)
        dip = res.get("dipole")
        if dip is not None:
            dip = np.asarray(dip, dtype=np.float64).reshape(-1)
        elif q is not None:
            dip = self.point_dipole(q, self.atoms.positions)
        return {"energy": e, "forces": f, "charges": q, "dipole": dip}
