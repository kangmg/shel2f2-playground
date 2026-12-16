"""OrbMol v2 through ``orb-models`` (conservative orb-v3 architecture with learned electrostatics).

Charges: ``predict()`` does not return them, so a forward hook on the regressor's
``heads["latent_charges"]`` (LatentChargeHead, units of e, constrained to sum to the total
charge) captures them at every evaluation. Dipole = sum q_i r_i. The model is conditioned on
total charge and spin multiplicity (``atoms.info["charge"]``, ``atoms.info["spin"]``).
Weights download to ~/.cache/cached_path on first use.
"""
from __future__ import annotations

import numpy as np

from .base import Engine


class OrbMolEngine(Engine):
    name = "orbmol"

    def __init__(self, device: str = "cpu", precision: str = "float64"):
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.inference.calculator import ORBCalculator

        self.device = device
        model, adapter = pretrained.orbmol_v2(device=device, precision=precision, compile=False)
        self._q = {}
        model.heads["latent_charges"].register_forward_hook(
            lambda _m, _i, out: self._q.__setitem__("q", out.detach()))
        self.calc = ORBCalculator(model, adapter, device=device)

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
        q = self._q.get("q")
        q = None if q is None else q.cpu().numpy().astype(np.float64).reshape(-1)
        dip = None if q is None else self.point_dipole(q, self.atoms.positions)
        return {"energy": e, "forces": f, "charges": q, "dipole": dip}
