"""AIMNet2 (wB97M-D3) through the official ``aimnet`` package (github.com/isayevlab/aimnetcentral).

Model ``aimnet2-wb97m-d3``: the official four-member ensemble (``aimnet2-wb97m-d3_0`` .. ``_3``);
energy, forces and atomic partial charges are the ensemble means. Dipole = sum q_i (r_i - R_com)
with the mean charges (they sum to the total charge, so for neutral molecules the origin does not
matter; for ions the centre of mass is the physical origin, also under a partial Hessian).

The model is closed-shell and covers H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I; other elements
and multiplicities other than 1 are rejected in ``setup`` before any weights are loaded. Total
charge comes from the structure spec on every call (``compute`` builds a fresh input).

No cached results: each member is evaluated through ``AIMNet2Calculator.eval`` with a freshly
built input dict, and the returned tensors are copied; nothing from an earlier geometry can be
reused (the ASE-wrapper ensemble needed ``member.results = {}`` for that, see PR #20 of the
reference server). The model runs in float64 (as Mena does) so finite differences are clean.

Weights (4 x 8.8 MB) download on first use to ``$AIMNET_CACHE_DIR`` or ``~/.cache/aimnet``.
Tested with aimnet 0.2.0 (the release that is compatible with orb-models' nvalchemi-toolkit-ops<0.4).
"""
from __future__ import annotations

import os

import numpy as np

from .. import chem
from .base import Engine

MODEL = "aimnet2-wb97m-d3"
N_MEMBERS = 4
SUPPORTED_Z = frozenset({1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53})
SUPPORTED_TEXT = "H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I"


def unsupported(z) -> list[str]:
    return [chem.SYMBOLS[k] if 0 < k < len(chem.SYMBOLS) else str(k) for k in sorted({int(x) for x in z} - SUPPORTED_Z)]


def check_elements(z) -> None:
    bad = unsupported(z)
    if bad:
        raise ValueError(f"aimnet2 ({MODEL}): unsupported element{'s' if len(bad) > 1 else ''} {', '.join(bad)}; "
                         f"supported: {SUPPORTED_TEXT}")


class AIMNet2Engine(Engine):
    name = "aimnet2"

    def __init__(self, device: str = "cpu", model: str = MODEL, dtype: str = "float64"):
        if dtype not in ("float32", "float64"):
            raise ValueError("dtype must be float32 or float64")
        self.device = device
        self.model_id = model
        self.dtype = dtype
        self.members = None          # loaded in setup, after the element check

    def _load(self):
        if self.members is not None:
            return
        if self.device == "cpu":
            # warp (aimnet's D3 / neighbour-list kernels) would otherwise open a CUDA context on a shared GPU;
            # the worker is a fresh process that has not initialised CUDA yet
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import torch
        from aimnet.calculators import AIMNet2Calculator

        members = []
        for i in range(N_MEMBERS):
            m = AIMNet2Calculator(f"{self.model_id}_{i}", device=self.device)
            if self.dtype == "float64":
                m.model = m.model.double()
                # instance copies of the class-level input dtype tables (coordinates / charge / mult in float64)
                m.keys_in = {**m.keys_in, "coord": torch.float64, "charge": torch.float64}
                m.keys_in_optional = {**m.keys_in_optional, "mult": torch.float64}
            members.append(m)
        self.members = members

    def setup(self, z, pos, charge=0, spin=1, fragment_ids=None, formal_charges=None, **_ignored):
        check_elements(z)
        if int(spin) != 1:
            raise ValueError(f"aimnet2 ({MODEL}) is a closed-shell model: multiplicity must be 1, got {int(spin)}")
        super().setup(z, pos, charge, spin, fragment_ids, formal_charges)
        self.masses = chem.masses(self.z)
        self._load()
        return self

    def _member(self, m, pos) -> dict:
        data = {"coord": np.array(pos, dtype=np.float64), "numbers": self.z.copy(),
                "charge": float(self.charge), "mult": float(self.spin)}
        out = m.eval(data, forces=True)
        return {"energy": float(out["energy"].detach().cpu().double().reshape(-1)[0]),
                "forces": out["forces"].detach().cpu().double().numpy().reshape(-1, 3).copy(),
                "charges": out["charges"].detach().cpu().double().numpy().reshape(-1).copy()}

    def compute(self, pos) -> dict:
        pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
        if len(pos) != len(self.z):
            raise ValueError(f"expected {len(self.z)} atoms, got {len(pos)}")
        res = [self._member(m, pos) for m in self.members]
        for r in res:
            if r["forces"].shape != pos.shape or r["charges"].shape != (len(pos),):
                raise RuntimeError("aimnet2 returned arrays of the wrong shape")
        e = float(np.mean([r["energy"] for r in res]))
        f = np.mean([r["forces"] for r in res], axis=0)
        q = np.mean([r["charges"] for r in res], axis=0)
        com = (self.masses[:, None] * pos).sum(0) / self.masses.sum()
        dip = (q[:, None] * (pos - com)).sum(0)
        return {"energy": e, "forces": f, "charges": q, "dipole": dip,
                "energy_spread": float(np.std([r["energy"] for r in res]))}
