"""Solvent catalog: 190 universal solvents from the shellff catalog, OrbMol v2 optimised geometries."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

CATALOG = Path(__file__).resolve().parent / "data" / "solvents.json"


@lru_cache(maxsize=1)
def _load() -> list[dict]:
    return json.loads(CATALOG.read_text())["solvents"]


def summary() -> list[dict]:
    return [{"key": s["key"], "name": s["name"], "aliases": s["aliases"], "formula": s["formula"],
             "n_atoms": len(s["z"]), "charge": s["charge"], "eps": s["eps"], "protic": s["protic"],
             "tags": s["tags"]} for s in _load()]


def get(name: str) -> dict:
    key = name.strip().lower()
    for s in _load():
        if key in (s["key"].lower(), s["name"].lower()) or key in (a.lower() for a in s["aliases"]):
            return s
    raise KeyError(f"unknown solvent {name!r}")


def arrays(name: str):
    s = get(name)
    return (np.asarray(s["z"], dtype=np.int64), np.asarray(s["coords"], dtype=np.float64),
            np.asarray(s["formal_charges"], dtype=np.float64), s)
