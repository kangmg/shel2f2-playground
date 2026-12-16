"""Reference shellff numbers from the harness (multi-step-reactions-harness) for the msp_core tests.

Run with the harness environment, CPU only:

    /path/to/shel2f2/.venv/bin/python crates/msp-core/scripts/make_harness_reference.py \
        /path/to/shel2f2 tests/data/shellff_harness_reference.json

Path: shellff_params.load_release("2026.12.1") -> shellff_params.build_model(...,
backend="rust") -> microsolv_core.ShellffModel (the harness's own Rust extension, built from
crates/microsolv-core). Every system is evaluated at its reference geometry and at a
deterministically distorted one.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]).resolve()
out_path = Path(sys.argv[2])
os.environ["SHELLFF_RUST_LIBRARY"] = str(root / "crates/microsolv-core/target/release/libmicrosolv_core.so")
sys.path.insert(0, str(root / "services/microsolv"))
from microsolv import shellff, shellff_params as sp  # noqa: E402


def water(o, h1, h2):
    return [(8, o), (1, h1), (1, h2)]


def na_water3():
    atoms = [(11, [0.0, 0.0, 0.0])]
    for k in range(3):
        a = 2 * np.pi * k / 3
        u = np.array([np.cos(a), np.sin(a), 0.0])
        w = np.array([0.0, 0.0, 1.0])
        o = 2.30 * u
        h1 = o + 0.9572 * (np.cos(np.radians(52.25)) * u + np.sin(np.radians(52.25)) * w)
        h2 = o + 0.9572 * (np.cos(np.radians(52.25)) * u - np.sin(np.radians(52.25)) * w)
        atoms += water(o.tolist(), h1.tolist(), h2.tolist())
    frag = [0] + [1 + k for k in range(3) for _ in range(3)]
    qf = [1.0] + [0.0] * 9
    return atoms, frag, qf


systems = {
    "water_dimer": (
        water([-1.551007, -0.114520, 0.000000], [-1.934259, 0.762503, 0.000000], [-0.599677, 0.040712, 0.000000])
        + water([1.350625, 0.111469, 0.000000], [1.680398, -0.373741, -0.758561], [1.680398, -0.373741, 0.758561]),
        [0, 0, 0, 1, 1, 1],
        [0.0] * 6,
    ),
    "acetonitrile": (
        [(6, [0.0, 0.0, 0.0]), (6, [0.0, 0.0, 1.458]), (7, [0.0, 0.0, 2.615]),
         (1, [1.027, 0.0, -0.363]), (1, [-0.5135, 0.8894, -0.363]), (1, [-0.5135, -0.8894, -0.363])],
        [0] * 6,
        [0.0] * 6,
    ),
    "na_water3": na_water3(),
}

table = sp.load_release("2026.12.1")
rng = np.random.default_rng(20261216)
out = {"table_version": table["table_version"], "systems": {}}
for name, (atoms, frag, qf) in systems.items():
    z = np.array([a[0] for a in atoms], dtype=np.int32)
    pos = np.array([a[1] for a in atoms], dtype=np.float64)
    model = sp.build_model(table, z, pos, np.array(frag, dtype=np.int64), np.array(qf), backend="rust")
    assert model.backend == "rust", model.backend
    distorted = pos + rng.normal(scale=0.03, size=pos.shape)
    entry = {"z": z.tolist(), "pos": pos.tolist(), "fragment_ids": frag, "formal_charges": qf,
             "frames": []}
    for frame in (pos, distorted):
        r = model.eval(frame)
        entry["frames"].append({
            "pos": frame.tolist(),
            "energy": float(r["energy"]),
            "forces": np.asarray(r["forces"]).tolist(),
            "charges": np.asarray(r["charges"]).tolist(),
            "dipoles": np.asarray(r["dipoles"]).tolist(),
        })
    out["systems"][name] = entry
    print(name, [f["energy"] for f in entry["frames"]])
out_path.write_text(json.dumps(out, indent=1) + "\n")
