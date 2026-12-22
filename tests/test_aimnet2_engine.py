"""AIMNet2 engine: element / multiplicity checks (no torch needed), and, when the ML venv has the
``aimnet`` package, the stale-result guard and water IR (run in that interpreter)."""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from microsolvation_playground import compare
from microsolvation_playground.engines import ENGINES, unsupported_elements
from microsolvation_playground.engines.aimnet2 import AIMNet2Engine, check_elements

ROOT = Path(__file__).resolve().parents[1]
ML_PY = os.environ.get("MSP_AIMNET_TEST_PYTHON", str(ROOT / ".venv-ml" / "bin" / "python"))
WATER = [[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]]


def _ml_has_aimnet() -> bool:
    if not Path(ML_PY).exists():
        return False
    cp = subprocess.run([ML_PY, "-c", "import aimnet"], capture_output=True)
    return cp.returncode == 0


needs_aimnet = pytest.mark.skipif(not _ml_has_aimnet(), reason="aimnet not installed in .venv-ml")


def run_ml(code: str) -> dict:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "python")}
    cp = subprocess.run([ML_PY, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    assert cp.returncode == 0, cp.stderr[-3000:]
    return json.loads(cp.stdout.strip().splitlines()[-1])


def test_registry_and_colour():
    assert ENGINES["aimnet2"]["module"] == "aimnet2" and "aimnet" in ENGINES["aimnet2"]["requires"]
    assert compare.ENGINE_ORDER.index("aimnet2") == 3
    assert compare.ENGINE_COLORS["aimnet2"] == {"light": "#c434a0", "dark": "#bd2d9a"}


def test_unsupported_elements_reported_before_loading():
    assert unsupported_elements("aimnet2", [8, 1, 1, 6, 14, 53]) == []
    assert unsupported_elements("aimnet2", [11, 8, 1, 1, 19]) == ["Na", "K"]
    assert unsupported_elements("shellff", [26, 8]) == []
    assert unsupported_elements("shellff", [46, 76, 24, 50, 13, 29]) == []
    assert unsupported_elements("shellff", [92, 8]) == ["Z=92"]
    assert unsupported_elements("mena", [92]) == []
    with pytest.raises(ValueError, match="unsupported element Na"):
        check_elements([8, 1, 1, 11])
    eng = AIMNet2Engine(device="cpu")             # does not load torch / weights
    with pytest.raises(ValueError, match="unsupported elements Li, Na"):
        eng.setup([3, 11, 8], np.zeros((3, 3)))
    with pytest.raises(ValueError, match="multiplicity must be 1"):
        eng.setup([8, 1], np.array([[0, 0, 0], [0, 0, 0.97]]), spin=2)
    assert eng.members is None                    # rejected before any weights were loaded


@needs_aimnet
def test_no_stale_results_between_geometries():
    out = run_ml(f"""
import json, numpy as np
from microsolvation_playground.engines import get_engine
z = [8, 1, 1]
g1 = np.array({WATER})
g2 = g1 + np.array([[0, 0, 0.03], [0, 0.05, -0.02], [0.01, -0.04, 0.0]])
a = get_engine("aimnet2").setup(z, g1)
r1, r2, r1b = a.compute(g1), a.compute(g2), a.compute(g1)
f2 = get_engine("aimnet2").setup(z, g2).compute(g2)          # fresh engine
f1 = get_engine("aimnet2").setup(z, g1).compute(g1)
d = lambda x, y: float(np.abs(np.asarray(x) - np.asarray(y)).max())
print(json.dumps({{"seq_vs_fresh_f2": d(r2["forces"], f2["forces"]), "seq_vs_fresh_e2": abs(r2["energy"] - f2["energy"]),
                  "q2": d(r2["charges"], f2["charges"]), "f1_vs_f2": d(r1["forces"], r2["forces"]),
                  "repeat_f1": d(r1b["forces"], f1["forces"]), "e1_vs_e2": abs(r1["energy"] - r2["energy"]),
                  "qsum": float(np.sum(r1["charges"]))}}))
""")
    assert out["f1_vs_f2"] > 0.1 and out["e1_vs_e2"] > 1e-3          # the geometries really differ
    assert out["seq_vs_fresh_f2"] < 1e-9 and out["seq_vs_fresh_e2"] < 1e-9 and out["q2"] < 1e-9
    assert out["repeat_f1"] < 1e-9
    assert abs(out["qsum"]) < 1e-5


@needs_aimnet
def test_water_ir():
    out = run_ml(f"""
import json, numpy as np
from microsolvation_playground import ir, optim
from microsolvation_playground.engines import get_engine
z = [8, 1, 1]
eng = get_engine("aimnet2").setup(z, np.array({WATER}))
o = optim.lbfgs(eng.compute, np.array({WATER}), fmax=1e-3, max_steps=300)
r = ir.ir_spectrum(eng.compute, z, np.asarray(o["pos"]), step=0.01)
dip = eng.compute(np.asarray(o["pos"]))["dipole"]
print(json.dumps({{"f": r["frequencies"], "i": r["intensity"], "n": r["n_modes"], "dip": list(dip),
                  "conv": bool(o["converged"])}}))
""")
    f, i = np.array(out["f"]), np.array(out["i"])
    assert out["conv"] and out["n"] == 3 and np.all(np.diff(f) > 0)
    assert 1500 < f[0] < 1700 and 3700 < f[1] < 3900 and 3800 < f[2] < 4000   # bend < sym < asym stretch
    assert max(i) == pytest.approx(1.0) and np.all(i > 0) and np.argmax(i) == 0   # the bend is the strongest
    assert 1.7 < np.linalg.norm(out["dip"]) * 4.80320471 < 2.2                # Debye
