"""shellff engine through msp_core: skipped until the Rust extension is built and importable."""
import numpy as np
import pytest

msp_core = pytest.importorskip("msp_core")

from microsolvation_playground import ir  # noqa: E402
from microsolvation_playground.engines import get_engine  # noqa: E402

WATER = (np.array([8, 1, 1]), np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]]))
CO2 = (np.array([6, 8, 8]), np.array([[0, 0, 0.0], [0, 0, 1.16], [0, 0, -1.16]]))


def relaxed(z, pos):
    eng = get_engine("shellff").setup(z, pos)
    o = eng.optimize(pos, fmax=1e-3, max_steps=500)
    p = np.asarray(o["pos"]).reshape(-1, 3)
    return get_engine("shellff").setup(z, p), p


def test_shellff_compute_contract():
    z, pos = WATER
    r = get_engine("shellff").setup(z, pos).compute(pos)
    assert np.isfinite(r["energy"]) and r["forces"].shape == (3, 3)
    assert r["charges"].shape == (3,) and r["charges"].sum() == pytest.approx(0, abs=1e-6)
    assert r["dipole"].shape == (3,)


def test_shellff_ir_water():
    eng, pos = relaxed(*WATER)
    res = ir.ir_spectrum(eng.compute, WATER[0], pos)
    f = np.array(res["frequencies"])
    assert res["n_modes"] == 3 and (f > 0).all() and f[0] < f[1] < f[2]
    assert max(res["intensity"]) == pytest.approx(1.0)


def test_shellff_ir_co2_symmetric_stretch_inactive():
    eng, pos = relaxed(*CO2)
    res = ir.ir_spectrum(eng.compute, CO2[0], pos)
    assert res["linear"] and res["n_modes"] == 4
    f, inten = np.array(res["frequencies"]), np.array(res["intensity"])
    assert inten[2] < 1e-3 and inten[3] > 0.1      # sym stretch (3rd) dark, antisym (4th) bright
    assert f[3] > f[2]
