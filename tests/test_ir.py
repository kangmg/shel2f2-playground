"""Finite-difference IR on the analytic harmonic toy engine (known answers)."""
import numpy as np
import pytest

from microsolvation_playground import chem, ir
from microsolvation_playground.engines.toy import ToyEngine

WATER_Z = [8, 1, 1]
WATER = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
CO2_Z = [6, 8, 8]
CO2 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.16], [0.0, 0.0, -1.16]])


def run(z, pos, **kw):
    eng = ToyEngine(**kw).setup(z, pos)
    return ir.ir_spectrum(eng.compute, z, pos, step=0.005)


def test_diatomic_frequency_and_intensity_exact():
    k, q = 30.0, 0.4
    z, pos = [1, 9], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.92]])
    r = run(z, pos, springs=[(0, 1, k, 0.92)], linear_bends=[], charges=[q, -q])
    m1, m2 = chem.MASSES[1], chem.MASSES[9]
    mu = m1 * m2 / (m1 + m2)
    assert r["linear"] and r["n_modes"] == 1
    assert r["frequencies"][0] == pytest.approx(np.sqrt(k / mu) * ir.EV_A2_AMU_TO_CM1, rel=1e-6)
    expected = q * q * (1 / m1 + 1 / m2) * ir.E2_AMU_TO_KM_MOL
    assert r["intensity_km_mol"][0] == pytest.approx(expected, rel=1e-6)
    assert r["intensity"][0] == pytest.approx(1.0)


def test_water_three_modes_ordering():
    r = run(WATER_Z, WATER)
    f = np.array(r["frequencies"])
    assert r["n_modes"] == 3 and not r["linear"] and r["n_imaginary"] == 0
    assert f[0] < f[1] < f[2]
    d = np.array(r["displacements"])
    # bend lowest; the two stretches are one symmetric (H y-displacements mirrored) and one
    # antisymmetric (equal); in this toy the H...H spring puts the symmetric one on top
    assert abs(d[0][0][2]) > abs(d[0][0][1])
    kinds = sorted("sym" if np.isclose(d[k][1][1], -d[k][2][1], atol=1e-6) else
                   "anti" if np.isclose(d[k][1][1], d[k][2][1], atol=1e-6) else "?" for k in (1, 2))
    assert kinds == ["anti", "sym"]
    assert max(r["intensity"]) == pytest.approx(1.0)
    assert min(r["intensity"]) > 0


def test_co2_linear_symmetric_stretch_inactive():
    k = 30.0
    r = run(CO2_Z, CO2, k_bond=k)
    f = np.array(r["frequencies"])
    i = np.array(r["intensity"])
    assert r["linear"] and r["n_modes"] == 4
    assert f[0] == pytest.approx(f[1], rel=1e-6)    # degenerate bend
    nu_sym = np.sqrt(k / chem.MASSES[8]) * ir.EV_A2_AMU_TO_CM1
    sym = int(np.argmin(np.abs(f - nu_sym)))
    assert f[sym] == pytest.approx(nu_sym, rel=1e-5)
    assert i[sym] < 1e-8
    assert i.max() == pytest.approx(1.0)


def test_rotation_and_translation_invariance():
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    a = run(WATER_Z, WATER)
    b = run(WATER_Z, WATER @ q.T + np.array([1.0, -2.0, 3.0]))
    assert np.allclose(a["frequencies"], b["frequencies"], rtol=1e-4)
    assert np.allclose(a["intensity"], b["intensity"], atol=1e-4)


def test_normalise_and_lorentzian():
    assert np.allclose(ir.normalise([2.0, 4.0, 1.0]), [0.5, 1.0, 0.25])
    assert np.allclose(ir.normalise([5.0, 1.0], freqs=[-100.0, 50.0]), [5.0, 1.0])  # imaginary not the max
    assert np.allclose(ir.normalise([0.0, 0.0]), 0.0)
    x, y = ir.lorentzian_spectrum([1000.0, 2000.0], [1.0, 0.5], fwhm=20.0)
    assert y.max() == pytest.approx(1.0)
    assert x[np.argmax(y)] == pytest.approx(1000.0)
    j = int(np.argmin(np.abs(x - 1010.0)))           # half maximum at half width
    assert y[j] == pytest.approx(0.5, abs=0.01)
    x, y = ir.lorentzian_spectrum([-50.0, 1500.0], [1.0, 1.0])  # imaginary modes are not plotted
    assert x[np.argmax(y)] == pytest.approx(1500.0)
