"""Engine-comparison helpers, partial Hessian, Cartesian modes and the aseview page builders."""
import importlib.util
import json
import re

import numpy as np
import pytest

from microsolvation_playground import chem, compare, ir, structview
from microsolvation_playground.engines.toy import ToyEngine

HAS_ASEVIEW = importlib.util.find_spec("aseview") is not None
needs_aseview = pytest.mark.skipif(not HAS_ASEVIEW, reason="aseview not installed")

WATER_Z = [8, 1, 1]
WATER = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
DIMER_XYZ = ("6\nwater dimer\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n"
             "O 0 0 3.1173\nH 0 0.7572 2.5308\nH 0 -0.7572 2.5308\n")


def _aseview_json(html: str, ident: str):
    m = re.search(rf'<script type="application/json" id="{ident}">(.*?)</script>', html, re.S)
    return json.loads(m.group(1))


# ---------------- Cartesian modes, imaginary mapping ----------------
def test_cartesian_modes_heteronuclear_diatomic():
    k = 20.0
    z, pos = [6, 8], np.array([[0.0, 0.0, 0.0], [1.13, 0.0, 0.0]])
    h = np.zeros((6, 6))
    for a, b, s in ((0, 0, 1), (3, 3, 1), (0, 3, -1), (3, 0, -1)):   # spring along x
        h[a, b] = s * k
    nm = ir.normal_modes(h, z, pos)
    assert nm["linear"] and len(nm["frequencies"]) == 1
    mc, mo = chem.MASSES[6], chem.MASSES[8]
    mu = mc * mo / (mc + mo)
    assert nm["frequencies"][0] == pytest.approx(np.sqrt(k / mu) * ir.EV_A2_AMU_TO_CM1, rel=1e-6)
    d = nm["displacements"][0]
    assert np.allclose(d[:, 1:], 0, atol=1e-10)                      # along the bond only
    assert mc * d[0, 0] + mo * d[1, 0] == pytest.approx(0, abs=1e-10)  # centre of mass fixed
    assert np.linalg.norm(d) == pytest.approx(1.0)
    dmax = ir.cartesian_modes(nm["modes_mw"], chem.masses(z), norm="max")[0]
    assert abs(dmax[0, 0]) == pytest.approx(1.0)                    # the lighter atom moves most
    assert abs(dmax[1, 0]) == pytest.approx(mc / mo)
    assert np.allclose(structview.max_normalise([d]), [dmax]) or np.allclose(structview.max_normalise([d]), [-dmax])


def test_aseview_frequencies_imaginary_as_complex():
    out = structview.aseview_frequencies([-120.5, 0.0, 1650.0])
    assert out[0] == complex(0, 120.5) and out[1] == 0 and out[2] == complex(1650.0, 0)


# ---------------- partial Hessian ----------------
def test_partial_hessian_matches_isolated_fragment():
    z = [9, 1, 9, 1]
    pos = np.array([[0, 0, 0], [0.92, 0, 0], [0, 0, 8.0], [0.92, 0, 8.0]], dtype=float)
    springs = [(0, 1, 30.0, 0.92), (2, 3, 30.0, 0.92)]
    eng = ToyEngine(springs=springs, linear_bends=[], charges=[0.4, -0.4, 0.4, -0.4]).setup(z, pos)
    r = ir.ir_spectrum(eng.compute, z, pos, step=0.005, active=[0, 1])
    assert r["hessian"] == "partial" and r["active_atoms"] == [0, 1] and r["n_force_calls"] == 12
    assert r["n_modes"] == 6                                          # 3k modes, no projection
    d = np.array(r["displacements"])
    assert np.allclose(d[:, 2:, :], 0)                                # fixed atoms do not move
    f = np.sort(np.array(r["frequencies"]))
    mu = chem.MASSES[9] * chem.MASSES[1] / (chem.MASSES[9] + chem.MASSES[1])
    assert f[-1] == pytest.approx(np.sqrt(30.0 / mu) * ir.EV_A2_AMU_TO_CM1, rel=1e-5)
    assert np.all(np.abs(f[:-1]) < 20.0)                              # free fragment: 5 ~zero modes (FD noise)
    full = ir.ir_spectrum(eng.compute, z, pos, step=0.005)
    assert full["hessian"] == "full" and full["n_force_calls"] == 24


def test_shell_atoms_and_solute_mask():
    p = chem.parse_xyz(DIMER_XYZ)
    assert chem.solute_mask(p["z"], p["pos"]).tolist() == [True] * 3 + [False] * 3
    assert len(chem.shell_atoms(p["z"], p["pos"], None, 3.5)) == 6
    assert chem.shell_atoms(p["z"], p["pos"], None, 1.0).tolist() == [0, 1, 2]
    assert chem.shell_atoms(p["z"], p["pos"], [0, 0, 0, 1, 1, 1], 2.6).tolist() == [0, 1, 2, 3, 4, 5]


# ---------------- comparison helpers ----------------
def test_child_specs_order_dedupe_and_errors():
    st = {"text": DIMER_XYZ, "charge": 0}
    items = compare.child_specs({"task": "ir", "structure": st, "params": {"engine": "x", "fwhm": 8},
                                 "engines": ["orbmol", "shellff", "orbmol"], "bare_solute": True},
                                {"shellff", "mena", "orbmol"})
    assert [i["key"] for i in items] == ["shellff", "orbmol", "shellff:solute", "orbmol:solute"]
    assert items[0]["spec"]["params"] == {"fwhm": 8, "device": "cpu", "engine": "shellff"}
    bare = items[2]["spec"]["structure"]
    assert bare["text"].startswith("3\n") and bare["charge"] == 0
    with pytest.raises(compare.CompareError):
        compare.child_specs({"task": "ir", "structure": st, "engines": ["nope"]}, {"shellff"})
    with pytest.raises(compare.CompareError):
        compare.child_specs({"task": "ir", "structure": st, "engines": []}, {"shellff"})
    with pytest.raises(compare.CompareError):
        compare.child_specs({"task": "singlepoint", "structure": st, "engines": ["shellff"]}, {"shellff"})


def test_bare_solute_takes_charge_and_topology_of_solute():
    st = {"text": DIMER_XYZ, "charge": -1, "fragment_ids": [0, 0, 0, 1, 1, 1],
          "formal_charges": [-1, 0, 0, 0, 0, 0], "ref_pos": WATER.tolist() * 2}
    bare = compare.bare_solute_structure(st)
    assert bare["charge"] == -1 and bare["fragment_ids"] == [0, 0, 0] and len(bare["ref_pos"]) == 3
    with pytest.raises(compare.CompareError):
        compare.bare_solute_structure({"text": "3\n\nO 0 0 0\nH 0 0.76 -0.47\nH 0 -0.76 -0.47\n"})


def test_kabsch_rmsd():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(8, 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    b = a @ q.T + np.array([1.0, -2.0, 3.0])
    assert compare.kabsch_rmsd(a, b) == pytest.approx(0, abs=1e-10)
    c = a.copy()
    c[0] += [0.3, 0, 0]
    assert 0 < compare.kabsch_rmsd(a, c) < 0.3 / np.sqrt(8) + 1e-9
    z = [6, 1, 1, 1, 1, 1, 1, 1]
    rp = compare.rmsd_pair(z, a, b)
    assert rp["heavy"] == pytest.approx(0, abs=1e-10) and rp["all"] == pytest.approx(0, abs=1e-10)


def test_top_modes_and_csv_builders():
    r = {"frequencies": [-50.0] + [100.0 * k for k in range(1, 15)], "fwhm": 10.0,
         "intensity": [0.9] + [k / 14 for k in range(1, 15)], "intensity_km_mol": [9.0] + list(range(1, 15))}
    top = compare.top_modes(r, n=10)
    assert len(top) == 10 and [t["frequency"] for t in top] == sorted(t["frequency"] for t in top)
    assert min(t["frequency"] for t in top) == 500.0 and all(t["frequency"] > 0 for t in top)
    r2 = {"frequencies": [1700.0], "intensity": [1.0], "fwhm": 20.0}
    comb = compare.combined_spectra({"a": r, "b:solute": r2, "c": {"frequencies": [1.0], "intensity": None}})
    assert set(comb["series"]) == {"a", "b:solute"} and len(comb["x"]) == len(comb["series"]["a"])
    assert max(comb["series"]["a"]) == pytest.approx(1.0) and max(comb["series"]["b:solute"]) == pytest.approx(1.0)
    csv = compare.combined_csv(comb).splitlines()
    assert csv[0] == "wavenumber_cm-1,a_normalised,b_solute_normalised" and len(csv) == len(comb["x"]) + 1
    m = compare.modes_csv(r).splitlines()
    assert m[0] == "mode,frequency_cm-1,intensity_normalised,intensity_km_mol" and len(m) == 16


# ---------------- aseview pages ----------------
@needs_aseview
def test_normal_modes_html_minimal_and_mode_count():
    eng = ToyEngine().setup(WATER_Z, WATER)
    r = ir.ir_spectrum(eng.compute, WATER_Z, WATER, step=0.005)
    html = structview.normal_modes_html(["O", "H", "H"], WATER, r["displacements"], r["frequencies"], mode_index=2)
    data, settings = _aseview_json(html, "aseview-data"), _aseview_json(html, "aseview-settings")
    assert data["mode"] == "normal" and len(data["normalModes"]["vectors"]) == 3 * 3 - 6
    assert settings["chrome"] == "minimal" and settings["showAxis"] is False and settings["showCell"] is False
    assert settings["style"] == "cinematic" and settings["backgroundColor"] == "#000000" and settings["modeIndex"] == 2
    freqs = structview.aseview_frequencies([-30.0, 1600.0, 3700.0])
    html = structview.normal_modes_html(["O", "H", "H"], WATER, r["displacements"], [-30.0, 1600.0, 3700.0])
    assert _aseview_json(html, "aseview-data")["normalModes"]["isImaginary"] == [True, False, False]
    assert freqs[0].imag == 30.0


@needs_aseview
def test_overlay_html_three_frames_colours():
    frames = [{"symbols": ["O", "H", "H"], "pos": WATER + i * 0.01, "color": compare.engine_color(e)}
              for i, e in enumerate(("shellff", "mena", "orbmol"))]
    frames.insert(0, {"symbols": ["O", "H", "H"], "pos": WATER, "color": "#9c9c9c", "opacity": 0.35})
    html = structview.overlay_html(frames)
    data, settings = _aseview_json(html, "aseview-data"), _aseview_json(html, "aseview-settings")
    assert data["mode"] == "overlay" and len(data["frames"]) == 4
    assert settings["chrome"] == "minimal" and settings["showAxis"] is False and settings["showCell"] is False
    assert settings["alignStructures"] is True and settings["colorBy"] == "structure"
    assert settings["structureColors"] == {"0": "#9c9c9c", "1": "#338ced", "2": "#e76624", "3": "#00a888"}
    assert settings["structureOpacities"] == {"0": 0.35}
    assert settings["structureVisibility"] == {str(i): True for i in range(4)}
