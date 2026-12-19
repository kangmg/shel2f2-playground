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


def test_shellff_2026_12_2_water_and_co2_quantitative_ir():
    # Water: bend ~1600 cm^-1 (vs 1621 OrbMol; was 1352 in 2026.12.1), stretches ~3800/3900 cm^-1, dipole ~1.72-1.89 D
    eng_w, pos_w = relaxed(*WATER)
    rw = eng_w.compute(pos_w)
    dip_d = float(np.linalg.norm(rw["dipole"]) * 4.80320471)
    assert 1.65 < dip_d < 2.00
    ir_w = ir.ir_spectrum(eng_w.compute, WATER[0], pos_w)
    fw = np.array(ir_w["frequencies"])
    assert 1560.0 < fw[0] < 1660.0
    assert 3800.0 < fw[1] < 3900.0
    assert 3880.0 < fw[2] < 3960.0

    # CO2: covalent charge-flux produces intense (>450 km/mol) antisymmetric stretch around ~2386 cm^-1
    eng_c, pos_c = relaxed(*CO2)
    ir_c = ir.ir_spectrum(eng_c.compute, CO2[0], pos_c)
    fc = np.array(ir_c["frequencies"])
    km_c = np.array(ir_c["intensity_km_mol"])
    assert 655.0 < fc[0] < 715.0 and 655.0 < fc[1] < 715.0
    assert 1350.0 < fc[2] < 1440.0 and km_c[2] < 0.1
    assert 2340.0 < fc[3] < 2450.0 and km_c[3] > 450.0


def test_shellff_2026_12_2_water_dimer_escapes_bifurcated_trap():
    z = np.array([8, 1, 1, 8, 1, 1], dtype=np.int64)
    # Deliberate C2v-like bifurcated double-donor geometry (slightly tilted by 0.02 A)
    w1 = np.array([[0.0, 0.0, 0.0], [0.59, 0.76, 0.02], [0.59, -0.76, -0.02]])
    w2 = np.array([[2.95, 0.03, 0.0], [3.54, 0.03, 0.76], [3.54, 0.03, -0.76]])
    pos_bif = np.vstack([w1, w2])

    eng = get_engine("shellff").setup(z, pos_bif)
    out = eng.optimize(pos_bif, fmax=1e-3, max_steps=500)
    assert out["converged"]
    p = np.asarray(out["pos"])
    oo = float(np.linalg.norm(p[0] - p[3]))
    d_ho = sorted([float(np.linalg.norm(p[1] - p[3])), float(np.linalg.norm(p[2] - p[3]))])
    assert 2.78 < oo < 2.95
    assert d_ho[0] < 2.02 and (d_ho[1] - d_ho[0]) > 0.90  # single-donor linear H-bond, not bifurcated


def test_shellff_2026_12_2_formamide_wag_and_acetone_solvation_redshift():
    from microsolvation_playground import solvents, tasks

    # Formamide: planar minimum (0 imaginary modes), positive NH2 wag (>150 cm^-1), strong C=O > 200 km/mol
    fz, fpos, _, _ = solvents.arrays("formamide")
    eng_f, p_f = relaxed(fz, fpos)
    ir_f = ir.ir_spectrum(eng_f.compute, fz, p_f)
    ff = np.array(ir_f["frequencies"])
    fkm = np.array(ir_f["intensity_km_mol"])
    assert ir_f["n_imaginary"] == 0
    assert 150.0 < ff[0] < 600.0
    co_mask = (ff > 1760.0) & (ff < 1880.0)
    assert co_mask.any() and fkm[co_mask].max() > 200.0

    # Acetone bare vs microsolvated acetone + 2 waters: strong C=O peak (>150 km/mol) that red-shifts upon H-bonding
    az, apos, _, _ = solvents.arrays("acetone")
    eng_a, p_a = relaxed(az, apos)
    ir_a = ir.ir_spectrum(eng_a.compute, az, p_a)
    fa = np.array(ir_a["frequencies"])
    akm = np.array(ir_a["intensity_km_mol"])
    m_bare = (fa > 1750.0) & (fa < 1850.0)
    assert m_bare.any()
    nu_bare = float(fa[m_bare][np.argmax(akm[m_bare])])
    assert akm[m_bare].max() > 150.0

    ms = tasks.microsolvate(
        {"structure": {"format": "xyz", "text": f"10\nacetone\n" + "\n".join(
            f"{['C','O','H'][0 if z_i==6 else (1 if z_i==8 else 2)]} {r[0]} {r[1]} {r[2]}"
            for z_i, r in zip(az, p_a)
        )}, "params": {"solvent": "water", "n_solvent": 2, "beam": 2, "n_out": 2}},
        lambda *_: None,
    )
    best = ms["clusters"][0]
    cz = np.array([8 if s == "O" else (6 if s == "C" else 1) for s in best["symbols"]], dtype=np.int64)
    cpos = np.asarray(best["pos"], dtype=np.float64)
    eng_c = get_engine("shellff").setup(
        cz, cpos, fragment_ids=best["fragment_ids"], formal_charges=best["formal_charges"], ref_pos=best["ref_pos"]
    )
    opt_c = eng_c.optimize(cpos, fmax=1e-3, max_steps=400)
    p_c = np.asarray(opt_c["pos"])
    # Partial Hessian on acetone solute atoms (0..9) isolates the C=O stretch cleanly
    ir_clu = ir.ir_spectrum(eng_c.compute, cz, p_c, active=list(range(len(az))))
    fc_sub = np.array(ir_clu["frequencies"])
    km_sub = np.array(ir_clu["intensity_km_mol"])
    m_clu = (fc_sub > 1680.0) & (fc_sub < 1830.0)
    assert m_clu.any()
    nu_clu = float(fc_sub[m_clu][np.argmax(km_sub[m_clu])])
    assert (nu_clu - nu_bare) < -15.0  # clear H-bond C=O red-shift


def test_formal_charges_on_zwitterions_nitro_and_neutral_polyatomic_salts():
    from microsolvation_playground import refgeom
    from microsolvation_playground.engines.shellff import prepare_topology

    # 1. Neutral [NH4+][HCOO-] salt pair (total_charge = 0) must keep +1 and -1 fragment formal charges
    z_salt = np.array([7, 1, 1, 1, 1, 6, 8, 8, 1], dtype=np.int64)
    pos_salt = np.array([
        [0.0, 0.0, 0.0], [0.6, 0.6, 0.6], [-0.6, -0.6, 0.6], [-0.6, 0.6, -0.6], [0.6, -0.6, -0.6],
        [4.2, 0.0, 0.0], [4.8, 1.05, 0.0], [4.8, -1.05, 0.0], [3.1, 0.0, 0.0],
    ])
    frag_s, fc_s = prepare_topology(z_salt, pos_salt, charge=0)
    assert list(frag_s) == [0, 0, 0, 0, 0, 1, 1, 1, 1]
    np.testing.assert_allclose(fc_s, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, -0.5, 0.0], atol=1e-12)
    eng_s = get_engine("shellff").setup(z_salt, pos_salt, charge=0)
    q_s = eng_s.compute(pos_salt)["charges"]
    assert q_s[:5].sum() == pytest.approx(1.0, abs=1e-3)
    assert q_s[5:].sum() == pytest.approx(-1.0, abs=1e-3)

    # 2. Neutral 2 Na+ + 2 HCOO- salt (total_charge = 0) must assign -1 to EACH formate, not 0 and -2
    z_m = np.array([11, 11, 6, 8, 8, 1, 6, 8, 8, 1], dtype=np.int64)
    pos_m = np.array([
        [-6.0, 0.0, 0.0], [14.0, 0.0, 0.0],
        [0.0, 0.0, 0.0], [0.6, 1.05, 0.0], [0.6, -1.05, 0.0], [-1.1, 0.0, 0.0],
        [8.0, 0.0, 0.0], [8.6, 1.05, 0.0], [8.6, -1.05, 0.0], [6.9, 0.0, 0.0],
    ])
    _, fc_m = prepare_topology(z_m, pos_m, charge=0)
    np.testing.assert_allclose(fc_m, [1.0, 1.0, 0.0, -0.5, -0.5, 0.0, 0.0, -0.5, -0.5, 0.0], atol=1e-12)

    # 3. Betaine zwitterion (charge = 0) gets +1 on N4+ and [-0.5, -0.5] on Oco2-, reproducing > 9.5 D dipole
    db = refgeom._load_db()
    bet = next(t for b in db["buckets"].values() for t in b if t.key == "betaine")
    _, fc_b = prepare_topology(bet.z, bet.coords, charge=0)
    assert fc_b.max() == pytest.approx(1.0) and fc_b.min() == pytest.approx(-0.5)
    eng_b = get_engine("shellff").setup(bet.z, bet.coords, charge=0)
    dip_b = float(np.linalg.norm(eng_b.compute(bet.coords)["dipole"]) * 4.80320471)
    assert 9.5 < dip_b < 14.5

    # 4. Ammonium (charge = +1): OrbMol-consistent central N4+ charge (not runaway -2.0 e) & sane IR intensity
    amm = next(t for b in db["buckets"].values() for t in b if t.key == "ammonium")
    eng_am = get_engine("shellff").setup(amm.z, amm.coords, charge=1)
    p_am = np.asarray(eng_am.optimize(amm.coords, fmax=1e-4, max_steps=300)["pos"])
    eng_am = get_engine("shellff").setup(amm.z, p_am, charge=1)
    q_am = eng_am.compute(p_am)["charges"]
    assert -0.45 < float(q_am[0]) < 0.45
    ir_am = ir.ir_spectrum(eng_am.compute, amm.z, p_am)
    assert max(ir_am["intensity_km_mol"]) < 400.0


def test_b3_p3_hx_and_sp2_rotor_ir_spectra():
    from microsolvation_playground import refgeom

    db = refgeom._load_db()
    by_key = {t.key: t for b in db["buckets"].values() for t in b}

    # 1. BF3 (B3 + Fi): planar D3h minimum (0 imaginary modes), strong out-of-plane A2'' mode ~600-760 cm^-1,
    #    IR-inactive symmetric stretch ~885 cm^-1, bright E' stretch ~1380-1540 cm^-1
    bf3 = by_key["boron trifluoride"]
    eng_bf3, p_bf3 = relaxed(bf3.z, bf3.coords)
    ir_bf3 = ir.ir_spectrum(eng_bf3.compute, bf3.z, p_bf3)
    f_bf3 = np.array(ir_bf3["frequencies"])
    i_bf3 = np.array(ir_bf3["intensity_km_mol"])
    assert ir_bf3["n_imaginary"] == 0
    assert any(580.0 < f < 780.0 for f in f_bf3)  # B3 trigonal planar out-of-plane improper mode
    assert max(i_bf3) > 100.0

    # 2. PH3 (P3 + HX): pyramidal C3v minimum (0 imaginary modes) with non-zero IR intensities
    ph3 = by_key["phosphine"]
    eng_ph3, p_ph3 = relaxed(ph3.z, ph3.coords)
    ir_ph3 = ir.ir_spectrum(eng_ph3.compute, ph3.z, p_ph3)
    f_ph3 = np.array(ir_ph3["frequencies"])
    i_ph3 = np.array(ir_ph3["intensity_km_mol"])
    assert ir_ph3["n_imaginary"] == 0
    assert 930.0 < f_ph3[0] < 1120.0
    assert 2330.0 < f_ph3[-1] < 2540.0
    assert max(i_ph3) > 10.0

    # 3. HCl (Clc + HX): linear diatomic (1 mode) near OrbMol ~2998 cm^-1
    hcl = by_key["hydrogen chloride"]
    eng_hcl, p_hcl = relaxed(hcl.z, hcl.coords)
    ir_hcl = ir.ir_spectrum(eng_hcl.compute, hcl.z, p_hcl)
    assert ir_hcl["linear"] and ir_hcl["n_modes"] == 1
    assert 2880.0 < ir_hcl["frequencies"][0] < 3120.0
    assert ir_hcl["intensity_km_mol"][0] > 10.0

    # 4. Nitromethane (6-fold C3-Nno2 sp2-sp3 rotor): 0 imaginary modes (tors.v6 fixes wrong-phase generic V6)
    nm = by_key["nitromethane"]
    eng_nm, p_nm = relaxed(nm.z, nm.coords)
    ir_nm = ir.ir_spectrum(eng_nm.compute, nm.z, p_nm)
    assert min(ir_nm["frequencies"]) > -15.0


def test_aryl_methyl_rotors_and_exact_mirror_plane_saddle_escape():
    from microsolvation_playground import refgeom

    db = refgeom._load_db()
    by_key = {t.key: t for b in db["buckets"].values() for t in b}

    # 1. All aryl-methyl & symmetric 6-fold sp2-sp3 rotors relax to true minima (0 imaginary modes)
    for key, chg, f_floor in (
        ("toluene", 0, 18.0),
        ("p-xylene", 0, 18.0),
        ("mesitylene", 0, 18.0),
        ("m-xylene", 0, 18.0),
        ("o-xylene", 0, 30.0),
        ("2,6-lutidine", 0, 15.0),
        ("benzotrifluoride", 0, 3.0),
        ("emim+", 1, 18.0),
        ("nitromethane", 0, 25.0),
    ):
        tmpl = by_key[key]
        eng = get_engine("shellff").setup(tmpl.z, tmpl.coords, charge=chg)
        opt = eng.optimize(tmpl.coords, fmax=1e-4, max_steps=500)
        assert opt["converged"], key
        p_opt = np.asarray(opt["pos"]).reshape(-1, 3)
        eng2 = get_engine("shellff").setup(tmpl.z, p_opt, charge=chg, ref_pos=eng.ref_pos)
        spec = ir.ir_spectrum(eng2.compute, tmpl.z, p_opt)
        assert spec["n_imaginary"] == 0, (key, spec["frequencies"][:3])
        assert min(spec["frequencies"]) > f_floor, (key, spec["frequencies"][:3])
        if key in ("benzotrifluoride", "toluene", "nitromethane"):
            # XYZ round-trip WITHOUT ref_pos (as in UI XYZ paste) must also stay an exact minimum
            eng_roundtrip = get_engine("shellff").setup(tmpl.z, p_opt, charge=chg)
            spec_rt = ir.ir_spectrum(eng_roundtrip.compute, tmpl.z, p_opt)
            assert spec_rt["n_imaginary"] == 0, (key, "roundtrip", spec_rt["frequencies"][:3])
            assert min(spec_rt["frequencies"]) > f_floor, (key, "roundtrip", spec_rt["frequencies"][:3])

    # 2. Exact C_s mirror-plane toluene geometry (one methyl C-H strictly in the ring plane z=0,
    #    phi = 0.000000 deg so pure first-order torsional gradient is identically zero) must escape
    #    the internal-coordinate saddle point via negative-curvature Lanczos to a true minimum.
    r_cc_ar = 1.395
    r_ch_ar = 1.087
    r_cc_me = 1.508
    r_ch_me = 1.094
    ring_angles = [k * np.pi / 3.0 for k in range(6)]
    ring_c = np.array([[r_cc_ar * np.cos(a), r_cc_ar * np.sin(a), 0.0] for a in ring_angles])
    ring_h = np.array([
        [(r_cc_ar + r_ch_ar) * np.cos(ring_angles[k]), (r_cc_ar + r_ch_ar) * np.sin(ring_angles[k]), 0.0]
        for k in range(1, 6)
    ])
    c_me = np.array([[r_cc_ar + r_cc_me, 0.0, 0.0]])
    cos_t = -1.0 / 3.0  # tetrahedral angle from C_ar -> C_me (+x) axis
    sin_t = np.sqrt(1.0 - cos_t ** 2)
    me_h = np.array([
        [c_me[0, 0] - r_ch_me * cos_t, r_ch_me * sin_t, 0.0],  # strictly in ring plane z = 0 (phi = 0 deg)
        [c_me[0, 0] - r_ch_me * cos_t, -0.5 * r_ch_me * sin_t, 0.5 * np.sqrt(3.0) * r_ch_me * sin_t],
        [c_me[0, 0] - r_ch_me * cos_t, -0.5 * r_ch_me * sin_t, -0.5 * np.sqrt(3.0) * r_ch_me * sin_t],
    ])
    z_cs = np.array([6] * 6 + [1] * 5 + [6] + [1] * 3, dtype=np.int64)
    pos_cs = np.vstack([ring_c, ring_h, c_me, me_h])

    eng_cs = get_engine("shellff").setup(z_cs, pos_cs, charge=0)
    opt_cs = eng_cs.optimize(pos_cs, fmax=1e-4, max_steps=500)
    assert opt_cs["converged"]
    p_cs_opt = np.asarray(opt_cs["pos"]).reshape(-1, 3)
    eng_cs2 = get_engine("shellff").setup(z_cs, p_cs_opt, charge=0)
    spec_cs = ir.ir_spectrum(eng_cs2.compute, z_cs, p_cs_opt)
    assert spec_cs["n_imaginary"] == 0, spec_cs["frequencies"][:3]
    assert min(spec_cs["frequencies"]) > 18.0

    # 3. Default loose fmax = 0.05 (Web UI "Optimise" button default, no fmax passed) must ALSO
    #    escape exact symmetry-trapped saddles on Cs phi=0 toluene, an exact C2v (0.000 tilt)
    #    bifurcated water dimer, and a 30-atom (n_int = 84 > 64) Cs toluene + 5 H2O cluster.
    eng_loose = get_engine("shellff").setup(z_cs, pos_cs, charge=0)
    opt_loose = eng_loose.optimize(pos_cs)  # default fmax = 0.05
    assert opt_loose["converged"]
    p_loose = np.asarray(opt_loose["pos"]).reshape(-1, 3)
    spec_loose = ir.ir_spectrum(get_engine("shellff").setup(z_cs, p_loose, charge=0).compute, z_cs, p_loose)
    assert spec_loose["n_imaginary"] == 0, spec_loose["frequencies"][:3]

    ang_w = np.deg2rad(104.45 / 2.0)
    r_oh = 0.9584
    z_c2v = np.array([8, 1, 1, 8, 1, 1], dtype=np.int64)
    pos_c2v = np.array([
        [0.0, 0.0, 0.0],
        [r_oh * np.cos(ang_w), r_oh * np.sin(ang_w), 0.0],
        [r_oh * np.cos(ang_w), -r_oh * np.sin(ang_w), 0.0],
        [2.95, 0.0, 0.0],
        [2.95 + r_oh * np.cos(ang_w), 0.0, r_oh * np.sin(ang_w)],
        [2.95 + r_oh * np.cos(ang_w), 0.0, -r_oh * np.sin(ang_w)],
    ])
    eng_c2v = get_engine("shellff").setup(z_c2v, pos_c2v, charge=0)
    p_c2v = np.asarray(eng_c2v.optimize(pos_c2v)["pos"]).reshape(-1, 3)  # default fmax = 0.05
    d_ho_c2v = sorted([float(np.linalg.norm(p_c2v[1] - p_c2v[3])), float(np.linalg.norm(p_c2v[2] - p_c2v[3]))])
    assert d_ho_c2v[0] < 2.02 and (d_ho_c2v[1] - d_ho_c2v[0]) > 0.90
    spec_c2v = ir.ir_spectrum(eng_c2v.compute, z_c2v, p_c2v)
    assert spec_c2v["n_imaginary"] == 0, spec_c2v["frequencies"][:3]

    w_offsets = [(-3.8, 2.2, 1.4), (-3.7, -2.3, -1.3), (0.2, 4.3, 1.5), (0.3, -4.3, -1.4), (-1.5, 0.2, 3.8)]
    w_tmpl = np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]])
    z_big = np.concatenate([z_cs] + [np.array([8, 1, 1], dtype=np.int64)] * 5)
    pos_big = np.vstack([pos_cs] + [w_tmpl + np.array(off) for off in w_offsets])
    eng_big = get_engine("shellff").setup(z_big, pos_big, charge=0)
    p_big = np.asarray(eng_big.optimize(pos_big, max_steps=700)["pos"]).reshape(-1, 3)
    spec_big_solute = ir.ir_spectrum(eng_big.compute, z_big, p_big, active=list(range(len(z_cs))))
    assert spec_big_solute["n_imaginary"] == 0, spec_big_solute["frequencies"][:3]


def test_acetate_geminal_cross_bond_charge_flux_and_hydration_ir_shift():
    from microsolvation_playground import chem, refgeom, tasks

    db = refgeom._load_db()
    aco = next(t for b in db["buckets"].values() for t in b if t.key == "acetate-")

    # 1. Bare acetate-: true minimum, bright COO- asymmetric stretch ~1640-1710 cm^-1 (>380 km/mol),
    #    and resonance-conserving geminal charge flux (|dq_O/dr_asym| >> |dq_O/dr_sym|)
    eng0 = get_engine("shellff").setup(aco.z, aco.coords, charge=-1)
    p0 = np.asarray(eng0.optimize(aco.coords, fmax=1e-4, max_steps=400)["pos"]).reshape(-1, 3)
    eng0 = get_engine("shellff").setup(aco.z, p0, charge=-1)
    q0 = np.asarray(eng0.compute(p0)["charges"])

    # Identify C_co (bonded to two oxygens) and the two carboxylate oxygens
    o_idx = [int(i) for i, zi in enumerate(aco.z) if zi == 8]
    c_idx = [int(i) for i, zi in enumerate(aco.z) if zi == 6]
    c_co = min(c_idx, key=lambda ci: sum(np.linalg.norm(p0[ci] - p0[oi]) for oi in o_idx))
    u1 = (p0[o_idx[0]] - p0[c_co]) / np.linalg.norm(p0[o_idx[0]] - p0[c_co])
    u2 = (p0[o_idx[1]] - p0[c_co]) / np.linalg.norm(p0[o_idx[1]] - p0[c_co])
    psym = p0.copy()
    psym[o_idx[0]] += 0.01 * u1
    psym[o_idx[1]] += 0.01 * u2
    pasym = p0.copy()
    pasym[o_idx[0]] += 0.01 * u1
    pasym[o_idx[1]] -= 0.01 * u2
    signed_dq_sym_o = float(eng0.compute(psym)["charges"][o_idx[0]] - q0[o_idx[0]]) / 0.01
    signed_dq_asym_o = float(eng0.compute(pasym)["charges"][o_idx[0]] - q0[o_idx[0]]) / 0.01
    dq_sym_o = abs(signed_dq_sym_o)
    dq_asym_o = abs(signed_dq_asym_o)
    assert signed_dq_sym_o < 0.0 and signed_dq_asym_o < 0.0
    assert dq_asym_o > 3.2 * dq_sym_o

    ir0 = ir.ir_spectrum(eng0.compute, aco.z, p0)
    assert ir0["n_imaginary"] == 0
    f0 = np.asarray(ir0["frequencies"])
    km0 = np.asarray(ir0["intensity_km_mol"])
    m0 = (f0 > 1550.0) & (f0 < 1780.0)
    assert m0.any()
    nu_bare = float(f0[m0][np.argmax(km0[m0])])
    assert 1640.0 < nu_bare < 1710.0
    assert float(km0[m0].max()) > 380.0
    m_sym = (f0 > 1340.0) & (f0 < 1500.0)
    assert m_sym.any() and float(km0[m_sym].max()) > 90.0

    # 2. Microsolvated acetate- + 2 H2O and acetate- + 4 H2O: COO- asymmetric stretch red-shift
    #    matches OrbMol v2 scale (~ -5 to -24 cm^-1, NOT the spurious -55 / -84 cm^-1 over-shift)
    xyz_aco = chem.write_xyz(aco.z, p0, "acetate-")
    shifts = {}
    for n_w in (2, 4):
        ms = tasks.microsolvate(
            {
                "structure": {"format": "xyz", "text": xyz_aco, "charge": -1},
                "params": {"solvent": "water", "n_solvent": n_w, "beam": 4, "n_out": 2, "seed": 0},
            },
            lambda *_: None,
        )
        best = ms["clusters"][0]
        cz = np.array([chem.Z_OF[s.lower()] for s in best["symbols"]], dtype=np.int64)
        cpos = np.asarray(best["pos"], dtype=np.float64)
        eng_c = get_engine("shellff").setup(
            cz, cpos, charge=-1,
            fragment_ids=best["fragment_ids"],
            formal_charges=best["formal_charges"],
            ref_pos=best["ref_pos"],
        )
        opt_c = eng_c.optimize(cpos, fmax=1e-4, max_steps=500)
        assert opt_c["converged"]
        p_c = np.asarray(opt_c["pos"]).reshape(-1, 3)
        ir_sub = ir.ir_spectrum(eng_c.compute, cz, p_c, active=list(range(len(aco.z))))
        f_sub = np.asarray(ir_sub["frequencies"])
        km_sub = np.asarray(ir_sub["intensity_km_mol"])
        m_sub = (f_sub > 1550.0) & (f_sub < 1780.0)
        assert m_sub.any()
        nu_sub = float(f_sub[m_sub][np.argmax(km_sub[m_sub])])
        dnu = nu_sub - nu_bare
        shifts[n_w] = dnu
        assert -35.0 < dnu < 0.0, (n_w, nu_bare, nu_sub, dnu)
    assert shifts[4] <= shifts[2] + 2.0


def test_linear_cs2_geminal_bb_flux_and_nve_energy_conservation():
    from microsolvation_playground import chem, refgeom

    # 1. Centrosymmetric linear CS2 (theta0 = 180 deg, S1-C1-S1): non-singular linear angle.bb_flux
    #    suppresses symmetric-stretch charge drift while giving full antisymmetric stretch brightness.
    z_cs2 = np.array([6, 16, 16], dtype=np.int64)
    p_cs2_0 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.555], [0.0, 0.0, 1.555]])
    eng_cs2, p_cs2 = relaxed(z_cs2, p_cs2_0)
    q0 = np.asarray(eng_cs2.compute(p_cs2)["charges"])
    p_sym = p_cs2.copy()
    p_sym[1, 2] -= 0.01
    p_sym[2, 2] += 0.01
    dq_c_sym = abs(float(eng_cs2.compute(p_sym)["charges"][0] - q0[0])) / 0.01
    assert dq_c_sym < 0.12
    ir_cs2 = ir.ir_spectrum(eng_cs2.compute, z_cs2, p_cs2)
    assert ir_cs2["linear"] and ir_cs2["n_modes"] == 4 and ir_cs2["n_imaginary"] == 0
    f_cs2 = np.asarray(ir_cs2["frequencies"])
    km_cs2 = np.asarray(ir_cs2["intensity_km_mol"])
    assert km_cs2[2] < 0.1
    assert 1480.0 < f_cs2[3] < 1630.0 and km_cs2[3] > 700.0

    # 2. Velocity-Verlet NVE trajectory stability & total energy conservation with angle.bb_flux active:
    db = refgeom._load_db()
    aco = next(t for b in db["buckets"].values() for t in b if t.key == "acetate-")
    z_nve = np.concatenate([aco.z, np.array([8, 1, 1], dtype=np.int64)])
    p_nve0 = np.vstack([aco.coords, np.array([[2.9, 0.8, 0.2], [2.2, 0.3, 0.1], [3.5, 0.3, 0.6]])])
    eng_nve = get_engine("shellff").setup(z_nve, p_nve0, charge=-1)
    p_eq = np.asarray(eng_nve.optimize(p_nve0, fmax=1e-4, max_steps=400)["pos"]).reshape(-1, 3)
    rng = np.random.default_rng(123)
    masses = np.array([chem.MASSES[int(zi)] for zi in z_nve], dtype=np.float64)
    # 1 eV / (A^2 * amu) = 9.64853321e-3 A / fs^2
    acc_conv = 9.648533212331e-3
    ke_conv = 1.0 / acc_conv
    pos = p_eq + 0.015 * rng.normal(size=p_eq.shape)
    vel = 0.004 * rng.normal(size=p_eq.shape)
    vel -= (masses[:, None] * vel).sum(axis=0) / masses.sum()
    dt = 0.4  # fs
    r0 = eng_nve.compute(pos)
    forces = np.asarray(r0["forces"], dtype=np.float64)
    e0_tot = float(r0["energy"]) + 0.5 * ke_conv * float(np.sum(masses[:, None] * vel * vel))
    max_drift = 0.0
    for _ in range(200):
        vel_half = vel + 0.5 * dt * acc_conv * (forces / masses[:, None])
        pos = pos + dt * vel_half
        rk = eng_nve.compute(pos)
        forces = np.asarray(rk["forces"], dtype=np.float64)
        vel = vel_half + 0.5 * dt * acc_conv * (forces / masses[:, None])
        ek_tot = float(rk["energy"]) + 0.5 * ke_conv * float(np.sum(masses[:, None] * vel * vel))
        max_drift = max(max_drift, abs(ek_tot - e0_tot))
    assert max_drift < 5.0e-4, f"NVE energy drift {max_drift:.3e} eV exceeded 5e-4 eV"


