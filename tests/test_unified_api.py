"""Comprehensive tests for the unified ShellFF API: device, mode presets, ShellffConfig,
ShellffCalculator, ShellffEngine, ShellffMD, overrides, validation, and backwards compatibility."""
from __future__ import annotations

import os
import warnings

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("msp_core")

from ase import Atom, Atoms, units
from ase.build import molecule
from ase.constraints import FixAtoms, FixBondLength

import msp_core
import shellff
from shellff import (
    ShellffCalculator,
    ShellffConfig,
    ShellffCudaMD,
    ShellffEngine,
    ShellffMD,
    ShellffRESPA,
    cuda_device_count,
    cuda_is_available,
    make_ase_calculator,
)

HAS_CUDA = os.environ.get("SHELLFF_TEST_CUDA") == "1" and cuda_is_available()


def _water_box(n=3, spacing=3.2):
    """Orthorhombic 3D PBC water box (n^3 molecules, sides > 9 A for n>=3)."""
    box = molecule("H2O", cell=[spacing] * 3, pbc=True).repeat((n, n, n))
    rng = np.random.default_rng(123)
    box.positions += rng.normal(0.0, 0.02, size=box.positions.shape)
    box.set_velocities(rng.normal(0.0, 0.01, size=box.positions.shape))
    return box


def _organic_box():
    """Orthorhombic 3D PBC box of 8 ethanol molecules (72 atoms, sides > 9 A)."""
    eth = molecule("CH3CH2OH")
    eth.positions -= eth.positions.mean(axis=0)
    spacing = 5.2
    atoms = Atoms(cell=[2 * spacing] * 3, pbc=True)
    frags = []
    fid = 0
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                m = eth.copy()
                m.translate([(ix + 0.5) * spacing, (iy + 0.5) * spacing, (iz + 0.5) * spacing])
                atoms += m
                frags.extend([fid] * len(m))
                fid += 1
    atoms.new_array("fragment_id", np.array(frags, dtype=np.int64))
    atoms.new_array("formal_q", np.zeros(len(atoms), dtype=np.float64))
    atoms.set_velocities(np.random.default_rng(77).normal(0.0, 0.008, size=atoms.positions.shape))
    return atoms


# ---------------------------------------------------------------------------
# 1. Top-level exports & CUDA device queries
# ---------------------------------------------------------------------------

def test_top_level_exports_and_cuda_queries():
    assert hasattr(shellff, "ShellffCalculator")
    assert hasattr(shellff, "ShellffEngine")
    assert hasattr(shellff, "ShellffMD")
    assert hasattr(shellff, "ShellffConfig")
    assert hasattr(shellff, "cuda_is_available")
    assert hasattr(shellff, "cuda_device_count")

    avail = cuda_is_available()
    count = cuda_device_count()
    assert isinstance(avail, bool)
    assert isinstance(count, int) and count >= 0
    assert avail == (count > 0)
    assert avail == msp_core.cuda_is_available()
    assert count == msp_core.cuda_device_count()
    if HAS_CUDA:
        assert avail is True and count >= 1


# ---------------------------------------------------------------------------
# 2. ShellffConfig immutability, validation, presets, replace, to_dict
# ---------------------------------------------------------------------------

def test_config_immutability_to_dict_replace_and_validation():
    cfg = ShellffConfig(device="cpu", mode="standard", pcg_tol=1e-9)
    assert cfg.mode == "default"
    assert cfg.device == "cpu"
    assert cfg.pcg_tol == 1e-9

    d = cfg.to_dict()
    assert isinstance(d, dict) and d["mode"] == "default" and d["pcg_tol"] == 1e-9

    with pytest.raises(Exception):  # FrozenInstanceError
        cfg.pcg_tol = 1e-12  # type: ignore[misc]

    cfg2 = cfg.replace(mode="fast", spme_order=4)
    assert cfg2.mode == "fast" and cfg2.spme_order == 4 and cfg2.pcg_tol == 1e-9

    with pytest.raises(TypeError, match="did you mean 'pcg_tol'"):
        cfg.replace(pcg_toll=1e-8)

    with pytest.raises(ValueError, match="precision='mixed'"):
        ShellffConfig(device="cpu", precision="mixed")

    with pytest.raises(ValueError, match="constrain_xh"):
        ShellffConfig(constrain_xh=True, inner_steps=2)

    with pytest.raises(ValueError, match="water_predictor"):
        ShellffConfig(water_predictor=True, inner_steps=1)

    with pytest.raises(ValueError, match="invalid device"):
        ShellffConfig(device="tpu:0")

    with pytest.raises(ValueError, match="invalid device"):
        ShellffConfig(device="cuda:-1")

    with pytest.raises(ValueError, match="unknown mode"):
        ShellffConfig(mode="ludicrous")

    # ShellffConfig.from_mode factory
    c_acc = ShellffConfig.from_mode("accurate", device="cpu", target="calculator")
    assert c_acc.pbc_method == "direct" and c_acc.pcg_tol == 1e-12 and c_acc.r_cut_ewald == pytest.approx(9.525, abs=0.005)
    c_md_org = ShellffConfig.from_mode("turbo", device="cuda:0", target="md", system_kind="organic")
    assert c_md_org.constrain_xh is True and c_md_org.hmr_mass == 3.0 and c_md_org.fast_reciprocal is True


# ---------------------------------------------------------------------------
# 3. Eager validation & typo hints across Calculator, Engine, MD
# ---------------------------------------------------------------------------

def test_eager_validation_conflicts_and_typo_hints():
    cfg = ShellffConfig(mode="fast")

    # mode + config conflict
    with pytest.raises(ValueError, match="both 'mode' and 'config'"):
        ShellffCalculator(mode="fast", config=cfg)
    with pytest.raises(ValueError, match="both 'mode' and 'config'"):
        ShellffEngine(mode="default", config=cfg)
    with pytest.raises(ValueError, match="both 'mode' and 'config'"):
        ShellffMD(_water_box(2), mode="default", config=cfg)

    # Unknown kwargs with typo hints
    with pytest.raises(TypeError, match="did you mean 'spme_order'"):
        ShellffCalculator(spme_ordr=4)
    with pytest.raises(TypeError, match="did you mean 'pcg_tol'"):
        ShellffEngine(pcg_toll=1e-8)
    with pytest.raises(TypeError, match="did you mean 'constrain_xh'"):
        ShellffMD(_water_box(3), device="cpu", constrain_xhh=True)

    # CPU + precision="mixed"
    with pytest.raises(ValueError, match="precision='mixed'"):
        ShellffCalculator(device="cpu", precision="mixed")
    with pytest.raises(ValueError, match="precision='mixed'"):
        ShellffEngine(device="cpu", precision="mixed")
    with pytest.raises(ValueError, match="precision='mixed'"):
        ShellffMD(_water_box(3), device="cpu", precision="mixed")

    # Out-of-range CUDA device index
    bad_idx = cuda_device_count() + 7
    with pytest.raises(ValueError, match=f"cuda:{bad_idx}"):
        ShellffCalculator(device=f"cuda:{bad_idx}")
    with pytest.raises(ValueError, match=f"cuda:{bad_idx}"):
        ShellffEngine(device=f"cuda:{bad_idx}")
    with pytest.raises(ValueError, match=f"cuda:{bad_idx}"):
        ShellffMD(_water_box(3), device=f"cuda:{bad_idx}")

    # Conflicting MD knobs
    with pytest.raises(ValueError, match="constrain_xh"):
        ShellffMD(_organic_box(), device="cpu", constrain_xh=True, inner_steps=2)
    with pytest.raises(ValueError, match="temperature_K"):
        ShellffMD(_water_box(2), device="cpu", friction=0.01 / units.fs)
    with pytest.raises(ValueError, match="positive friction"):
        ShellffMD(_water_box(2), device="cpu", temperature_K=300.0, friction=0.0)
    with pytest.raises(ValueError, match="nonnegative"):
        ShellffMD(_water_box(2), device="cpu", mode="accurate").run(-1)
    with pytest.raises(ValueError, match="interval"):
        ShellffMD(_water_box(2), device="cpu", mode="accurate").attach(lambda: None, interval=0)

    if HAS_CUDA:
        # Organic default preset has inner_steps=3; overriding only constrain_xh=True conflicts
        with pytest.raises(ValueError, match="constrain_xh"):
            ShellffMD(_organic_box(), device="cuda:0", mode="default", constrain_xh=True)
        # Water accurate preset has inner_steps=1; overriding only water_predictor=True conflicts
        with pytest.raises(ValueError, match="water_predictor"):
            ShellffMD(_water_box(3), device="cuda:0", mode="accurate", water_predictor=True)
        # Water default preset has water_predictor=True; overriding inner_steps=1 disables preset water_predictor cleanly
        md_i1 = ShellffMD(_water_box(3), device="cuda:0", mode="default", inner_steps=1)
        assert md_i1.inner_steps == 1 and md_i1.config.water_predictor is False
        assert md_i1.run(2)["step"] == 2


# ---------------------------------------------------------------------------
# 4. Calculator & Engine presets, precedence, and device="auto" resolution
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("mode", "exp_pbc", "exp_ord", "exp_gs", "exp_rc", "exp_rd", "exp_pcg", "exp_warm", "exp_ff"),
    [
        ("accurate", "direct", 6, 0.45, 9.525, 12.70, 1e-12, 1, "exact"),
        ("default", "spme", 6, 0.65, 8.47, 11.64, 1e-10, 4, "exact"),
        ("standard", "spme", 6, 0.65, 8.47, 11.64, 1e-10, 4, "exact"),
        ("fast", "spme", 4, 0.65, 6.35, 8.47, 1e-9, 4, "fmm"),
        ("turbo", "spme", 4, 0.80, 6.35, 6.35, 1e-7, 4, "cutoff"),
    ],
)
def test_calculator_and_engine_cpu_presets(
    mode, exp_pbc, exp_ord, exp_gs, exp_rc, exp_rd, exp_pcg, exp_warm, exp_ff,
):
    calc = ShellffCalculator(device="cpu", mode=mode)
    c = calc.config
    assert calc.resolved_device == "cpu"
    assert calc.backend == "cpu"
    assert c.precision == "fp64"
    assert c.pbc_method == exp_pbc
    assert c.spme_order == exp_ord
    assert c.spme_grid_spacing == exp_gs
    assert c.r_cut_ewald == pytest.approx(exp_rc, abs=0.005)
    assert c.r_cut_disp == pytest.approx(exp_rd, abs=0.005)
    assert c.pcg_tol == exp_pcg
    assert c.warm_start_order == exp_warm
    assert c.far_field == exp_ff

    # Run 0D and 3D PBC evaluation through all presets on CPU
    mol = molecule("H2O")
    mol.calc = calc
    assert np.isfinite(mol.get_potential_energy())

    box = _water_box(2)
    box.calc = ShellffCalculator(device="cpu", mode=mode)
    assert np.isfinite(box.get_potential_energy())
    assert box.get_stress().shape == (6,)

    eng = ShellffEngine.from_atoms(box.numbers, box.positions, cell=box.cell.array, device="cpu", mode=mode)
    assert eng.resolved_device == "cpu" and eng.device == "cpu" and eng.backend == "cpu"
    assert eng.config.pbc_method == exp_pbc
    r = eng.compute(box.positions)
    assert np.isfinite(r["energy"])


def test_config_and_kwarg_override_precedence():
    # explicit kwarg > ShellffConfig > mode preset > default
    base_cfg = ShellffConfig(device="cpu", mode="fast", spme_order=6, pcg_tol=1e-10)
    calc = ShellffCalculator(config=base_cfg, pcg_tol=1e-11)
    assert calc.config.mode == "fast"
    assert calc.config.r_cut_ewald == pytest.approx(6.35, abs=0.005)  # inherited from fast preset
    assert calc.config.spme_order == 6                               # overridden by ShellffConfig
    assert calc.config.pcg_tol == 1e-11                              # overridden by explicit kwarg
    assert calc.config.r_cut_disp == pytest.approx(8.47, abs=0.005)  # untouched preset value


def test_device_auto_fallback_for_0d_and_slab_axis():
    mol = molecule("H2O")
    calc_0d = ShellffCalculator(device="auto", mode="default")
    mol.calc = calc_0d
    assert np.isfinite(mol.get_potential_energy())
    assert calc_0d.resolved_device == "cpu"
    assert calc_0d.backend == "cpu"

    box = _water_box(2)
    calc_slab = ShellffCalculator(device="auto", mode="default", slab_axis="z")
    box.calc = calc_slab
    assert np.isfinite(box.get_potential_energy())
    assert calc_slab.resolved_device == "cpu"
    assert calc_slab.backend == "cpu"


@pytest.mark.skipif(not HAS_CUDA, reason="needs a CUDA build and GPU")
def test_cuda_calculator_engine_device_and_optimize():
    box = _water_box(3)

    # Engine device is NOT silently overwritten to "cpu"
    eng = ShellffEngine(device="cuda:0", mode="default")
    assert eng.device == "cuda:0"
    assert eng.resolved_device == "cuda:0"
    assert eng.backend == "cuda-mixed"
    assert eng.config.precision == "mixed"
    assert eng.config.spme_order == 6 and eng.config.spme_grid_spacing == 0.65

    eng.setup(box.numbers, box.positions, cell=box.cell.array)
    r = eng.compute(box.positions)
    assert np.isfinite(r["energy"])

    # Engine.optimize plumbs CUDA backend cleanly
    opt = eng.optimize(box.positions, fmax=0.2, max_steps=5)
    assert np.isfinite(opt["energy"]) and opt["steps"] >= 0

    # Calculator accurate on CUDA uses FP64 SPME o6 0.45 A
    calc_acc = ShellffCalculator(device="cuda:0", mode="accurate")
    box.calc = calc_acc
    e_cuda_acc = box.get_potential_energy()
    assert calc_acc.resolved_device == "cuda:0"
    assert calc_acc.backend == "cuda"
    assert calc_acc.config.precision == "fp64"
    assert calc_acc.config.pbc_method == "spme"
    assert calc_acc.config.spme_order == 6 and calc_acc.config.spme_grid_spacing == 0.45
    assert np.isfinite(e_cuda_acc)

    # Explicit device="cuda" on 0D raises ValueError
    mol = molecule("H2O")
    mol.calc = ShellffCalculator(device="cuda:0")
    with pytest.raises(ValueError, match="periodic"):
        mol.get_forces()

    # Explicit device="cuda" + slab_axis raises eagerly on Calculator
    with pytest.raises(ValueError, match="slab_axis"):
        ShellffCalculator(device="cuda:0", slab_axis="z")


# ---------------------------------------------------------------------------
# 5. Asymmetry fixes: atoms.arrays & atoms.info across Calculator and MD
# ---------------------------------------------------------------------------

def test_atoms_metadata_symmetry_calculator_and_md():
    # Water + Na+ with metadata ONLY in atoms.arrays and atoms.info
    atoms = molecule("H2O", cell=[10.0, 10.0, 10.0], pbc=True)
    atoms.translate([3.0, 3.0, 3.0])
    atoms.append(Atom("Na", (6.0, 3.0, 3.0)))
    atoms.new_array("fragment_id", np.array([0, 0, 0, 1], dtype=np.int64))
    atoms.new_array("formal_q", np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
    atoms.info["charge"] = 1

    # ShellffCalculator picks up fragment_id, formal_q, and charge automatically
    atoms.calc = ShellffCalculator(device="cpu", mode="accurate")
    q_calc = atoms.get_charges()
    assert abs(float(q_calc.sum()) - 1.0) < 1e-10

    # ShellffMD picks up atoms.info["charge"], fragment_id, and formal_q automatically
    md = ShellffMD(atoms, device="cpu", mode="accurate")
    snap = md.run(2)
    assert abs(float(snap["charges"].sum()) - 1.0) < 1e-10

    # Also test ShellffMD with ONLY atoms.info["charge"] (auto-assigned formal charges)
    atoms_info_only = molecule("H2O", cell=[10.0, 10.0, 10.0], pbc=True)
    atoms_info_only.translate([3.0, 3.0, 3.0])
    atoms_info_only.append(Atom("Na", (6.0, 3.0, 3.0)))
    atoms_info_only.info["charge"] = 1
    md2 = ShellffMD(atoms_info_only, device="cpu", mode="accurate")
    snap2 = md2.run(1)
    assert abs(float(snap2["charges"].sum()) - 1.0) < 1e-10


# ---------------------------------------------------------------------------
# 6. ShellffMD unified dispatch: CPU/ASE fallback, observers, auto-friction
# ---------------------------------------------------------------------------

def test_shellff_md_cpu_respa_ase_0d_triclinic_and_observers():
    # 1. CPU 3D PBC unconstrained -> RESPA with auto-friction when temperature_K given
    box = _water_box(2)
    md = ShellffMD(box, device="cpu", mode="default", temperature_K=300.0)
    assert md.resolved_device == "cpu"
    assert md.backend == "respa-cpu"
    assert md.system_kind == "water"
    assert md.inner_steps == 2
    assert np.isclose(md.config.friction, 0.01 / units.fs)

    seen = []
    md.attach(lambda: seen.append(md.nsteps), interval=2)
    snap0 = md.run(0)
    assert snap0["step"] == 0 and seen == [0]
    snap = md.run(4)
    assert snap["step"] == 4 and snap["inner_step"] == 8
    assert seen == [0, 2, 4]
    a_out = md.get_atoms()
    assert a_out.info["step"] == 4 and a_out.info["inner_step"] == 8
    assert np.isfinite(a_out.get_potential_energy())

    # 2. 0D molecule with device="auto" -> CPU ASE fallback
    mol = molecule("H2O")
    md_0d = ShellffMD(mol, device="auto", mode="default", temperature_K=300.0)
    assert md_0d.resolved_device == "cpu"
    assert md_0d.backend == "ase-cpu"
    assert md_0d.inner_steps == 1
    s_0d = md_0d.run(3)
    assert s_0d["step"] == 3 and s_0d["positions"].shape == (3, 3)

    # 3. Constrained (FixBondLength) falls back to ASE rather than GPU-resident MD
    box_c = _water_box(2)
    box_c.set_constraint(FixBondLength(0, 1))
    md_c = ShellffMD(box_c, device="cpu", mode="accurate")
    assert md_c.backend == "ase-cpu"
    assert md_c.run(2)["step"] == 2

    # 4. Explicit GPU-only flag on CPU raises clear ValueError
    with pytest.raises(ValueError, match="constrain_xh=True"):
        ShellffMD(_organic_box(), device="cpu", constrain_xh=True, inner_steps=1)
    with pytest.raises(ValueError, match="fast_reciprocal=True"):
        ShellffMD(_water_box(3), device="cpu", fast_reciprocal=True)


# ---------------------------------------------------------------------------
# 7. ShellffMD GPU-resident presets (water & organic), explicit False overrides
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_CUDA, reason="needs a CUDA build and GPU")
@pytest.mark.parametrize(
    ("mode", "exp_prec", "exp_fast_recip", "exp_ord", "exp_gs", "exp_dt_fs", "exp_inner", "exp_wp"),
    [
        ("accurate", "fp64", False, 6, 0.45, 0.25, 1, False),
        ("default", "mixed", False, 6, 0.65, 0.50, 2, True),
        ("standard", "mixed", False, 6, 0.65, 0.50, 2, True),
        ("fast", "mixed", False, 4, 0.65, 0.75, 3, True),
        ("turbo", "mixed", True, 4, 0.65, 0.75, 3, True),
    ],
)
def test_shellff_md_cuda_water_presets(
    mode, exp_prec, exp_fast_recip, exp_ord, exp_gs, exp_dt_fs, exp_inner, exp_wp,
):
    box = _water_box(3)
    md = ShellffMD(box, device="auto", mode=mode, temperature_K=300.0)
    assert md.resolved_device == "cuda:0"
    assert md.backend == "cuda-md"
    assert md.system_kind == "water"
    c = md.config
    assert c.precision == exp_prec
    assert c.fast_reciprocal is exp_fast_recip
    assert c.spme_order == exp_ord
    assert c.spme_grid_spacing == exp_gs
    assert np.isclose(c.timestep, exp_dt_fs * units.fs)
    assert c.inner_steps == exp_inner
    assert c.water_predictor is exp_wp
    assert np.isclose(c.friction, 0.01 / units.fs)

    # Observers batch properly and keep md.atoms synced
    steps_seen = []
    md.attach(lambda: steps_seen.append((md.nsteps, md.atoms.positions[0, 0])), interval=2)
    snap = md.run(6)
    assert snap["step"] == 6 and snap["inner_step"] == 6 * exp_inner
    assert [s for s, _ in steps_seen] == [0, 2, 4, 6]
    assert np.all(np.isfinite(snap["forces"])) and np.all(np.isfinite(snap["charges"]))


@pytest.mark.skipif(not HAS_CUDA, reason="needs a CUDA build and GPU")
@pytest.mark.parametrize(
    ("mode", "exp_prec", "exp_fast_recip", "exp_dt_fs", "exp_inner", "exp_xh", "exp_hmr", "exp_corr", "exp_xltol"),
    [
        ("accurate", "fp64", False, 0.25, 1, False, None, 0, 1e-3),
        ("default", "mixed", False, 0.75, 3, False, None, 2, 3e-3),
        ("fast", "mixed", False, 1.50, 1, True, None, 2, 5e-3),
        ("turbo", "mixed", True, 2.00, 1, True, 3.0, 2, 6e-3),
    ],
)
def test_shellff_md_cuda_organic_presets_and_false_overrides(
    mode, exp_prec, exp_fast_recip, exp_dt_fs, exp_inner, exp_xh, exp_hmr, exp_corr, exp_xltol,
):
    org = _organic_box()
    md = ShellffMD(org, device="cuda:0", mode=mode)
    assert md.resolved_device == "cuda:0"
    assert md.backend == "cuda-md"
    assert md.system_kind == "organic"
    c = md.config
    assert c.precision == exp_prec
    assert c.fast_reciprocal is exp_fast_recip
    assert np.isclose(c.timestep, exp_dt_fs * units.fs)
    assert c.inner_steps == exp_inner
    assert c.constrain_xh is exp_xh
    assert c.hmr_mass == exp_hmr
    assert c.corrector_steps == exp_corr
    assert c.xl_charge_tol == exp_xltol

    snap = md.run(4)
    assert snap["step"] == 4
    assert np.all(np.isfinite(snap["forces"])) and np.all(np.isfinite(snap["charges"]))


@pytest.mark.skipif(not HAS_CUDA, reason="needs a CUDA build and GPU")
def test_shellff_md_cuda_explicit_false_and_triclinic_fallback():
    org = _organic_box()
    # Explicit False overrides turbo preset booleans & HMR
    md = ShellffMD(org, device="cuda:0", mode="turbo", fast_reciprocal=False, hmr_mass=False)
    assert md.config.fast_reciprocal is False
    assert md.config.hmr_mass is None
    assert md.config.constrain_xh is True  # inherited from turbo
    assert md.run(2)["step"] == 2

    # Triclinic 3D PBC cell falls back cleanly to RESPA/ASE on CUDA
    tri = _water_box(2)
    tri.cell[1, 0] = 0.5
    md_tri = ShellffMD(tri, device="auto", mode="default")
    assert md_tri.resolved_device == "cuda:0"
    assert md_tri.backend == "respa-cuda"
    assert md_tri.run(2)["step"] == 2

    # FixAtoms stays on GPU-resident cuda-md
    box_fix = _water_box(3)
    box_fix.set_constraint(FixAtoms(indices=[0, 1, 2]))
    md_fix = ShellffMD(box_fix, device="cuda:0", mode="default")
    assert md_fix.backend == "cuda-md"
    p0 = box_fix.positions[:3].copy()
    snap = md_fix.run(3)
    np.testing.assert_allclose(snap["positions"][:3], p0, atol=1e-12)


# ---------------------------------------------------------------------------
# 8. Backwards compatibility & DeprecationWarnings
# ---------------------------------------------------------------------------

def test_backwards_compatibility_deprecation_warnings():
    with pytest.warns(DeprecationWarning, match="make_ase_calculator"):
        calc = make_ase_calculator(device="cpu")
    assert isinstance(calc, ShellffCalculator)

    with pytest.warns(DeprecationWarning, match="pbc_backend"):
        calc_pb = ShellffCalculator(pbc_backend="cpu")
    assert calc_pb.resolved_device == "cpu" and calc_pb.config.precision == "fp64"

    box = _water_box(2)
    box.calc = ShellffCalculator(device="cpu", mode="accurate")
    with pytest.warns(DeprecationWarning, match="ShellffRESPA"):
        respa = ShellffRESPA(box, 0.5 * units.fs, inner_steps=2)
    respa.run(1)

    if HAS_CUDA:
        box3 = _water_box(3)
        with pytest.warns(DeprecationWarning, match="ShellffCudaMD"):
            legacy_md = ShellffCudaMD(box3, 0.25 * units.fs, mixed=True)
        assert legacy_md.run(2)["step"] == 2

        with pytest.warns(DeprecationWarning, match="mixed"):
            md_legacy_kw = ShellffMD(box3, device="cuda:0", mixed=False, mode="default")
        assert md_legacy_kw.config.precision == "fp64"


def test_from_xyz_and_solid_slab_md():
    xyz = "3\nwater\nO 0.0 0.0 0.0\nH 0.957 0.0 0.0\nH -0.240 0.927 0.0\n"
    eng = ShellffEngine.from_xyz(xyz, device="auto", mode="fast")
    assert eng.resolved_device == "cpu"
    assert eng.config.far_field == "fmm"
    assert np.isfinite(eng.compute(eng.pos)["energy"])

    # Pure bond-free solid (NaCl ions in >9 A cubic cell): inner_steps stays 1
    ions = Atoms(
        "NaClNaCl",
        positions=[[1.0, 1.0, 1.0], [4.0, 1.0, 1.0], [1.0, 4.0, 1.0], [4.0, 4.0, 1.0]],
        cell=[10.5, 10.5, 10.5],
        pbc=True,
    )
    ions.new_array("fragment_id", np.arange(4, dtype=np.int64))
    ions.new_array("formal_q", np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64))
    md_ions = ShellffMD(ions, device="auto", mode="default")
    assert md_ions.system_kind == "pure_solid"
    assert md_ions.inner_steps == 1
    if HAS_CUDA:
        assert md_ions.backend == "cuda-md"
    assert md_ions.run(2)["step"] == 2

    # Slab axis with GPU-resident ShellffMD on water box
    if HAS_CUDA:
        slab_water = _water_box(3)
        slab_water.cell[2, 2] = 18.0
        md_slab = ShellffMD(slab_water, device="auto", mode="default", slab_axis="z")
        assert md_slab.resolved_device == "cuda:0"
        assert md_slab.backend == "cuda-md"
        assert md_slab.config.slab_axis == 2
        assert md_slab.run(2)["step"] == 2


# ---------------------------------------------------------------------------
# 9. Edge-case & regression tests
# ---------------------------------------------------------------------------

def test_explicit_charge_overrides_atoms_info_and_detects_metadata_mutation():
    atoms = molecule("H2O", cell=[10.0, 10.0, 10.0], pbc=True)
    atoms.translate([3.0, 3.0, 3.0])
    atoms.append(Atom("Na", (6.0, 3.0, 3.0)))
    atoms.info["charge"] = 0

    # Explicit charge=+1 overrides atoms.info["charge"]=0 on both Calculator and CPU MD
    atoms.calc = ShellffCalculator(charge=+1, device="cpu", mode="accurate")
    assert abs(float(atoms.get_charges().sum()) - 1.0) < 1e-10

    md_cpu = ShellffMD(atoms, charge=+1, device="cpu", mode="accurate")
    assert abs(float(md_cpu.run(1)["charges"].sum()) - 1.0) < 1e-10

    # Dynamic in-place mutation of formal_q and atoms.info["charge"] without moving positions
    mut = molecule("H2O", cell=[10.0, 10.0, 10.0], pbc=True)
    mut.translate([3.0, 3.0, 3.0])
    mut.append(Atom("Fe", (6.0, 3.0, 3.0)))
    mut.new_array("fragment_id", np.array([0, 0, 0, 1], dtype=np.int64))
    mut.new_array("formal_q", np.array([0.0, 0.0, 0.0, 2.0], dtype=np.float64))
    mut.info["charge"] = 2
    mut.calc = ShellffCalculator(device="cpu", mode="accurate")
    e1 = mut.get_potential_energy()
    assert abs(float(mut.get_charges().sum()) - 2.0) < 1e-10

    mut.arrays["formal_q"][:] = [0.0, 0.0, 0.0, 3.0]
    mut.info["charge"] = 3
    e2 = mut.get_potential_energy()
    assert abs(float(mut.get_charges().sum()) - 3.0) < 1e-10
    assert e1 != e2


def test_md_0d_pbc_only_validation_empty_atoms_and_from_mode_overrides():
    mol = molecule("H2O")
    # ShellffCalculator(..., atoms=mol) eagerly resolves 0D device="auto" -> "cpu"
    calc_0d = ShellffCalculator(mode="accurate", atoms=mol)
    assert calc_0d.resolved_device == "cpu"

    # ShellffMD eagerly rejects PBC-only knobs on 0D systems
    with pytest.raises(ValueError, match="slab_axis"):
        ShellffMD(mol, slab_axis="z")
    with pytest.raises(ValueError, match="electric_field"):
        ShellffMD(mol, electric_field=(0.1, 0.0, 0.0))
    with pytest.raises(ValueError, match="xl_charge_tol"):
        ShellffMD(mol, xl_charge_tol=1e-3)

    # ShellffMD rejects xl_kappa without xl_charge_tol on CPU
    with pytest.raises(ValueError, match="xl_kappa"):
        ShellffMD(_water_box(2), device="cpu", xl_kappa=0.8)

    # Empty Atoms rejected consistently
    with pytest.raises(ValueError, match="at least one atom"):
        ShellffMD(Atoms(), device="cpu")
    with pytest.raises(ValueError, match="at least one atom"):
        ShellffMD(Atoms(cell=[12.0, 12.0, 12.0], pbc=True), device="auto")

    # 1-atom periodic system works cleanly
    ar = Atoms("Ar", positions=[[5.0, 5.0, 5.0]], cell=[12.0, 12.0, 12.0], pbc=True)
    md_ar = ShellffMD(ar, device="auto", mode="default")
    assert md_ar.system_kind == "pure_solid"
    assert md_ar.run(2)["step"] == 2

    # ShellffConfig.from_mode clears preset water_predictor on inner_steps=1 & resolves device="auto"
    c_i1 = ShellffConfig.from_mode("fast", target="md", system_kind="water", inner_steps=1)
    assert c_i1.inner_steps == 1 and c_i1.water_predictor is False
    assert c_i1.device in ("cpu", "cuda:0")
    c_auto = ShellffConfig.from_mode("default", target="calculator", device="auto")
    assert c_auto.device == ("cuda:0" if cuda_is_available() else "cpu")


def test_observers_coprime_intervals_and_late_step0_attachment():
    box = _water_box(3) if HAS_CUDA else _water_box(2)
    dev = "cuda:0" if HAS_CUDA else "cpu"
    md = ShellffMD(box, device=dev, mode="default")
    s3, s5 = [], []
    md.attach(lambda: s3.append(md.nsteps), interval=3)
    md.run(0)
    md.attach(lambda: s5.append(md.nsteps), interval=5)
    md.run(15)
    assert s3 == [0, 3, 6, 9, 12, 15]
    assert s5 == [0, 5, 10, 15]


@pytest.mark.skipif(not HAS_CUDA, reason="needs a CUDA build and GPU")
def test_light_heavy_atoms_bh3_hmr_safety_in_turbo_mode():
    r = 1.19
    bh3_pos = [
        [0.0, 0.0, 0.0],
        [r, 0.0, 0.0],
        [-0.5 * r, 0.8660254 * r, 0.0],
        [-0.5 * r, -0.8660254 * r, 0.0],
    ]
    box = Atoms(cell=[11.0, 11.0, 11.0], pbc=True)
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                m = Atoms("BH3", positions=bh3_pos)
                m.translate([(ix + 0.5) * 5.5, (iy + 0.5) * 5.5, (iz + 0.5) * 5.5])
                box += m
    md = ShellffMD(box, device="cuda:0", mode="turbo")
    assert md.system_kind == "organic"
    assert md.config.hmr_mass is None
    assert md.config.constrain_xh is True
    snap = md.run(3)
    assert snap["step"] == 3 and np.all(np.isfinite(snap["forces"]))


