"""Uniform-field coupling for periodic water and mobile ions."""

import os

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("msp_core")

from shellff import ShellffEngine


CELL = np.array([[12.0, 0, 0], [0.4, 11.6, 0], [0.7, -0.5, 12.1]])
POS = np.array([[5.2, 4, 4], [6.0, 4.5, 4.1], [5.3, 3.05, 4.15], [2.7, 4, 4], [8.3, 4.4, 4]])
FIELD = np.array([0.03, -0.02, 0.01])


@pytest.fixture
def engine():
    return ShellffEngine().setup(
        [8, 1, 1, 11, 17], POS, cell=CELL, fragment_ids=[0, 0, 0, 1, 2],
        formal_charges=[0, 0, 0, 1, -1],
    )


def evaluate(engine, field, pos=POS, cell=CELL, backend="cpu"):
    engine.reset_warm_start()
    return engine.compute(pos, cell=cell, pbc_method="spme", pbc_backend=backend,
                          electric_field=field, spme_grid_spacing=0.6, pcg_tol=1e-12)


def test_uniform_field_response_and_branch(engine):
    plus = evaluate(engine, FIELD)
    minus = evaluate(engine, -FIELD)
    zero = evaluate(engine, [0.0] * 3)
    engine.reset_warm_start()
    default = engine.compute(POS, pbc_method="spme", spme_grid_spacing=0.6, pcg_tol=1e-12)
    for key in ("charges", "forces", "energy", "stress"):
        np.testing.assert_allclose(default[key], zero[key], atol=1e-12, rtol=0)
    assert np.max(abs(plus["charges"][3:] - minus["charges"][3:])) > 1e-8
    np.testing.assert_allclose(plus["charges"] + minus["charges"], 2 * zero["charges"], atol=1e-11, rtol=0)
    assert abs(plus["charges"].sum()) < 1e-12
    # A mesh breaks continuous translation symmetry. Check the exact sum
    # with direct Ewald and confirm that the SPME residual decreases.
    direct = engine.compute(POS, pbc_method="direct", electric_field=FIELD)
    fine = engine.compute(POS, pbc_method="spme", electric_field=FIELD, spme_grid_spacing=0.3)
    np.testing.assert_allclose(direct["forces"].sum(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(fine["forces"].sum(axis=0), 0.0, atol=5e-6)
    np.testing.assert_allclose(plus["charges"], direct["charges"], atol=1e-6, rtol=0)

    # Translate one Cl- by a lattice vector. Only the formal carrier changes
    # the energy branch. Its charge transfer with water still uses the local image.
    shifted = POS.copy()
    shifted[4] += CELL[0]
    image = evaluate(engine, FIELD, shifted)
    np.testing.assert_allclose(image["energy"] - plus["energy"], FIELD @ CELL[0], atol=1e-10, rtol=0)
    for key in ("charges", "forces"):
        np.testing.assert_allclose(image[key], plus[key], atol=1e-10, rtol=0)


def test_field_forces_stress_and_dipole_from_finite_differences(engine):
    result = evaluate(engine, FIELD)
    h = 1e-5
    for atom, axis in [(1, 1), (3, 0), (4, 2)]:
        delta = np.zeros_like(POS)
        delta[atom, axis] = h
        ep = evaluate(engine, FIELD, POS + delta)["energy"]
        em = evaluate(engine, FIELD, POS - delta)["energy"]
        assert result["forces"][atom, axis] == pytest.approx((em - ep) / (2 * h), abs=2e-6)
    stretch = np.diag([h, 0, 0])
    ep, em = [evaluate(engine, FIELD, POS @ s, CELL @ s)["energy"]
              for s in (np.eye(3) + stretch, np.eye(3) - stretch)]
    assert result["virial"][0, 0] == pytest.approx((ep - em) / (2 * h), abs=2e-6)

    # All active charge transfer pairs are in the home image for POS.
    # The native dipoles include both permanent and induced moments.
    moments = engine.model.eval(POS, cell=CELL, electric_field=FIELD,
                                pbc_method="spme", spme_grid_spacing=0.6)["dipoles"]
    moment = result["charges"] @ POS + np.sum(moments, axis=0)
    for axis, delta in enumerate(h * np.eye(3)):
        ep = evaluate(engine, FIELD + delta)["energy"]
        em = evaluate(engine, FIELD - delta)["energy"]
        assert moment[axis] == pytest.approx((em - ep) / (2 * h), abs=2e-6)


def test_field_input_validation(engine):
    with pytest.raises(ValueError, match="finite"):
        evaluate(engine, [0.0, np.nan, 0.0])
    with pytest.raises(ValueError, match="periodic"):
        engine.model.eval(POS, electric_field=FIELD)


@pytest.mark.skipif(os.environ.get("SHELLFF_TEST_CUDA") != "1", reason="needs a CUDA build and GPU")
@pytest.mark.parametrize("backend", ["cuda", "cuda-mixed"])
def test_field_gpu_matches_cpu(engine, backend):
    cpu = evaluate(engine, FIELD)
    gpu = evaluate(engine, FIELD, backend=backend)
    np.testing.assert_allclose(gpu["charges"], cpu["charges"], atol=1e-10, rtol=0)
    for key in ("energy", "forces", "stress"):
        np.testing.assert_allclose(gpu[key], cpu[key], atol=1e-9 if backend == "cuda" else 1e-6, rtol=0)


@pytest.mark.parametrize("backend", ["cpu", "cuda", "cuda-mixed"])
def test_periodic_charge_predictor_guard_and_refresh(engine, backend):
    if backend != "cpu" and os.environ.get("SHELLFF_TEST_CUDA") != "1":
        pytest.skip("needs a CUDA build and GPU")
    opts = dict(pbc_method="spme", pbc_backend=backend, spme_grid_spacing=0.6,
                pcg_tol=1e-11, electric_field=FIELD)
    predictor = dict(**opts, charge_predict_tol=1e-6)
    frames = []
    for step in range(22):
        pos = POS.copy()
        pos[1, 1] += 0.001 * np.sin(step)
        if step == 21:
            pos[3, 0] -= 1.0  # Sudden change in Na-water contacts.
        result = engine.compute(pos, **predictor)
        frames.append((pos, result))
        assert abs(result["charges"].sum()) < 1e-12
        assert 0 <= result["charge_residual"] <= 1e-6

    modes = [r["charge_prediction"] for _, r in frames]
    assert modes == ["warmup"] * 4 + ["accepted"] * 15 + ["refresh", "accepted", "fallback"]
    assert all(0 < r["pcg_iters"] <= 6 for _, r in frames[4:19])
    for index in (4, 18, 19, 21):
        pos, result = frames[index]
        expected = engine.compute(pos, **opts)
        assert "charge_prediction" not in expected
        strict = modes[index] in ("refresh", "fallback")
        if strict:
            assert result["charge_residual"] < 1.01e-11
        for key, limit in (("charges", 1e-6), ("induced_dipoles", 4e-6),
                           ("forces", 1e-5), ("stress", 2e-8), ("energy", 1e-9)):
            np.testing.assert_allclose(result[key], expected[key], rtol=0,
                                       atol=1e-9 if strict else limit)

    assert engine.compute(POS, **predictor)["charge_prediction"] == "warmup"
    for _ in range(4):
        repeated = engine.compute(POS, **predictor)
    assert repeated["charge_prediction"] == "accepted"
    assert repeated["pcg_iters"] == 0
    engine.reset_warm_start()
    assert engine.compute(POS, **predictor)["charge_prediction"] == "warmup"


def test_periodic_charge_predictor_validation(engine):
    for tol in (0, -1, 1e-14, np.inf, np.nan, 1.0):
        with pytest.raises(ValueError, match="charge_predict_tol"):
            engine.compute(POS, charge_predict_tol=tol, pcg_tol=1e-11)
    with pytest.raises(ValueError, match="tcg_steps"):
        engine.compute(POS, charge_predict_tol=1e-6, tcg_steps=2)
    with pytest.raises(ValueError, match="periodic cell"):
        engine.model.eval(POS, charge_predict_tol=1e-6)
