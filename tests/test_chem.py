import numpy as np
import pytest

from microsolvation_playground import chem, solvents


def test_parse_standard_xyz_with_charge_in_comment():
    p = chem.parse_xyz("3\ncharge=-1 mult=1\nO 0 0 0\nH 0 0 0.97\nH 0.9 0 -0.3\n")
    assert p["symbols"] == ["O", "H", "H"]
    assert p["pos"].shape == (3, 3)
    assert p["charge"] == -1 and p["spin"] == 1


def test_parse_bare_lines_and_labels():
    p = chem.parse_xyz("C1 0.0 0.0 0.0\ncl 1.8, 0, 0\n8 0 0 1.2\n")
    assert list(p["z"]) == [6, 17, 8]


@pytest.mark.parametrize("text", ["", "2\n\nO 0 0 0\n", "1\n\nXx 0 0 0\n", "1\n\nO 0 0 a\n"])
def test_parse_errors(text):
    with pytest.raises(chem.StructureError):
        chem.parse_xyz(text)


def test_roundtrip_and_fragments():
    z = [8, 1, 1, 8, 1, 1]
    pos = np.array([[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59],
                    [0, 0, 3.0], [0, 0.76, 3.59], [0, -0.76, 3.59]], dtype=float)
    p = chem.parse_xyz(chem.write_xyz(z, pos, "two waters"))
    assert np.allclose(p["pos"], pos)
    assert list(chem.fragments(z, pos)) == [0, 0, 0, 1, 1, 1]


def test_formal_charge_guess_sums_to_total():
    z = [6, 6, 8, 8, 1, 1, 1]
    pos = np.array([[0, 0, 0], [1.53, 0, 0], [2.13, 1.1, 0], [2.13, -1.1, 0],
                    [-0.37, 1.02, 0], [-0.37, -0.51, 0.89], [-0.37, -0.51, -0.89]])
    fc, _ = chem.guess_formal_charges(z, pos, -1)
    assert fc.sum() == -1 and set(np.nonzero(fc)[0]) <= {2, 3}
    info = chem.describe(z, pos, -1)
    assert info["formula"] == "C2H3O2" and sum(info["formal_charges"]) == pytest.approx(-1) and info["spin"] == 1


def test_solvent_catalog():
    assert len(solvents.summary()) == 122
    w = solvents.get("water")
    assert w["z"] == [8, 1, 1] and len(w["coords"]) == 3
    assert solvents.get("H2O")["key"] == "water"  # alias
