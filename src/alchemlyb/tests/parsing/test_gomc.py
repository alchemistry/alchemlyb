"""GOMC parser tests."""

import pytest
from alchemtest.gomc import load_benzene

from alchemlyb.parsing.gomc import extract, extract_dHdl, extract_u_nk


def test_dHdl():
    """Test that dHdl has the correct form when extracted from files."""
    dataset = load_benzene()

    for filename in dataset["data"]:
        dHdl = extract_dHdl(filename, T=298)

        assert dHdl.index.names == ["time", "Coulomb-lambda", "VDW-lambda"]
        assert dHdl.shape == (1000, 2)


def test_u_nk():
    """Test that u_nk has the correct form when extracted from files."""
    dataset = load_benzene()

    for filename in dataset["data"]:
        u_nk = extract_u_nk(filename, T=298)

        assert u_nk.index.names == ["time", "Coulomb-lambda", "VDW-lambda"]
        assert u_nk.shape == (1000, 23)


def test_extract():
    """Test that u_nk and dHdl have the correct form when extracted from files."""
    dataset = load_benzene()

    df_dict = extract(dataset["data"][0], T=298)

    assert df_dict["u_nk"].index.names == ["time", "Coulomb-lambda", "VDW-lambda"]
    assert df_dict["u_nk"].shape == (1000, 23)
    assert df_dict["dHdl"].index.names == ["time", "Coulomb-lambda", "VDW-lambda"]
    assert df_dict["dHdl"].shape == (1000, 2)


def test_crafted_header_rejects_code_execution(tmp_path):
    """Ensure non-literal expressions in GOMC headers are not evaluated (gh-474)."""
    bad_state = tmp_path / "bad_state.dat"
    bad_state.write_text(
        "#T = 298.0 (K) State 0: (Coulomb, VDW) = (__import__('os').getpid(), 0.0)\n"
        "#Steps Total_En dU/dL(Coulomb) dU/dL(VDW)\n"
        "0 0.0 0.0 0.0\n"
    )
    with pytest.raises((ValueError, SyntaxError)):
        extract_dHdl(str(bad_state), T=298)

    bad_col = tmp_path / "bad_col.dat"
    bad_col.write_text(
        "#T = 298.0 (K) State 0: (Coulomb, VDW) = (0.0, 0.0)\n"
        "#Steps Total_En DelE(0.0,0.0->(__import__('os').getpid(),0.0))\n"
        "0 0.0 0.0\n"
    )
    with pytest.raises((ValueError, SyntaxError)):
        extract_u_nk(str(bad_col), T=298)
