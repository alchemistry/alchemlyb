"""GOMC parser tests."""

import numpy as np
import pytest
from alchemtest.gomc import load_benzene
from numpy.testing import assert_allclose

from alchemlyb.parsing.gomc import extract, extract_dHdl, extract_u_nk
from alchemlyb.postprocessors.units import R_kJmol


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


def test_gomc_without_pv_and_with_blank_lines(tmp_path):
    """Test GOMC NVT output without PV column and with leading/empty lines."""
    content = (
        "\n"
        "#T = 298.0000(K), Lambda State 0: (lambda Coulomb, lambda VDW) = (0.0,0.0)\n"
        "#Steps Total_En(kJ/mol) dU/dL(Coulomb=0.0) dU/dL(VDW=0.0) "
        "DelE(L->(0.0,0.0)) DelE(L->(0.0,0.5))\n"
        "\n"
        "1000 -10.0 2.0 -1.0 0.0 3.0\n"
        "2000 -12.0 4.0 -2.0 0.0 5.0\n"
        "\n"
    )
    dat = tmp_path / "gomc_nvt.dat"
    dat.write_text(content)

    T = 298.0
    beta = 1.0 / (R_kJmol * T)
    u_nk = extract_u_nk(str(dat), T=T)
    assert u_nk.shape == (2, 2)
    assert_allclose(u_nk[(0.0, 0.0)].to_numpy(), beta * np.array([-10.0, -12.0]))
    assert_allclose(u_nk[(0.0, 0.5)].to_numpy(), beta * np.array([-7.0, -7.0]))

    dHdl = extract_dHdl(str(dat), T=T)
    assert dHdl.shape == (2, 2)
    assert_allclose(dHdl["Coulomb"].to_numpy(), beta * np.array([2.0, 4.0]))


def test_gomc_without_total_energy_or_pv(tmp_path):
    """Test GOMC output without Total_En or PV columns."""
    content = (
        "#T = 300.0000(K), Lambda State 1: (lambda Coulomb, lambda VDW) = (0.0,0.5)\n"
        "#Steps dU/dL(Coulomb=0.0) dU/dL(VDW=0.5) "
        "DelE(L->(0.0,0.0)) DelE(L->(0.0,0.5))\n"
        "1000 1.5 -0.5 -2.0 0.0\n"
    )
    dat = tmp_path / "gomc_no_u.dat"
    dat.write_text(content)

    T = 300.0
    beta = 1.0 / (R_kJmol * T)
    u_nk = extract_u_nk(str(dat), T=T)
    assert u_nk.shape == (1, 2)
    assert_allclose(u_nk[(0.0, 0.0)].to_numpy(), [beta * -2.0])
    assert_allclose(u_nk[(0.0, 0.5)].to_numpy(), [0.0])


def test_gomc_missing_state_header(tmp_path):
    """Test that a GOMC file without a Lambda State header raises ValueError."""
    dat = tmp_path / "gomc_no_state.dat"
    dat.write_text("#Steps Total_En(kJ/mol)\n1000 -10.0\n")

    with pytest.raises(ValueError, match="Could not find lambda state header"):
        extract_u_nk(str(dat), T=298.0)
