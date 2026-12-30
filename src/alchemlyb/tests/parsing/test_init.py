"""Tests for parsing package decorators."""

import pandas as pd

from alchemlyb.parsing import _init_attrs, _init_attrs_dict


def test_init_attrs_dataframe_and_none():
    """Test _init_attrs sets attrs on DataFrame and passes None through."""

    @_init_attrs
    def dummy_parser(outfile: str, T: float, return_none: bool = False):
        if return_none:
            return None
        return pd.DataFrame({"a": [1.0]})

    df = dummy_parser("dummy.xvg", 300.0)
    assert df is not None
    assert df.attrs == {"temperature": 300.0, "energy_unit": "kT"}

    assert dummy_parser("dummy.xvg", 300.0, return_none=True) is None


def test_init_attrs_dict_with_none():
    """Test _init_attrs_dict sets attrs on DataFrames and preserves None values."""

    @_init_attrs_dict
    def dummy_extract(outfile: str, T: float):
        return {"u_nk": pd.DataFrame({"a": [1.0]}), "dHdl": None}

    res = dummy_extract("dummy.xvg", 310.0)
    assert res["u_nk"] is not None
    assert res["u_nk"].attrs == {"temperature": 310.0, "energy_unit": "kT"}
    assert res["dHdl"] is None
