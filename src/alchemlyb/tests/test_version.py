import alchemlyb


def test_version():
    assert hasattr(alchemlyb, "__version__")
    assert len(alchemlyb.__version__) > 0


def test_version__version__():
    import alchemlyb._version

    assert alchemlyb.__version__ == alchemlyb._version.__version__
