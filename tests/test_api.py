"""Public API surface: version, exports, import cost."""

import subprocess
import sys

import stratoquant as sq
from stratoquant._version import __version__


def test_version_is_single_sourced():
    assert sq.__version__ == __version__


def test_every_exported_name_resolves():
    for name in sq.__all__:
        assert getattr(sq, name) is not None, name


def test_all_has_no_duplicates():
    assert len(sq.__all__) == len(set(sq.__all__))


def test_star_import():
    namespace = {}
    exec("from stratoquant import *", namespace)
    assert "black_scholes_price" in namespace
    assert "VolSurface" in namespace


def test_unknown_attribute_raises_attribute_error():
    import pytest

    with pytest.raises(AttributeError):
        sq.does_not_exist  # noqa: B018


def test_import_does_not_load_heavy_dependencies():
    code = (
        "import sys, stratoquant; "
        "heavy = [m for m in ('matplotlib', 'statsmodels', 'arch', 'yfinance', 'scipy') "
        "if m in sys.modules]; "
        "print(','.join(heavy))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
