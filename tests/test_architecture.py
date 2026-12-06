"""
Enforce the package layering: a subpackage may only import, at module level,
from subpackages in its allowed set. Function-level (lazy) imports of ``plots``
from ``.plot()`` convenience methods are permitted and not checked here.
"""

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "stratoquant"

ALLOWED = {
    "core": set(),
    "data": {"core"},
    "pricing": {"core"},
    "volatility": {"core", "pricing"},
    "calibration": {"core", "pricing", "volatility"},
    "stats": {"core"},
    "tech_analysis": {"core"},
    "portfolio": {"core"},
    "backtesting": {"core", "portfolio", "tech_analysis"},
    "plots": {"core", "pricing", "volatility", "portfolio", "tech_analysis"},
}


def _module_level_internal_imports(path: Path, subpackage: str) -> set[str]:
    """Subpackages imported at module level by a file inside ``subpackage``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = set()
    for node in tree.body:  # module level only
        if isinstance(node, ast.ImportFrom):
            if node.level == 2 and node.module:  # from ..x import y
                found.add(node.module.split(".")[0])
            elif node.level == 0 and node.module and node.module.startswith("stratoquant."):
                found.add(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("stratoquant."):
                    found.add(alias.name.split(".")[1])
    return found - {subpackage}


@pytest.mark.parametrize("subpackage", sorted(ALLOWED))
def test_layering(subpackage):
    files = list((PACKAGE / subpackage).glob("*.py"))
    assert files, f"no modules found for {subpackage}"
    for path in files:
        imported = _module_level_internal_imports(path, subpackage)
        illegal = imported - ALLOWED[subpackage]
        assert not illegal, f"{path.name} in {subpackage} imports {illegal}"


def test_every_subpackage_is_covered():
    on_disk = {p.name for p in PACKAGE.iterdir() if (p / "__init__.py").exists()}
    assert on_disk == set(ALLOWED)
