"""Tests that the layers of the code base only import downward.

The layers, from the top (see `AGENTS.md`): the app and its pages
(`app`, `vpages`, `datastore`), `plots`, `selection`, `compute`, and the
plotting `widgets`. A module may import from the layers below it but not
from the ones above, so that `plots`, `widgets` and `compute` can be used
in a notebook without the application.

The check reads the source with `ast`, so it finds every import, also one
made inside a function, and a relative one.
"""

import ast
from pathlib import Path

import pytest

import tseda

SOURCE = Path(tseda.__file__).parent

APPLICATION = {"tseda.vpages", "tseda.datastore", "tseda.app"}
SELECTION = {
    "tseda.selection",
    "tseda.selection_model",
    "tseda.selection_store",
}
PLOTTING_LIBRARIES = {"panel", "holoviews", "bokeh"}

# Modules (a package or a file) and the modules they must not import.
FORBIDDEN = {
    "compute": APPLICATION
    | SELECTION
    | {"tseda.plots", "tseda.widgets"}
    | PLOTTING_LIBRARIES,
    "widgets": APPLICATION | SELECTION | {"tseda.plots"},
    "plots": APPLICATION | SELECTION,
    "selection.py": APPLICATION | {"tseda.plots", "tseda.widgets"},
    "selection_model.py": APPLICATION | {"tseda.plots", "tseda.widgets"},
    "selection_store.py": APPLICATION | {"tseda.plots", "tseda.widgets"},
}


def module_name(path: Path) -> str:
    """Return the dotted name of the module in `path`."""
    relative = path.relative_to(SOURCE.parent).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def imported_modules(source: str, module: str, is_package: bool) -> set[str]:
    """Return the names of the modules that `source` imports.

    For `from a import b` both `a` and `a.b` are returned, because `b` may be
    a module. A relative import is made absolute with `module`, the dotted
    name of the importing module.

    Args:
        source: Python source code.
        module: Dotted name of the module the source belongs to.
        is_package: Whether the module is an `__init__.py`.

    Returns:
        Absolute names of the imported modules.
    """
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                package = module.split(".")
                if not is_package:
                    package = package[:-1]
                package = package[: len(package) - (node.level - 1)]
                base = ".".join(
                    [*package, *([node.module] if node.module else [])]
                )
            found.add(base)
            found.update(f"{base}.{alias.name}" for alias in node.names)
    return found


def violations(imported: set[str], forbidden: set[str]) -> list[str]:
    """Return the imported modules that are, or are inside, a forbidden one."""
    return sorted(
        name
        for name in imported
        if any(name == bad or name.startswith(f"{bad}.") for bad in forbidden)
    )


def files_of(target: str) -> list[Path]:
    """Return the Python files of a package or the file itself."""
    path = SOURCE / target
    if path.is_dir():
        return sorted(path.rglob("*.py"))
    return [path]


def test_the_layers_to_check_exist():
    for target in FORBIDDEN:
        assert files_of(target), target
        assert all(path.exists() for path in files_of(target)), target


@pytest.mark.parametrize("target", sorted(FORBIDDEN))
def test_a_layer_does_not_import_the_layers_above_it(target):
    found = {}
    for path in files_of(target):
        imported = imported_modules(
            path.read_text(),
            module_name(path),
            is_package=path.name == "__init__.py",
        )
        bad = violations(imported, FORBIDDEN[target])
        if bad:
            found[str(path.relative_to(SOURCE))] = bad
    assert found == {}


# The checker itself: it must find what it is meant to find.


@pytest.mark.parametrize(
    "line",
    [
        "from tseda.vpages import stats",
        "from tseda.vpages.stats import OnewayStats",
        "import tseda.datastore",
        "import tseda.app as app",
        "from tseda import vpages",
        "from tseda import datastore, config",
        "from .. import app",
        "from ..datastore import DataStore",
    ],
)
def test_the_check_finds_an_import_of_the_application(line):
    imported = imported_modules(line, "tseda.plots.stats", is_package=False)
    assert violations(imported, APPLICATION) != []


@pytest.mark.parametrize(
    "line",
    [
        "from tseda.selection import Highlight",
        "from tseda.selection_model import Selection",
        "import tseda.selection_model",
        "from tseda import selection_model",
    ],
)
@pytest.mark.parametrize("layer", ["compute", "widgets", "plots"])
def test_the_check_finds_an_import_of_the_selection(layer, line):
    imported = imported_modules(line, f"tseda.{layer}.x", is_package=False)
    assert violations(imported, FORBIDDEN[layer]) != []


def test_the_check_does_not_mistake_a_module_with_a_similar_name():
    imported = imported_modules(
        "from tseda.selection_tools import x", "tseda.plots.x", False
    )
    assert violations(imported, SELECTION) == []


def test_the_check_finds_an_import_inside_a_function():
    source = "def late():\n    from tseda.datastore import DataStore\n"
    imported = imported_modules(source, "tseda.compute.x", is_package=False)
    assert "tseda.datastore" in violations(imported, APPLICATION)


def test_the_check_resolves_relative_imports_in_a_package_init():
    imported = imported_modules(
        "from . import vpages\nfrom .core import View\n",
        "tseda.plots",
        is_package=True,
    )
    assert "tseda.plots.vpages" in imported
    assert "tseda.plots.core" in imported
    assert violations(imported, APPLICATION) == []


def test_the_check_resolves_a_relative_import_out_of_a_package():
    imported = imported_modules(
        "from .. import vpages\n", "tseda.plots.stats", is_package=False
    )
    assert violations(imported, APPLICATION) == ["tseda.vpages"]


@pytest.mark.parametrize(
    "line",
    [
        "from tseda.compute import windowed_stat",
        "from tseda.widgets import WindowedCurves",
        "import tseda.config",
        "from tseda import config",
        "from .stats import OnewayStatsPlot",
        "import pandas as pd",
    ],
)
def test_the_check_lets_the_layers_below_through(line):
    imported = imported_modules(line, "tseda.plots.stats", is_package=False)
    assert violations(imported, APPLICATION | {"tseda.selection"}) == []


def test_the_check_finds_a_plotting_library_in_compute():
    imported = imported_modules(
        "import panel as pn\nfrom bokeh.models import Range1d\n",
        "tseda.compute.stats",
        is_package=False,
    )
    assert violations(imported, FORBIDDEN["compute"]) == [
        "bokeh.models",
        "bokeh.models.Range1d",
        "panel",
    ]
