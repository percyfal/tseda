"""Run the code of the page "Make your own plot" and check what it makes.

The page is the single source of the example, so that the documentation
cannot say something that does not work.
"""

import ast
import re
from pathlib import Path

import pytest

from tseda.plots import BasePlot

DOCS = Path(__file__).parents[1] / "docs"
ALLOWED = ("tseda.compute", "tseda.widgets", "tseda.plots")


def _cells() -> list[str]:
    text = (DOCS / "own-plot.qmd").read_text()
    return re.findall(r"```\{python[^}]*\}\n(.*?)```", text, re.S)


@pytest.fixture(scope="module")
def namespace():
    """Run the cells of the page in order, from the docs folder."""
    import os

    here = Path.cwd()
    os.chdir(DOCS)
    try:
        scope: dict = {}
        for cell in _cells():
            exec(cell, scope)
    finally:
        os.chdir(here)
    return scope


def test_the_page_has_code():
    assert len(_cells()) >= 5


def test_the_code_of_the_page_only_imports_the_plot_layers():
    for cell in _cells():
        for node in ast.walk(ast.parse(cell)):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if node.module.startswith("tseda"):
                assert node.module.startswith(ALLOWED), node.module


def test_the_plot_of_the_page_is_a_plot(namespace):
    kind = namespace["DiversityPlot"]
    assert issubclass(kind, BasePlot)
    assert {"num_windows", "height", "title", "legend_position"} <= set(
        kind._watched
    )
    assert {"ts", "sample_sets", "names"} <= set(kind._watched)


def test_the_options_of_the_plot_redraw_it(namespace):
    plot = namespace["plot"]
    curves = plot.curves
    assert plot.num_windows == 25
    assert len(curves.data) == 25
    assert curves.height == 250
    assert curves.legend_position == "bottom"
    plot.title = "Another"
    assert plot.curves.title == "Another"


def test_the_controls_of_the_plot_show_its_option(namespace):
    controls = namespace["plot"].controls
    assert len(list(controls.select())) > 0


def test_the_computation_of_the_page_has_a_row_per_window(namespace):
    function = namespace["segregating_sites"]
    ts = namespace["ts"]
    table = function(ts, namespace["sample_sets"], windows=5)
    assert table.shape == (5, 3)
