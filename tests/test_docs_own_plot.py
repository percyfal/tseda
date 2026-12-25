"""Run the code of the page "Make your own plot" and check what it makes.

The page is the single source of the example, so that its executable
cells (the `{python}` blocks) cannot say something that does not work. The
plain `python` block with the test example is shown but not run.
"""

import ast
import re
from pathlib import Path

import panel as pn
import pytest
import tskit

from tseda.plots import BasePlot

DOCS = Path(__file__).parents[1] / "docs"
ALLOWED = ("tseda.compute", "tseda.widgets", "tseda.plots")


def _cells() -> list[str]:
    text = (DOCS / "own-plot.qmd").read_text()
    pattern = r"^(`{3,})\{python[^}]*\}\n(.*?)^\1"
    return [m.group(2) for m in re.finditer(pattern, text, re.M | re.S)]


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
            if isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            for module in modules:
                if module.split(".")[0] == "tseda":
                    assert module.startswith(ALLOWED), module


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


def test_the_widget_of_the_option_changes_the_plot(namespace):
    plot = namespace["plot"]
    widgets = [
        widget
        for widget in plot.controls.select(pn.widgets.Widget)
        if widget.name == "Num windows"
    ]
    assert len(widgets) == 1
    widgets[0].value = 7
    assert plot.num_windows == 7
    assert len(plot.curves.data) == 7


def test_the_computation_of_the_page_has_a_row_per_window(namespace):
    function = namespace["segregating_sites"]
    ts = namespace["ts"]
    table = function(ts, namespace["sample_sets"], windows=5)
    assert table.shape == (5, 3)


def test_the_computation_of_the_page_counts_segregating_sites(namespace):
    function = namespace["segregating_sites"]
    ts = tskit.Tree.generate_balanced(4, span=100).tree_sequence
    tables = ts.dump_tables()
    for position, node in [(10, 0), (60, 2)]:
        site = tables.sites.add_row(position=position, ancestral_state="0")
        tables.mutations.add_row(site=site, node=node, derived_state="1")
    sets = {"a": [0, 1], "b": [2, 3]}
    table = function(tables.tree_sequence(), sets, windows=2)
    assert table.index.tolist() == [0, 50]
    assert table.to_dict("list") == {"a": [1, 0], "b": [0, 1]}
