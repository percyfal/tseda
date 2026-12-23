"""Tests for the DensityGrid widget."""

import holoviews as hv
import pandas as pd
import pytest

from tseda.widgets import DensityGrid

hv.extension("bokeh")


@pytest.fixture
def df():
    rows = []
    for mode in ["site", "branch"]:
        for window in ["1 kb", "10 kb"]:
            for group in ["a", "b"]:
                for x in [0.0, 1.0, 2.0]:
                    rows.append((mode, window, group, x, x + 1.0))
    return pd.DataFrame(rows, columns=["row", "column", "group", "x", "y"])


def titles(layout):
    return [panel.label for panel in layout]


def test_a_panel_for_each_row_and_column_in_order_of_appearance(df):
    layout = DensityGrid(data=df).panels()
    assert titles(layout) == [
        "site, 1 kb",
        "site, 10 kb",
        "branch, 1 kb",
        "branch, 10 kb",
    ]
    assert layout._max_cols == 2


def test_a_panel_has_a_curve_for_each_group(df):
    panel = DensityGrid(data=df).panels()[0]
    first = next(iter(panel))
    assert [curve.label for curve in panel] == ["a", "b"]
    assert first.dimension_values("x").tolist() == [0.0, 1.0, 2.0]
    assert first.dimension_values("y").tolist() == [1.0, 2.0, 3.0]


def test_a_combination_without_points_is_an_empty_panel(df):
    df = df[~((df["row"] == "branch") & (df["column"] == "10 kb"))]
    layout = DensityGrid(data=df).panels()
    assert titles(layout)[-1] == "branch, 10 kb"
    assert [len(curve) for curve in list(layout)[-1]] == [0]


def test_given_colours_are_used_and_the_rest_come_from_a_palette(df):
    widget = DensityGrid(data=df, colors={"b": "#ff0000"})
    panel = widget.panels()[0]
    colours = {
        curve.label: curve.opts.get().kwargs["color"] for curve in panel
    }
    assert colours["b"] == "#ff0000"
    assert colours["a"] != colours["b"]
    assert "#ff0000" in widget._legend_html()


def test_the_axes_are_labelled(df):
    widget = DensityGrid(data=df, xlabel="diversity", ylabel="Density")
    curve = next(iter(widget.panels()[0]))
    assert curve.kdims[0].label == "diversity"
    assert curve.vdims[0].label == "Density"


def test_no_data_gives_no_panels():
    widget = DensityGrid()
    assert len(widget.panels()) == 0
    assert widget._legend_html() == ""


def test_a_missing_column_is_refused(df):
    with pytest.raises(ValueError, match="no column"):
        DensityGrid(data=df.drop(columns="y"))


def test_new_data_redraws_the_panels_and_the_legend(df):
    widget = DensityGrid(data=df)
    widget.data = df[df["group"] == "a"]
    assert [c.label for c in widget._pane.object[0]] == ["a"]
    assert "b</span>" not in widget._legend_html()


def test_the_legend_escapes_the_group_names(df):
    widget = DensityGrid(data=df.assign(group="<b>x</b>"))
    assert "<b>x</b>" not in widget._legend_html()
    assert "&lt;b&gt;x&lt;/b&gt;" in widget._legend_html()


def test_given_rows_and_columns_keep_a_panel_without_points(df):
    df = df[df["column"] == "1 kb"]
    widget = DensityGrid(
        data=df, rows=["site", "branch"], columns=["1 kb", "10 kb"]
    )
    layout = widget.panels()
    assert titles(layout) == [
        "site, 1 kb",
        "site, 10 kb",
        "branch, 1 kb",
        "branch, 10 kb",
    ]
    empty = [len(next(iter(panel))) == 0 for panel in layout]
    assert empty == [False, True, False, True]


@pytest.mark.parametrize(
    "color", ["red;position:fixed", "url(x)", "#12;x", 'a"b']
)
def test_an_unsafe_colour_is_not_put_in_the_legend(df, color):
    widget = DensityGrid(data=df, colors={"a": color})
    legend = widget._legend_html()
    assert color not in legend
    assert "background:#888888;" in legend


@pytest.mark.parametrize(
    "color", ["#ff0000", "#f00", "red", "rgb(1, 2, 3)", "hsl(10, 50%, 50%)"]
)
def test_a_plain_css_colour_is_kept_in_the_legend(df, color):
    widget = DensityGrid(data=df, colors={"a": color})
    assert f"background:{color};" in widget._legend_html()
