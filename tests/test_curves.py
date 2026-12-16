"""Tests for the WindowedCurves widget."""

import holoviews as hv
import pandas as pd
import panel as pn
import pytest

from tseda.widgets import WindowedCurves

hv.extension("bokeh")


@pytest.fixture
def df():
    return pd.DataFrame(
        {"a": [1.0, 2.0, 3.0], "b": [3.0, 2.0, 1.0]},
        index=[0.0, 100.0, 200.0],
    )


def labels(overlay):
    return [curve.label for curve in overlay]


def test_one_curve_per_column(df):
    widget = WindowedCurves(data=df)
    overlay = widget.curves()
    assert labels(overlay) == ["a", "b"]
    first = overlay.get(0)
    assert list(first.dimension_values(0)) == [0.0, 100.0, 200.0]
    assert list(first.dimension_values(1)) == [1.0, 2.0, 3.0]


def test_axis_labels(df):
    widget = WindowedCurves(data=df, xlabel="Position", ylabel="Diversity")
    curve = widget.curves().get(0)
    assert curve.kdims[0].label == "Position"
    assert curve.vdims[0].label == "Diversity"


def test_colors_applied_by_name(df):
    widget = WindowedCurves(data=df, colors={"b": "#ff0000"})
    overlay = widget.curves()
    style_a = hv.Store.lookup_options("bokeh", overlay.get(0), "style")
    style_b = hv.Store.lookup_options("bokeh", overlay.get(1), "style")
    assert style_b.kwargs["color"] == "#ff0000"
    assert style_a.kwargs.get("color") != "#ff0000"


def test_no_data_gives_empty_axes():
    widget = WindowedCurves()
    overlay = widget.curves()
    assert len(overlay) == 1
    assert len(overlay.get(0)) == 0


def test_update_on_new_data(df):
    widget = WindowedCurves(data=df)
    assert labels(widget._pane.object) == ["a", "b"]
    widget.data = df[["a"]]
    assert labels(widget._pane.object) == ["a"]
    widget.xlabel = "Other"
    assert widget._pane.object.get(0).kdims[0].label == "Other"


def test_renders_to_bokeh_model(df):
    widget = WindowedCurves(data=df)
    root = pn.panel(widget).get_root()
    assert root is not None
