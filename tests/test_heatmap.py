"""Tests for the Heatmap widget."""

import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import pytest

from tseda.widgets import Heatmap

hv.extension("bokeh")


@pytest.fixture
def df():
    """Rectangular table: 2 rows (y axis), 3 columns (x axis)."""
    return pd.DataFrame(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        index=["r1", "r2"],
        columns=["a", "b", "c"],
    )


def rendered_figure(widget):
    return hv.renderer("bokeh").get_plot(widget.heatmap()).state


def test_axes_and_values_follow_the_data_frame(df):
    element = Heatmap(data=df).heatmap()
    assert list(element.data["column"]) == ["a", "b", "c"]
    assert list(element.data["row"]) == ["r1", "r2"]
    np.testing.assert_array_equal(element.data["value"], df.to_numpy())


def test_order_of_labels_is_kept():
    # Descending order: HoloViews sorts the axes unless `values` is fixed.
    df = pd.DataFrame(
        np.arange(4.0).reshape(2, 2), index=["z", "a"], columns=["y", "b"]
    )
    widget = Heatmap(data=df)
    element = widget.heatmap()
    assert list(element.data["column"]) == ["y", "b"]
    assert list(element.data["row"]) == ["z", "a"]
    figure = rendered_figure(widget)
    assert list(figure.x_range.factors) == ["y", "b"]
    assert list(figure.y_range.factors) == ["z", "a"]


@pytest.mark.parametrize("axis", ["columns", "index"])
def test_duplicate_labels_raise(axis):
    df = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], index=["r1", "r2"])
    df.columns = ["a", "b"]
    labels = ["x", "x"]
    setattr(df, axis, labels)
    with pytest.raises(ValueError, match="must be unique"):
        Heatmap(data=df)


def test_labels_that_collide_as_text_raise():
    df = pd.DataFrame([[1.0, 2.0]], index=["r"], columns=[1, "1"])
    with pytest.raises(ValueError, match="must be unique"):
        Heatmap(data=df)


def test_pandas_na_is_treated_as_missing():
    df = pd.DataFrame([[pd.NA, 1.0]], index=["r"], columns=["a", "b"])
    element = Heatmap(data=df).heatmap()
    assert np.isnan(element.data["value"][0, 0])
    assert element.data["value"][0, 1] == 1.0
    assert df.iloc[0, 0] is pd.NA  # input is not modified


def test_non_string_labels_are_shown_as_text():
    df = pd.DataFrame([[1.0, 2.0]], index=[7], columns=[1, 2])
    element = Heatmap(data=df).heatmap()
    assert list(element.data["column"]) == ["1", "2"]
    assert list(element.data["row"]) == ["7"]


def test_missing_values_are_kept():
    df = pd.DataFrame([[np.nan, 1.0], [1.0, 0.0]], index=list("ab"))
    df.columns = list("ab")
    element = Heatmap(data=df).heatmap()
    assert np.isnan(element.data["value"][0, 0])


def colorbar_titles(widget):
    figure = rendered_figure(widget)
    bars = [
        r
        for r in figure.right + figure.left
        if r.__class__.__name__ == "ColorBar"
    ]
    # Bokeh 3.10 gives a colour bar without a title the title "", not None.
    return [bar.title or None for bar in bars]


def test_colorbar_has_no_title_by_default(df):
    assert colorbar_titles(Heatmap(data=df)) == [None]


def test_clabel_sets_the_colorbar_title(df):
    assert colorbar_titles(Heatmap(data=df, clabel="GNN")) == ["GNN"]


def test_labels_and_height(df):
    widget = Heatmap(
        data=df, xlabel="Sample set", ylabel="Focal", clabel="GNN", height=200
    )
    element = widget.heatmap()
    assert element.vdims[0].label == "GNN"
    options = hv.Store.lookup_options("bokeh", element, "plot").kwargs
    assert options["xlabel"] == "Sample set"
    assert options["ylabel"] == "Focal"
    assert options["height"] == 200


def test_cmap_is_used(df):
    widget = Heatmap(data=df, cmap=["#000000", "#ffffff"])
    options = hv.Store.lookup_options(
        "bokeh", widget.heatmap(), "style"
    ).kwargs
    assert options["cmap"] == ["#000000", "#ffffff"]


def test_no_data_gives_empty_axes():
    widget = Heatmap()
    assert len(widget.heatmap()) == 0
    figure = rendered_figure(widget)
    assert all(axis.visible for axis in figure.xaxis)
    assert all(axis.visible for axis in figure.yaxis)


def test_update_on_new_data(df):
    widget = Heatmap(data=df)
    assert list(widget._pane.object.data["row"]) == ["r1", "r2"]
    widget.data = df.iloc[:1]
    assert list(widget._pane.object.data["row"]) == ["r1"]
    widget.clabel = "Other"
    assert widget._pane.object.vdims[0].label == "Other"


def test_renders_to_bokeh_model(df):
    widget = Heatmap(data=df)
    root = pn.panel(widget).get_root()
    assert root is not None
