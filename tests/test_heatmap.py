"""Tests for the Heatmap widget."""

import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import pytest
from bokeh import plotting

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


# A dendrogram of two rows: leaves at 0.5 and 1.5 join at the height 2.
SEGMENTS = pd.DataFrame(
    {
        "position0": [0.5, 0.5, 1.5],
        "height0": [0.0, 2.0, 2.0],
        "position1": [0.5, 1.5, 1.5],
        "height1": [2.0, 2.0, 0.0],
    }
)


def tree_of(widget):
    """Return the figure of the dendrogram of a widget."""
    return widget._tree_pane.object


def test_there_is_no_dendrogram_by_default(df):
    widget = Heatmap(data=df)
    assert widget.dendrogram is None
    assert widget.__panel__().objects == [widget._pane]
    with pytest.raises(ValueError, match="no dendrogram"):
        widget.tree_figure()


def test_the_height_is_that_of_the_figure_without_a_dendrogram(df):
    widget = Heatmap(data=df, height=250)
    figure = rendered_figure(widget)
    assert figure.height == 250
    assert figure.frame_height is None


def test_the_dendrogram_is_drawn_beside_the_heatmap(df):
    widget = Heatmap(data=df, dendrogram=SEGMENTS)
    assert widget.__panel__().objects == [widget._tree_pane, widget._pane]
    source = tree_of(widget).renderers[0].data_source
    for column in SEGMENTS.columns:
        assert source.data[column].tolist() == SEGMENTS[column].tolist()


def test_the_segments_are_drawn_along_the_rows(df):
    glyph = tree_of(Heatmap(data=df, dendrogram=SEGMENTS)).renderers[0].glyph
    assert (glyph.x0, glyph.y0) == ("height0", "position0")
    assert (glyph.x1, glyph.y1) == ("height1", "position1")


def test_the_root_is_at_the_left_and_the_rows_are_along_the_height(df):
    figure = tree_of(Heatmap(data=df, dendrogram=SEGMENTS))
    assert figure.x_range.end == 0
    assert figure.x_range.start >= 2.0  # reversed, so the root is at the left
    assert (figure.y_range.start, figure.y_range.end) == (0, 2)


def test_the_plot_areas_have_the_same_height(df):
    widget = Heatmap(data=df, dendrogram=SEGMENTS, height=180)
    heatmap = rendered_figure(widget)
    tree = tree_of(widget)
    assert heatmap.frame_height == tree.frame_height == 180


def test_the_room_above_and_below_is_the_same(df):
    widget = Heatmap(data=df, dendrogram=SEGMENTS)
    heatmap = rendered_figure(widget)
    tree = tree_of(widget)
    assert heatmap.min_border_top == tree.min_border_top
    assert heatmap.min_border_bottom == tree.min_border_bottom


def test_the_dendrogram_width_is_used(df):
    widget = Heatmap(data=df, dendrogram=SEGMENTS, dendrogram_width=90)
    assert tree_of(widget).width == 90


def test_a_new_dendrogram_is_drawn(df):
    widget = Heatmap(data=df, dendrogram=SEGMENTS)
    other = SEGMENTS.assign(height1=[3.0, 3.0, 0.0], height0=[0.0, 3.0, 3.0])
    widget.dendrogram = other
    source = tree_of(widget).renderers[0].data_source
    assert source.data["height1"].tolist() == [3.0, 3.0, 0.0]


def test_the_dendrogram_can_be_taken_away(df):
    widget = Heatmap(data=df, dendrogram=SEGMENTS)
    widget.dendrogram = None
    assert widget.__panel__().objects == [widget._pane]
    assert rendered_figure(widget).frame_height is None


def test_a_dendrogram_without_all_the_columns_is_refused(df):
    with pytest.raises(ValueError, match="columns"):
        Heatmap(data=df, dendrogram=SEGMENTS[["position0", "height0"]])


def test_the_dendrogram_of_an_empty_table_is_drawn_without_rows():
    empty = SEGMENTS.iloc[:0]
    widget = Heatmap(data=pd.DataFrame(), dendrogram=empty)
    assert tree_of(widget).y_range.end == 1


def test_a_heatmap_with_a_dendrogram_renders_to_bokeh_models(df):
    widget = Heatmap(data=df, dendrogram=SEGMENTS)
    assert pn.panel(widget).get_root() is not None


def heatmap_figure(widget):
    """Return the Bokeh figure of the heatmap, once it is rendered."""
    root = pn.panel(widget).get_root()
    figures = [
        model
        for model in root.select({"type": plotting.figure})
        if model is not tree_of(widget)
        and getattr(model.x_range, "factors", None)
    ]
    assert len(figures) == 1
    return figures[0]


def test_zooming_the_heatmap_vertically_zooms_the_dendrogram(df):
    widget = Heatmap(data=df, dendrogram=SEGMENTS)
    figure = heatmap_figure(widget)
    callbacks = figure.y_range.js_property_callbacks
    assert set(callbacks) == {"change:start", "change:end"}
    for callback in callbacks.values():
        assert callback[0].args["source"] is figure.y_range
        assert callback[0].args["target"] is tree_of(widget).y_range


def test_resetting_the_heatmap_resets_the_dendrogram(df):
    widget = Heatmap(data=df, dendrogram=SEGMENTS)
    figure = heatmap_figure(widget)
    (callback,) = figure.js_event_callbacks["reset"]
    assert callback.args["target"] is tree_of(widget).y_range
    y_range = tree_of(widget).y_range
    assert (y_range.reset_start, y_range.reset_end) == (0, 2)


def test_a_new_dendrogram_is_linked_to_the_heatmap_again(df):
    widget = Heatmap(data=df, dendrogram=SEGMENTS)
    widget.dendrogram = SEGMENTS.copy()
    figure = heatmap_figure(widget)
    target = figure.y_range.js_property_callbacks["change:start"][0].args[
        "target"
    ]
    assert target is tree_of(widget).y_range


def test_a_heatmap_without_a_dendrogram_has_no_links(df):
    figure = heatmap_figure(Heatmap(data=df))
    assert not figure.y_range.js_property_callbacks
    assert not figure.js_event_callbacks


def test_two_heatmaps_in_one_layout_zoom_each_its_own_dendrogram(df):
    first = Heatmap(data=df, dendrogram=SEGMENTS)
    second = Heatmap(data=df, dendrogram=SEGMENTS)
    root = pn.Column(first, second).get_root()
    heatmaps = [
        m
        for m in root.select({"type": plotting.figure})
        if getattr(m.x_range, "factors", None)
    ]
    assert len(heatmaps) == 2
    assert heatmaps[0].y_range is not heatmaps[1].y_range
    for widget in (first, second):
        linked = [
            figure
            for figure in heatmaps
            if figure.y_range.js_property_callbacks["change:start"][0].args[
                "target"
            ]
            is tree_of(widget).y_range
        ]
        assert len(linked) == 1


def test_a_dendrogram_with_all_heights_zero_has_a_range_with_a_width(df):
    flat = SEGMENTS.assign(height0=0.0, height1=0.0)
    widget = Heatmap(data=df, dendrogram=flat)
    x_range = tree_of(widget).x_range
    assert x_range.start > x_range.end == 0
    assert tree_of(widget).renderers[0].data_source.data["height0"].max() == 0
