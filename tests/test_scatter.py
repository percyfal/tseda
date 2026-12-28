"""Tests for the Scatter widget."""

import holoviews as hv
import pandas as pd
import panel as pn
import pytest
from bokeh import plotting

from tseda.widgets import Scatter

hv.extension("bokeh")


@pytest.fixture
def df():
    return pd.DataFrame(
        {
            "PC1": [0.0, 1.0, 2.0, 3.0],
            "PC2": [1.0, 0.0, 1.0, 0.0],
            "set": ["a", "b", "a", "b"],
            "node": [10, 11, 12, 13],
        }
    )


def make(df, **params):
    return Scatter(data=df, x="PC1", y="PC2", group="set", **params)


def test_one_scatter_per_group_in_order_of_appearance(df):
    overlay = make(df).scatter()
    assert list(overlay.keys()) == ["a", "b"]
    assert overlay["a"].dimension_values("PC1").tolist() == [0.0, 2.0]
    assert overlay["b"].dimension_values("PC2").tolist() == [0.0, 0.0]


def test_a_given_colour_is_used_and_the_rest_come_from_a_palette(df):
    overlay = make(df, colors={"b": "#ff0000"}).scatter()
    colour_of = {
        name: element.opts.get().kwargs["color"]
        for name, element in overlay.items()
    }
    assert colour_of["b"] == "#ff0000"
    assert colour_of["a"] != colour_of["b"]
    assert colour_of["a"].startswith("#")


def test_the_hover_columns_are_value_dimensions(df):
    element = make(df, hover=["node"]).scatter()["a"]
    assert [d.name for d in element.vdims] == ["PC2", "node"]
    assert element.dimension_values("node").tolist() == [10, 12]


def test_labels_replace_the_column_names(df):
    element = make(df, xlabel="Axis 1", ylabel="Axis 2").scatter()["a"]
    assert element.kdims[0].label == "Axis 1"
    assert element.vdims[0].label == "Axis 2"


def test_the_plot_is_drawn_by_bokeh(df):
    figure = hv.renderer("bokeh").get_plot(make(df).scatter()).state
    assert len(figure.renderers) == 2


def test_no_data_gives_an_empty_overlay():
    assert len(Scatter().scatter()) == 0


def test_an_empty_table_gives_an_empty_overlay(df):
    assert len(make(df.iloc[:0]).scatter()) == 0


def test_a_new_data_frame_updates_the_pane(df):
    widget = make(df)
    pane = widget.__panel__()
    assert isinstance(pane, pn.pane.HoloViews)
    before = pane.object
    widget.data = df.iloc[:2]
    assert pane.object is not before
    assert list(pane.object.keys()) == ["a", "b"]
    assert len(pane.object["a"]) == 1


def test_a_missing_column_is_refused(df):
    with pytest.raises(ValueError, match="no column"):
        Scatter(data=df, x="PC1", y="PC9", group="set")


def test_groups_are_told_apart_by_their_text(df):
    df["set"] = [1, "1", 2, "2"]
    assert list(make(df).scatter().keys()) == ["1", "2"]


def test_groups_keep_the_order_of_first_appearance(df):
    df["set"] = ["z", "y", "z", "y"]
    assert list(make(df).scatter().keys()) == ["z", "y"]


def test_the_legend_title_and_plot_title_can_be_set(df):
    widget = make(df, grouplabel="Sample set", title="Title")
    overlay = widget.scatter()
    assert overlay.kdims[0].label == "Sample set"
    figure = hv.renderer("bokeh").get_plot(overlay).state
    assert figure.title.text == "Title"
    assert make(df).scatter().kdims[0].label == "set"
    assert (
        hv.renderer("bokeh").get_plot(make(df).scatter()).state.title.text
        == ""
    )


def alphas(widget):
    """Return the opacity that the Bokeh glyphs of a widget are drawn with."""
    figure = hv.renderer("bokeh").get_plot(widget.scatter()).state
    return [r.glyph.fill_alpha for r in figure.renderers]


def test_the_points_are_opaque_by_default(df):
    assert make(df).alpha == 1.0
    assert alphas(make(df)) == [1.0, 1.0]


def test_the_alpha_reaches_the_points_of_every_group(df):
    assert alphas(make(df, alpha=0.4)) == [0.4, 0.4]


def test_a_new_alpha_updates_the_pane(df):
    widget = make(df)
    pane = widget.__panel__()
    before = pane.object
    widget.alpha = 0.25
    assert pane.object is not before
    figure = hv.renderer("bokeh").get_plot(pane.object).state
    assert [r.glyph.fill_alpha for r in figure.renderers] == [0.25, 0.25]


@pytest.mark.parametrize("alpha", [-0.1, 1.5])
def test_an_alpha_outside_zero_and_one_is_refused(df, alpha):
    with pytest.raises(ValueError, match="alpha"):
        make(df, alpha=alpha)


def test_the_axes_are_linked_by_default_and_the_option_reaches_the_pane(df):
    widget = make(df)
    assert widget.linked_axes is True
    assert widget.__panel__().linked_axes is True
    alone = make(df, linked_axes=False)
    assert alone.__panel__().linked_axes is False
    widget.linked_axes = False
    assert widget.__panel__().linked_axes is False


def test_scatters_that_are_not_linked_have_ranges_of_their_own(df):
    first, second = make(df, linked_axes=False), make(df, linked_axes=False)
    ranges = [
        f.x_range
        for f in pn.Row(first, second)
        .get_root()
        .select({"type": plotting.figure})
    ]
    assert len({id(r) for r in ranges}) == 2
    linked = [
        f.x_range
        for f in pn.Row(make(df), make(df))
        .get_root()
        .select({"type": plotting.figure})
    ]
    assert len({id(r) for r in linked}) == 1
