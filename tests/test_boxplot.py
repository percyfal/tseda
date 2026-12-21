"""Tests for the WindowedBoxplots widget."""

import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import pytest
from bokeh.models import CategoricalColorMapper, DataRange1d, FactorRange, Plot

from tseda.widgets import WindowedBoxplots, WindowedCurves
from tseda.widgets.boxplot import PANEL_WIDTH

hv.extension("bokeh")


@pytest.fixture
def df():
    return pd.DataFrame(
        {"b": [1.0, 2.0, 4.0, np.nan], "a": [2.0, np.nan, 1.0, 9.0]},
        index=[0.0, 100.0, 200.0, 300.0],
    )


def figure(widget):
    return next(iter(pn.panel(widget).get_root().select({"type": Plot})))


def series(boxes):
    """Return the names of the boxes, in order."""
    return list(dict.fromkeys(boxes.data["series"]))


def test_one_box_per_column_in_the_order_of_the_columns(df):
    boxes = WindowedBoxplots(data=df).boxes()
    assert series(boxes) == ["b", "a"]
    assert [
        f
        for r in figure(WindowedBoxplots(data=df)).select(
            {"type": FactorRange}
        )
        for f in r.factors
    ] == ["b", "a"]


def test_windows_without_a_value_are_left_out(df):
    boxes = WindowedBoxplots(data=df).boxes()
    values = boxes.data
    assert not values["value"].isna().any()
    assert sorted(values[values["series"] == "b"]["value"]) == [1.0, 2.0, 4.0]
    assert sorted(values[values["series"] == "a"]["value"]) == [1.0, 2.0, 9.0]


def test_a_column_without_values_has_no_box(df):
    df["empty"] = np.nan
    assert series(WindowedBoxplots(data=df).boxes()) == ["b", "a"]


def test_colors_applied_by_name_with_the_palette_for_the_rest(df):
    widget = WindowedBoxplots(data=df, colors={"a": "#ff0000"})
    (mapper,) = list(figure(widget).select({"type": CategoricalColorMapper}))
    colors = dict(zip(mapper.factors, mapper.palette, strict=True))
    assert colors["a"] == "#ff0000"
    assert colors["b"] != "#ff0000"


def test_no_data_gives_empty_axes():
    assert len(WindowedBoxplots().boxes().data) == 0
    assert figure(WindowedBoxplots()) is not None


def test_update_on_new_data(df):
    widget = WindowedBoxplots(data=df)
    assert series(widget._pane.object) == ["b", "a"]
    widget.data = df[["a"]]
    assert series(widget._pane.object) == ["a"]


def test_the_y_range_can_be_shared_with_the_curves(df):
    y_range = DataRange1d()
    boxes = WindowedBoxplots(data=df, y_range=y_range)
    curves = WindowedCurves(data=df, y_range=y_range)
    assert figure(boxes).y_range is y_range
    assert figure(curves).y_range is y_range


def test_without_a_shared_range_each_plot_has_its_own(df):
    boxes = figure(WindowedBoxplots(data=df))
    curves = figure(WindowedCurves(data=df))
    assert boxes.y_range is not curves.y_range


def test_boxplots_in_one_document_do_not_share_their_boxes(df):
    # The Statistics page has a boxplot for each of its two plots.
    first = WindowedBoxplots(data=df)
    second = WindowedBoxplots(data=df.rename(columns={"a": "x", "b": "y"}))
    root = pn.Row(first, second).get_root()
    factors = [
        sorted(f for r in fig.select({"type": FactorRange}) for f in r.factors)
        for fig in root.select({"type": Plot})
    ]
    # `select` does not promise an order of the figures.
    assert sorted(factors) == [["a", "b"], ["x", "y"]]


def test_colors_are_looked_up_by_the_column_name_not_its_text():
    data = pd.DataFrame({7: [1.0, 2.0], "x": [3.0, 4.0]})
    widget = WindowedBoxplots(data=data, colors={7: "#ff0000"})
    (mapper,) = list(figure(widget).select({"type": CategoricalColorMapper}))
    assert dict(zip(mapper.factors, mapper.palette, strict=True))["7"] == (
        "#ff0000"
    )


def test_columns_with_the_same_text_get_their_own_boxes():
    data = pd.DataFrame({1: [1.0, 2.0], "1": [10.0, 20.0]})
    boxes = WindowedBoxplots(data=data).boxes()
    assert len(series(boxes)) == 2
    values = boxes.data
    assert sorted(values[values["series"] == series(boxes)[0]]["value"]) == [
        1.0,
        2.0,
    ]


def test_infinite_values_are_left_out_like_missing_ones():
    data = pd.DataFrame(
        {"a": [np.inf, -np.inf], "b": [1.0, np.inf]},
    )
    boxes = WindowedBoxplots(data=data).boxes()
    assert series(boxes) == ["b"]
    assert list(boxes.data["value"]) == [1.0]


def test_many_columns_with_the_same_text_still_get_their_own_boxes():
    data = pd.DataFrame(
        {1: [1.0, 2.0], "1": [10.0, 20.0], "'1'": [100.0, 200.0]}
    )
    boxes = WindowedBoxplots(data=data).boxes()
    pooled = boxes.data.groupby("series")["value"].apply(sorted).tolist()
    assert sorted(pooled) == [[1.0, 2.0], [10.0, 20.0], [100.0, 200.0]]


@pytest.mark.parametrize("name", ["value", "series"])
def test_a_column_may_have_any_name(name):
    data = pd.DataFrame({name: [1.0, 2.0], "b": [3.0, 4.0]})
    boxes = WindowedBoxplots(data=data).boxes()
    assert sorted(series(boxes)) == sorted([name, "b"])
    assert len(boxes.data) == 4


def patches(widget):
    return [
        r
        for r in figure(widget).renderers
        if type(r.glyph).__name__ == "Patches"
    ]


def outlines(df):
    from tseda.compute import violin_outlines

    return violin_outlines(df)


def test_the_panel_has_the_same_width_for_any_number_of_boxes():
    one = pd.DataFrame({"a": [1.0, 2.0, 4.0]})
    nine = pd.DataFrame({c: [1.0, 2.0, 4.0] for c in "abcdefghi"})
    assert figure(WindowedBoxplots(data=one)).width == PANEL_WIDTH
    assert figure(WindowedBoxplots(data=nine)).width == PANEL_WIDTH


def test_there_are_no_violins_by_default(df):
    assert patches(WindowedBoxplots(data=df)) == []


def test_a_violin_is_drawn_around_the_slot_of_its_box(df):
    widget = WindowedBoxplots(data=df, violins=outlines(df))
    (renderer,) = patches(widget)
    data = renderer.data_source.data
    assert len(data["xs"]) == 2
    # The boxes are in the order of the columns: b first, a second.
    for centre, xs in zip([0.5, 1.5], data["xs"], strict=True):
        assert min(xs) >= centre - 0.45 - 1e-9
        assert max(xs) <= centre + 0.45 + 1e-9
        assert np.mean(xs) == pytest.approx(centre)


def test_the_violins_take_the_colours_of_the_boxes(df):
    widget = WindowedBoxplots(
        data=df, colors={"a": "#ff0000"}, violins=outlines(df)
    )
    (renderer,) = patches(widget)
    assert renderer.data_source.data["color"][1] == "#ff0000"


def test_the_violins_are_drawn_behind_the_boxes(df):
    widget = WindowedBoxplots(data=df, violins=outlines(df))
    assert type(figure(widget).renderers[0].glyph).__name__ == "Patches"


def test_without_boxes_only_the_violins_show(df):
    widget = WindowedBoxplots(data=df, violins=outlines(df), show_boxes=False)
    visible = [r for r in figure(widget).renderers if r.visible]
    assert [type(r.glyph).__name__ for r in visible] == ["Patches"]


def test_the_boxes_show_by_default_with_violins(df):
    widget = WindowedBoxplots(data=df, violins=outlines(df))
    visible = [r for r in figure(widget).renderers if r.visible]
    assert len(visible) > 1


def test_new_violins_redraw_the_plot(df):
    widget = WindowedBoxplots(data=df)
    assert patches(widget) == []
    widget.violins = outlines(df)
    assert len(patches(widget)) == 1
    widget.show_boxes = False
    assert [r.visible for r in figure(widget).renderers][1:] == [False] * 7


def test_a_violin_of_an_unknown_series_is_left_out(df):
    other = outlines(pd.DataFrame({"zzz": [1.0, 2.0, 5.0]}))
    widget = WindowedBoxplots(data=df, violins=other)
    (renderer,) = patches(widget)
    assert len(renderer.data_source.data["xs"]) == 0


def test_violins_follow_the_labels_of_boxes_with_the_same_text():
    data = pd.DataFrame({1: [1.0, 2.0, 4.0], "1": [2.0, 3.0, 9.0]})
    widget = WindowedBoxplots(data=data, violins=outlines(data))
    (renderer,) = patches(widget)
    xs = renderer.data_source.data["xs"]
    assert [round(float(np.mean(x)), 6) for x in xs] == [0.5, 1.5]


def test_violins_of_tuple_names_are_drawn():
    data = pd.DataFrame({("a", "b"): [1.0, 2.0, 4.0], "c": [2.0, 3.0, 9.0]})
    widget = WindowedBoxplots(data=data, violins=outlines(data))
    (renderer,) = patches(widget)
    assert len(renderer.data_source.data["xs"]) == 2


def test_the_boxes_are_hidden_without_violins_when_asked():
    data = pd.DataFrame({"flat": [5.0, 5.0, 5.0]})
    widget = WindowedBoxplots(data=data, show_boxes=False)
    assert not any(r.visible for r in figure(widget).renderers)
    empty = WindowedBoxplots(
        data=data, violins=outlines(data), show_boxes=False
    )
    assert not any(r.visible for r in figure(empty).renderers)


def test_violins_without_data_are_ignored():
    widget = WindowedBoxplots(
        violins=outlines(pd.DataFrame({"a": [1.0, 3.0]}))
    )
    assert patches(widget) == []
