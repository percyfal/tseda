"""Tests for the StackedBar widget."""

import pandas as pd
import panel as pn
import pytest
from bokeh.models import HoverTool

from tseda.widgets import StackedBar


@pytest.fixture
def df():
    """Five bars in two groups; groups are deliberately not alphabetical."""
    index = pd.MultiIndex.from_tuples(
        [("B", "b1"), ("B", "b2"), ("A", "a1"), ("A", "a2"), ("A", "a3")],
        names=["group", "bar"],
    )
    return pd.DataFrame(
        {
            "x": [0.5, 0.1, 0.9, 0.2, 0.6],
            "y": [0.3, 0.7, 0.1, 0.6, 0.3],
            "z": [0.2, 0.2, 0.0, 0.2, 0.1],
        },
        index=index,
    )


def factors(widget):
    return [tuple(f) for f in widget.figure().x_range.factors]


def legend_labels(widget):
    legend = widget.figure().legend[0]
    return [item.label["value"] for item in legend.items]


def test_bars_follow_the_data_frame_order(df):
    assert factors(StackedBar(data=df)) == [
        ("B", "b1"),
        ("B", "b2"),
        ("A", "a1"),
        ("A", "a2"),
        ("A", "a3"),
    ]


def test_one_stack_per_column_with_the_values_of_the_data(df):
    fig = StackedBar(data=df).figure()
    assert legend_labels(StackedBar(data=df)) == ["x", "y", "z"]
    source = fig.renderers[0].data_source
    assert source.data["s0"] == [0.5, 0.1, 0.9, 0.2, 0.6]
    assert source.data["s1"] == [0.3, 0.7, 0.1, 0.6, 0.3]


def test_sorting_is_within_groups_and_keeps_the_group_order(df):
    widget = StackedBar(data=df, sort_by="x")
    assert [f[1] for f in factors(widget)] == ["b2", "b1", "a2", "a3", "a1"]
    widget.sort_order = "Descending"
    assert [f[1] for f in factors(widget)] == ["b1", "b2", "a1", "a3", "a2"]


def test_sorted_column_is_stacked_at_the_bottom(df):
    widget = StackedBar(data=df)
    assert legend_labels(widget) == ["x", "y", "z"]
    widget.sort_by = "z"
    assert legend_labels(widget) == ["z", "x", "y"]


def test_colors_are_given_per_column_and_fall_back_to_a_palette(df):
    widget = StackedBar(data=df, colors={"y": "#ff0000"})
    renderers = widget.figure().renderers
    fills = [r.glyph.fill_color for r in renderers]
    assert fills[1] == "#ff0000"
    assert fills[0] != fills[2]
    assert all(isinstance(fill, str) for fill in fills)


def test_hover_shows_group_bar_details_and_values(df):
    details = pd.DataFrame({"name": list("vwxyz")}, index=df.index)
    fig = StackedBar(data=df, details=details).figure()
    hover = next(t for t in fig.tools if isinstance(t, HoverTool))
    labels = [label for label, _ in hover.tooltips]
    assert labels == ["group", "bar", "name", "x", "y", "z"]


def test_details_must_have_the_index_of_the_data(df):
    details = pd.DataFrame({"name": list("vwxyz")}).set_axis(
        df.index[::-1], axis=0
    )
    with pytest.raises(ValueError, match="same index"):
        StackedBar(data=df, details=details)


def test_duplicate_detail_labels_are_read_by_position(df):
    details = pd.DataFrame(
        [list("vwxyz"), list("abcde")], index=["name", "name"]
    ).T.set_axis(df.index, axis=0)
    details.columns = ["name", "name"]
    fig = StackedBar(data=df, details=details).figure()
    source = fig.renderers[0].data_source
    assert source.data["d0"] == list("vwxyz")
    assert source.data["d1"] == list("abcde")


def test_details_index_is_checked_when_data_is_empty():
    empty = pd.DataFrame({"x": []}, index=pd.MultiIndex.from_arrays([[], []]))
    details = pd.DataFrame(
        {"name": ["a"]}, index=pd.MultiIndex.from_tuples([("g", "b")])
    )
    with pytest.raises(ValueError, match="same index"):
        StackedBar(data=empty, details=details)
    assert len(StackedBar(data=empty).figure().x_range.factors) == 0


def test_groups_are_ranked_by_their_displayed_text():
    # Groups 1 and "1" are one group on the axis; values must be sorted
    # inside it, and a missing group keeps its place in the order.
    index = pd.MultiIndex.from_tuples(
        [(1, "a"), ("1", "b"), (None, "c"), (None, "d")]
    )
    data = pd.DataFrame({"x": [0.9, 0.1, 0.8, 0.2]}, index=index)
    widget = StackedBar(data=data, sort_by="x")
    assert factors(widget) == [
        ("1", "b"),
        ("1", "a"),
        ("nan", "d"),
        ("nan", "c"),
    ]


def test_initial_figure_is_built_once(df, monkeypatch):
    draws = []
    original = StackedBar._build
    monkeypatch.setattr(
        StackedBar,
        "_build",
        lambda self: draws.append(1) or original(self),
    )
    StackedBar(data=df, sort_by="x")
    assert len(draws) == 1


def test_sort_options_follow_the_columns_of_the_data(df):
    widget = StackedBar(data=df, sort_by="x")
    assert widget.param.sort_by.objects == [None, "x", "y", "z"]
    widget.data = df[["y", "z"]]
    assert widget.param.sort_by.objects == [None, "y", "z"]
    assert widget.sort_by is None


def test_assigning_new_data_redraws(df):
    widget = StackedBar(data=df)
    first = widget.__panel__().object
    widget.data = df.iloc[:2]
    assert widget.__panel__().object is not first
    assert len(widget.__panel__().object.x_range.factors) == 2


def test_labels_are_converted_to_text():
    index = pd.MultiIndex.from_tuples([(1, 10), (1, 11), (2, 12)])
    data = pd.DataFrame({0: [0.5, 0.2, 1.0], 1: [0.5, 0.8, 0.0]}, index=index)
    widget = StackedBar(data=data)
    assert factors(widget) == [("1", "10"), ("1", "11"), ("2", "12")]
    assert legend_labels(widget) == ["0", "1"]


@pytest.mark.parametrize("data", [None, pd.DataFrame()])
def test_no_data_gives_an_empty_figure(data):
    fig = StackedBar(data=data).figure()
    assert len(fig.x_range.factors) == 0
    assert fig.renderers == []


def test_data_needs_a_two_level_index():
    data = pd.DataFrame({"x": [1.0]}, index=["a"])
    with pytest.raises(ValueError, match="two-level"):
        StackedBar(data=data)


def test_duplicate_bars_raise(df):
    data = df.copy()
    data.index = pd.MultiIndex.from_tuples(
        [("B", "b1"), ("B", "b1"), ("A", "a1"), ("A", "a2"), ("A", "a3")]
    )
    with pytest.raises(ValueError, match="bar labels must be unique"):
        StackedBar(data=data)


def test_duplicate_column_labels_raise_for_empty_data_too():
    index = pd.MultiIndex.from_arrays([[], []])
    data = pd.DataFrame(index=index).reindex(columns=["x", "x"])
    with pytest.raises(ValueError, match="column labels must be unique"):
        StackedBar(data=data)


def test_duplicate_column_labels_raise(df):
    data = df.copy()
    data.columns = ["x", "x", "z"]
    with pytest.raises(ValueError, match="column labels must be unique"):
        StackedBar(data=data)


def test_widget_renders_as_a_panel_pane(df):
    assert isinstance(StackedBar(data=df).__panel__(), pn.pane.Bokeh)


def source_of(widget):
    return widget.__panel__().object.renderers[0].data_source


def test_highlighted_labels_select_their_bars(df):
    widget = StackedBar(data=df, highlighted=["a1", "b2"])
    assert source_of(widget).selected.indices == [1, 2]
    widget.highlighted = ["a3"]
    assert source_of(widget).selected.indices == [4]
    widget.highlighted = []
    assert source_of(widget).selected.indices == []


def test_labels_without_a_bar_are_kept_but_not_drawn(df):
    widget = StackedBar(data=df, highlighted=["a2", 99])
    assert source_of(widget).selected.indices == [3]
    assert widget.highlighted == ["a2", 99]


def test_selecting_bars_sets_highlighted(df):
    widget = StackedBar(data=df)
    source_of(widget).selected.indices = [4, 0]
    assert widget.highlighted == ["a3", "b1"]


def test_highlight_follows_the_bars_when_they_are_sorted(df):
    widget = StackedBar(data=df, highlighted=["a1"])
    assert source_of(widget).selected.indices == [2]
    widget.sort_by = "x"  # within group A: a2, a3, a1
    assert source_of(widget).selected.indices == [4]
    source_of(widget).selected.indices = [2]
    assert widget.highlighted == ["a2"]


def test_new_data_keeps_the_highlight_and_the_callback(df):
    widget = StackedBar(data=df, highlighted=["a2"])
    widget.data = df.iloc[1:]
    source = source_of(widget)
    assert source.selected.indices == [2]
    source.selected.indices = [0]
    assert widget.highlighted == ["b2"]


def test_a_figure_built_on_request_does_not_detach_the_displayed_one(df):
    widget = StackedBar(data=df)
    shown = source_of(widget)
    widget.figure()
    widget.highlighted = ["b1"]
    assert source_of(widget) is shown
    assert shown.selected.indices == [0]
    shown.selected.indices = [1]
    assert widget.highlighted == ["b2"]


def test_a_figure_built_on_request_shows_the_current_highlight(df):
    widget = StackedBar(data=df, highlighted=["a1"])
    assert widget.figure().renderers[0].data_source.selected.indices == [2]


def test_the_echo_of_highlighted_does_not_change_it(df):
    # Selecting the bars of `highlighted` must not drop the labels that
    # have no bar.
    widget = StackedBar(data=df, highlighted=["a1", 99])
    events = []
    widget.param.watch(events.append, "highlighted")
    widget.highlighted = ["a2", 99]
    assert widget.highlighted == ["a2", 99]
    assert len(events) == 1


def test_a_label_in_two_groups_is_selected_in_both():
    index = pd.MultiIndex.from_tuples([("A", 1), ("A", 2), ("B", 1)])
    data = pd.DataFrame({"x": [0.1, 0.2, 0.3]}, index=index)
    widget = StackedBar(data=data, highlighted=[1])
    assert source_of(widget).selected.indices == [0, 2]
    source_of(widget).selected.indices = [2]
    assert widget.highlighted == [1]
    assert source_of(widget).selected.indices == [0, 2]


def test_no_data_accepts_a_highlight():
    widget = StackedBar(highlighted=[1])
    assert widget.highlighted == [1]
    assert isinstance(widget.__panel__(), pn.pane.Bokeh)


def test_a_replaced_source_no_longer_sets_highlighted(df):
    widget = StackedBar(data=df)
    old = source_of(widget)
    widget.sort_by = "x"  # replaces the figure and its source
    assert source_of(widget) is not old
    old.selected.indices = [0]
    assert widget.highlighted == []
