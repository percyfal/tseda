"""Tests for the StackedArea widget."""

import numpy as np
import pandas as pd
import panel as pn
import pytest
from bokeh.models import DataRange1d

from tseda.widgets import StackedArea


@pytest.fixture
def df():
    """Three windows of unequal width and two stacked areas."""
    index = pd.MultiIndex.from_tuples(
        [(0, 10), (10, 40), (40, 50)], names=["start", "end"]
    )
    return pd.DataFrame(
        {"a": [0.2, 0.5, 1.0], "b": [0.8, 0.5, 0.0]}, index=index
    )


def source_data(widget):
    return widget.figure().renderers[0].data_source.data


def test_each_window_is_a_flat_block_from_its_start_to_its_end(df):
    data = source_data(StackedArea(data=df))
    assert data["x"] == [0, 10, 10, 40, 40, 50]
    assert data["s0"] == [0.2, 0.2, 0.5, 0.5, 1.0, 1.0]
    assert data["s1"] == [0.8, 0.8, 0.5, 0.5, 0.0, 0.0]


def test_a_single_window_spans_its_whole_width():
    index = pd.MultiIndex.from_tuples([(0, 100)])
    widget = StackedArea(data=pd.DataFrame({"a": [0.4]}, index=index))
    data = source_data(widget)
    assert data["x"] == [0, 100]
    assert data["s0"] == [0.4, 0.4]


def test_gaps_between_windows_stay_empty():
    index = pd.MultiIndex.from_tuples([(0, 10), (20, 30)])
    widget = StackedArea(data=pd.DataFrame({"a": [0.2, 0.8]}, index=index))
    data = source_data(widget)
    assert data["x"] == [0, 10, 10, 20, 20, 30]
    assert data["s0"] == [0.2, 0.2, 0.0, 0.0, 0.8, 0.8]


def test_missing_windows_are_left_empty(df):
    df.loc[(10, 40), :] = np.nan
    data = source_data(StackedArea(data=df))
    assert data["s0"] == [0.2, 0.2, 0.0, 0.0, 1.0, 1.0]
    assert data["s1"] == [0.8, 0.8, 0.0, 0.0, 0.0, 0.0]


def test_the_input_is_not_modified(df):
    df.loc[(10, 40), :] = np.nan
    StackedArea(data=df).figure()
    assert df.loc[(10, 40)].isna().all()


def test_legend_and_colors(df):
    widget = StackedArea(data=df, colors={"b": "#ff0000"})
    fig = widget.figure()
    legend = fig.legend[0]
    assert [item.label["value"] for item in legend.items] == ["a", "b"]
    fills = [r.glyph.fill_color for r in fig.renderers]
    assert fills[1] == "#ff0000"
    assert fills[0] != fills[1]


def test_axis_labels_and_height(df):
    fig = StackedArea(
        data=df, xlabel="Genome", ylabel="GNN", height=222
    ).figure()
    assert fig.xaxis[0].axis_label == "Genome"
    assert fig.yaxis[0].axis_label == "GNN"
    assert fig.height == 222


def test_no_data_gives_an_empty_figure():
    widget = StackedArea()
    assert widget.figure().renderers == []
    assert isinstance(widget.__panel__(), pn.pane.Bokeh)


def test_assigning_new_data_redraws(df):
    widget = StackedArea(data=df)
    before = widget.__panel__().object
    widget.data = df.iloc[:1]
    assert widget.__panel__().object is not before
    assert source_data(widget)["x"] == [0, 10]


@pytest.mark.parametrize(
    ("index", "message"),
    [
        (pd.Index([0, 10, 20]), "two-level"),
        (
            pd.MultiIndex.from_tuples([(0, 0), (0, 10), (10, 20)]),
            "start < end",
        ),
        (
            pd.MultiIndex.from_tuples([(0, 10), (5, 20), (20, 30)]),
            "increasing",
        ),
        (
            pd.MultiIndex.from_tuples([(0, 10), (10, np.inf), (30, 40)]),
            "finite",
        ),
    ],
)
def test_bad_windows_are_rejected(index, message):
    data = pd.DataFrame({"a": [0.1, 0.2, 0.3]}, index=index)
    with pytest.raises(ValueError, match=message):
        StackedArea(data=data)


def test_columns_with_the_same_text_are_rejected(df):
    df.columns = [1, "1"]
    with pytest.raises(ValueError, match="unique"):
        StackedArea(data=df)


def test_widgets_given_one_range_share_their_x_axis(df):
    shared = DataRange1d()
    first, second = (StackedArea(data=df, x_range=shared) for _ in range(2))
    assert first.figure().x_range is shared
    assert second.figure().x_range is shared


def test_each_widget_has_its_own_x_axis_by_default(df):
    first, second = StackedArea(data=df), StackedArea(data=df)
    assert first.figure().x_range is not second.figure().x_range


def test_the_shared_range_is_kept_when_the_data_changes(df):
    shared = DataRange1d()
    widget = StackedArea(data=df, x_range=shared)
    widget.data = df * 0.5
    assert widget._pane.object.x_range is shared
