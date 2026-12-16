"""Tests for the SampleMap widget."""

import numpy as np
import pandas as pd
import panel as pn
import pytest
import xyzservices.providers as xyz
from bokeh.models import HoverTool, TileRenderer

from tseda.widgets import SampleMap


@pytest.fixture
def df():
    """Four points; the keys are not row positions."""
    return pd.DataFrame(
        {
            "x": [0.0, 1e6, 2e6, 3e6],
            "y": [0.0, 1e6, 2e6, 3e6],
            "color": ["#ff0000", "#00ff00", "#0000ff", "#ffff00"],
        },
        index=[10, 11, 12, 13],
    )


def points(fig):
    """Return the point renderer of a figure."""
    return next(r for r in fig.renderers if not isinstance(r, TileRenderer))


def source_of(widget):
    return points(widget.__panel__().object).data_source


def test_one_point_per_row_with_the_keys_as_text(df):
    data = points(SampleMap(data=df).figure()).data_source.data
    assert data["x"] == [0.0, 1e6, 2e6, 3e6]
    assert data["key"] == ["10", "11", "12", "13"]
    assert data["color"] == ["#ff0000", "#00ff00", "#0000ff", "#ffff00"]


def test_rows_without_a_location_are_not_drawn(df):
    df.loc[11, "x"] = np.nan
    df.loc[12, "y"] = np.nan
    data = points(SampleMap(data=df).figure()).data_source.data
    assert data["key"] == ["10", "13"]


def test_missing_coordinates_as_pd_na_in_object_columns(df):
    df = df.astype({"x": object, "y": object})
    df.loc[11, "x"] = pd.NA
    df.loc[12, "y"] = pd.NA
    data = points(SampleMap(data=df).figure()).data_source.data
    assert data["key"] == ["10", "13"]
    assert data["x"] == [0.0, 3e6]


def test_without_a_colour_column_points_share_one_colour(df):
    fig = SampleMap(data=df.drop(columns="color")).figure()
    assert "color" not in points(fig).data_source.data
    assert points(fig).glyph.fill_color == "steelblue"


def test_tiles_are_drawn_below_the_points(df):
    fig = SampleMap(
        data=df, tiles=xyz.Esri.WorldPhysical, tile_alpha=0.3
    ).figure()
    tile = next(r for r in fig.renderers if isinstance(r, TileRenderer))
    assert tile.alpha == 0.3
    plain = SampleMap(data=df).figure()
    assert not any(isinstance(r, TileRenderer) for r in plain.renderers)


def test_hover_shows_the_key_and_the_details(df):
    details = pd.DataFrame(
        {"name": list("abcd"), "population": [1, 1, 2, 2]}, index=df.index
    )
    fig = SampleMap(data=df, details=details).figure()
    hover = next(t for t in fig.tools if isinstance(t, HoverTool))
    assert hover.tooltips == [
        ("id", "@key"),
        ("name", "@d0"),
        ("population", "@d1"),
    ]
    assert points(fig).data_source.data["d0"] == list("abcd")


def test_details_must_have_the_index_of_the_data(df):
    details = pd.DataFrame({"name": list("abcd")})
    with pytest.raises(ValueError, match="same index"):
        SampleMap(data=df, details=details)


def test_highlighted_keys_select_their_points(df):
    widget = SampleMap(data=df, highlighted=[12, 10])
    assert source_of(widget).selected.indices == [0, 2]
    widget.highlighted = [13]
    assert source_of(widget).selected.indices == [3]
    widget.highlighted = []
    assert source_of(widget).selected.indices == []


def test_keys_that_are_not_on_the_map_are_kept_but_not_drawn(df):
    widget = SampleMap(data=df, highlighted=[11, 99])
    assert source_of(widget).selected.indices == [1]
    assert widget.highlighted == [11, 99]


def test_selecting_on_the_map_sets_highlighted(df):
    widget = SampleMap(data=df)
    source_of(widget).selected.indices = [3, 1]
    assert widget.highlighted == [13, 11]


def test_a_figure_built_on_request_does_not_detach_the_displayed_one(df):
    widget = SampleMap(data=df)
    shown = source_of(widget)
    widget.figure()
    widget.highlighted = [11]
    assert source_of(widget) is shown
    assert shown.selected.indices == [1]
    shown.selected.indices = [3]
    assert widget.highlighted == [13]


def test_a_figure_built_on_request_shows_the_current_highlight(df):
    widget = SampleMap(data=df, highlighted=[12])
    fig = widget.figure()
    assert points(fig).data_source.selected.indices == [2]


def test_the_echo_of_highlighted_does_not_change_it(df):
    # Selecting the points of `highlighted` must not drop the keys that
    # are not on the map.
    widget = SampleMap(data=df, highlighted=[11, 99])
    events = []
    widget.param.watch(events.append, "highlighted")
    widget.highlighted = [10, 99]
    assert widget.highlighted == [10, 99]
    assert len(events) == 1


def test_a_new_selection_on_the_map_replaces_unseen_keys(df):
    widget = SampleMap(data=df, highlighted=[11, 99])
    source_of(widget).selected.indices = [0]
    assert widget.highlighted == [10]


def test_new_data_keeps_the_highlight_and_the_callback(df):
    widget = SampleMap(data=df, highlighted=[12])
    widget.data = df.iloc[1:]
    source = source_of(widget)
    assert source.data["key"] == ["11", "12", "13"]
    assert source.selected.indices == [1]
    source.selected.indices = [2]
    assert widget.highlighted == [13]


def test_new_data_redraws_the_pane(df):
    widget = SampleMap(data=df)
    before = widget.__panel__().object
    widget.data = df.iloc[:2]
    assert widget.__panel__().object is not before


def test_no_data_gives_a_map_without_points():
    widget = SampleMap()
    assert not any(
        not isinstance(r, TileRenderer) for r in widget.figure().renderers
    )
    assert isinstance(widget.__panel__(), pn.pane.Bokeh)
    widget.highlighted = [1]
    assert widget.highlighted == [1]


def test_ranges_and_height_apply(df):
    fig = SampleMap(
        data=df, x_range=(0, 5), y_range=(1, 6), height=250
    ).figure()
    assert (fig.x_range.start, fig.x_range.end) == (0, 5)
    assert (fig.y_range.start, fig.y_range.end) == (1, 6)
    assert fig.height == 250


def test_data_needs_x_and_y_columns(df):
    with pytest.raises(ValueError, match="columns x and y"):
        SampleMap(data=df.rename(columns={"y": "latitude"}))


def test_keys_must_be_unique(df):
    df.index = [1, 1, 2, 3]
    with pytest.raises(ValueError, match="unique"):
        SampleMap(data=df)


def test_a_replaced_source_no_longer_sets_highlighted(df):
    widget = SampleMap(data=df)
    old = source_of(widget)
    widget.data = df.iloc[1:]  # replaces the figure and its source
    assert source_of(widget) is not old
    old.selected.indices = [0]
    assert widget.highlighted == []
