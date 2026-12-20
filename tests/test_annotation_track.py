"""Tests for the AnnotationTrack widget."""

import pandas as pd
import panel as pn
import pytest
from bokeh.models import DataRange1d, HoverTool

from tseda.widgets import AnnotationTrack


@pytest.fixture
def table():
    """Two overlapping genes in two lanes and a region in lane 0."""
    return pd.DataFrame(
        {
            "start": [0, 5, 20],
            "end": [10, 15, 30],
            "lane": [0, 1, 0],
            "name": ["a", "b", "c"],
            "strand": ["+", "-", ""],
            "note": ["first", "", "region"],
        }
    )


def source_data(widget):
    return widget.figure().renderers[0].data_source.data


def test_each_feature_is_a_box_from_its_start_to_its_end(table):
    data = source_data(AnnotationTrack(annotations=table))
    assert data["left"] == [0, 5, 20]
    assert data["right"] == [10, 15, 30]


def test_lane_zero_is_on_top_and_lanes_do_not_overlap(table):
    data = source_data(AnnotationTrack(annotations=table))
    assert data["top"][0] == data["top"][2]
    assert data["top"][0] > data["top"][1]
    assert data["bottom"][0] >= data["top"][1]


def test_the_hover_shows_name_position_strand_and_note(table):
    widget = AnnotationTrack(annotations=table)
    data = source_data(widget)
    assert data["name"] == ["a", "b", "c"]
    assert data["strand"] == ["+", "-", ""]
    assert data["note"] == ["first", "", "region"]
    hover = [t for t in widget.figure().tools if isinstance(t, HoverTool)]
    assert len(hover) == 1


def test_optional_columns_may_be_left_out(table):
    widget = AnnotationTrack(annotations=table[["start", "end", "lane"]])
    data = source_data(widget)
    assert data["name"] == ["", "", ""]


def test_missing_text_is_shown_as_empty(table):
    table.loc[0, "note"] = None
    assert source_data(AnnotationTrack(annotations=table))["note"][0] == ""


def test_the_height_grows_with_the_number_of_lanes(table):
    one = AnnotationTrack(annotations=table[table["lane"] == 0])
    two = AnnotationTrack(annotations=table)
    assert two.figure().height - one.figure().height == two.lane_height


def test_no_annotations_gives_an_empty_track():
    for widget in (
        AnnotationTrack(),
        AnnotationTrack(annotations=pd.DataFrame(columns=["start", "end"])),
    ):
        fig = widget.figure()
        assert fig.renderers == []


def test_the_x_axis_can_be_hidden(table):
    assert AnnotationTrack(annotations=table).figure().xaxis[0].visible
    hidden = AnnotationTrack(annotations=table, show_xaxis=False)
    assert not hidden.figure().xaxis[0].visible


@pytest.mark.parametrize("column", ["start", "end", "lane"])
def test_a_missing_required_column_is_refused(table, column):
    with pytest.raises(ValueError, match=r"need the columns"):
        AnnotationTrack(annotations=table.drop(columns=column))


def test_a_feature_that_ends_before_it_starts_is_refused(table):
    table.loc[0, "end"] = -1
    with pytest.raises(ValueError, match=r"ends before it starts"):
        AnnotationTrack(annotations=table).figure()


def test_a_negative_lane_is_refused(table):
    table.loc[0, "lane"] = -1
    with pytest.raises(ValueError, match=r"cannot be negative"):
        AnnotationTrack(annotations=table).figure()


def test_widgets_given_one_range_share_their_x_axis(table):
    shared = DataRange1d()
    first, second = (
        AnnotationTrack(annotations=table, x_range=shared) for _ in range(2)
    )
    assert first.figure().x_range is shared
    assert second.figure().x_range is shared


def test_tracks_have_their_own_x_range_by_default(table):
    first, second = (AnnotationTrack(annotations=table) for _ in range(2))
    assert first.figure().x_range is not second.figure().x_range


def test_new_annotations_redraw_the_track(table):
    widget = AnnotationTrack(annotations=table)
    widget.annotations = table.iloc[:1]
    assert widget._pane.object.renderers[0].data_source.data["left"] == [0]


def test_the_input_is_not_modified(table):
    before = table.copy()
    AnnotationTrack(annotations=table).figure()
    pd.testing.assert_frame_equal(table, before)


def test_renders_to_a_panel_pane(table):
    assert isinstance(
        AnnotationTrack(annotations=table).__panel__(), pn.pane.Bokeh
    )


def test_a_refused_table_leaves_the_previous_one_in_place(table):
    widget = AnnotationTrack(annotations=table)
    with pytest.raises(ValueError, match=r"need the columns"):
        widget.annotations = table.drop(columns="lane")
    assert widget.annotations is table
    widget.color = "#ff0000"
    assert widget._pane.object.renderers[0].data_source.data["left"] == [
        0,
        5,
        20,
    ]


def test_unsigned_lanes_are_drawn_where_signed_lanes_are(table):
    signed = source_data(AnnotationTrack(annotations=table))
    table["lane"] = table["lane"].astype("uint64")
    unsigned = source_data(AnnotationTrack(annotations=table))
    assert unsigned["top"] == signed["top"]
    assert unsigned["bottom"] == signed["bottom"]


def test_lanes_that_are_not_integers_are_refused(table):
    table["lane"] = [0.0, 0.5, 0.0]
    with pytest.raises(ValueError, match=r"must be integers"):
        AnnotationTrack(annotations=table)


@pytest.mark.parametrize("column", ["start", "end", "lane"])
def test_missing_values_in_a_required_column_are_refused(table, column):
    widget = AnnotationTrack(annotations=table)
    broken = table.copy()
    broken[column] = pd.array([0, 1, pd.NA], dtype="Int64")
    with pytest.raises(ValueError, match=r"have missing values"):
        widget.annotations = broken
    assert widget.annotations is table


def test_the_borders_can_be_set(table):
    fig = AnnotationTrack(
        annotations=table, border_left=90, border_right=30
    ).figure()
    assert fig.min_border_left == 90
    assert fig.min_border_right == 30


def test_a_legend_that_cannot_be_seen_takes_the_space_of_another(table):
    widget = AnnotationTrack(annotations=table, legend_labels=["x", "y"])
    fig = widget.figure()
    legend = fig.legend[0]
    assert [item.label.value for item in legend.items] == ["x", "y"]
    assert legend.label_text_alpha == 0
    assert legend.border_line_alpha == 0
    # The boxes are still the first thing drawn.
    assert fig.renderers[0].data_source.data["left"] == [0, 5, 20]


def test_without_legend_labels_there_is_no_legend(table):
    assert AnnotationTrack(annotations=table).figure().legend == []


def test_the_legend_space_is_also_kept_without_annotations():
    fig = AnnotationTrack(legend_labels=["x"]).figure()
    assert len(fig.legend[0].items) == 1
