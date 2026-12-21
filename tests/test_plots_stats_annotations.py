"""Tests for the annotation track above the statistics plots."""

import holoviews as hv
import pandas as pd
import panel as pn
import pytest

from tseda.plots import MultiwayStatsPlot, OnewayStatsPlot
from tseda.plots.stats import curves_and_boxplots
from tseda.widgets.boxplot import boxplot_width

# Two overlapping genes and a third that does not overlap them.
GENES = pd.DataFrame(
    {
        "start": [10, 30, 60],
        "end": [50, 40, 90],
        "name": ["a", "b", "c"],
        "note": ["first", "", "third"],
    }
)


def make(kind, ts, **options):
    """Return a plot of two sample sets (and the pair of them)."""
    plot = kind(
        ts=ts,
        sample_sets={"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]},
        window_size=50,
        **options,
    )
    if kind is MultiwayStatsPlot:
        plot.comparisons.value = [("a", "b")]
    return plot


@pytest.fixture(params=[OnewayStatsPlot, MultiwayStatsPlot])
def kind(request):
    return request.param


@pytest.fixture
def annotated(kind, small_ts):
    return make(kind, small_ts, annotations=GENES)


def parts(plot):
    """Return the row of the track, the track figure and the curves figure.

    Panel puts the panes of the widgets in the layout, so these are the
    Bokeh figures that the browser gets.
    """
    column = plot.__panel__()[0]
    track_row, plots = column[0], column[1]
    return track_row, track_row[1].object, hv.render(plots[0].object)


def test_without_annotations_there_is_no_track(kind, small_ts):
    first = make(kind, small_ts).__panel__()[0]
    assert isinstance(first, pn.Row)
    assert len(first) == 2


def test_an_empty_table_gives_no_track(kind, small_ts):
    empty = GENES.iloc[:0]
    first = make(kind, small_ts, annotations=empty).__panel__()[0]
    assert isinstance(first, pn.Row)


def test_the_track_is_above_the_curves(annotated):
    column = annotated.__panel__()[0]
    assert isinstance(column, pn.Column)
    assert isinstance(column[0], pn.Row)
    assert isinstance(column[1], pn.Row)
    _, track, curves = parts(annotated)
    assert track.renderers
    assert curves.renderers


def test_the_track_draws_the_genes_in_lanes(annotated):
    _, track, _ = parts(annotated)
    data = track.renderers[0].data_source.data
    assert data["left"] == [10, 30, 60]
    assert data["right"] == [50, 40, 90]
    assert data["name"] == ["a", "b", "c"]
    # The second gene overlaps the first and is drawn in the next lane.
    assert data["top"][1] < data["top"][0]
    assert data["top"][2] == data["top"][0]


def test_the_given_table_is_not_modified(kind, small_ts):
    table = GENES.copy()
    make(kind, small_ts, annotations=table)
    pd.testing.assert_frame_equal(table, GENES)


def test_the_curves_and_the_track_share_the_x_range(annotated):
    _, track, curves = parts(annotated)
    assert track.x_range is curves.x_range


def test_the_x_range_spans_the_sequence(annotated, small_ts):
    _, track, _ = parts(annotated)
    assert track.x_range.start == 0
    assert track.x_range.end == small_ts.sequence_length


def test_the_track_has_the_borders_of_the_curves(annotated):
    _, track, curves = parts(annotated)
    assert track.min_border_left == curves.min_border_left
    assert track.min_border_right == curves.min_border_right
    assert track.min_border_left >= 50


def test_the_track_has_no_x_axis(annotated):
    _, track, _ = parts(annotated)
    assert not track.xaxis[0].visible


def test_the_track_is_as_wide_as_the_curves(annotated):
    row, _, _ = parts(annotated)
    boxes = hv.render(annotated.__panel__()[0][1][1].object)
    # The space right of the track is the boxplot and its margins.
    assert row[2].width >= boxes.width
    assert row[0].width > 0


def test_the_legend_is_below_the_curves_so_the_axes_line_up(small_ts):
    # A legend at the side takes width from the plot area of the curves and
    # not from the track, which would put the two x axes out of line.
    plot = make(OnewayStatsPlot, small_ts, annotations=GENES)
    _, _, curves = parts(plot)

    def kinds(side):
        return [type(item).__name__ for item in side]

    assert "Legend" in kinds(curves.below)
    assert "Legend" not in kinds(curves.right)


def test_new_annotations_redraw_the_plot(kind, small_ts):
    plot = make(kind, small_ts)
    plot.annotations = GENES
    assert isinstance(plot.__panel__()[0], pn.Column)
    plot.annotations = GENES.iloc[:1]
    _, track, _ = parts(plot)
    assert track.renderers[0].data_source.data["left"] == [10]


def test_the_track_goes_away_with_the_annotations(annotated):
    annotated.annotations = None
    assert isinstance(annotated.__panel__()[0], pn.Row)


def test_annotations_and_other_options_redraw_once(annotated, kind):
    builds = []
    original = annotated._build

    def counting():
        builds.append(1)
        return original()

    annotated._build = counting
    annotated.param.update(annotations=GENES.iloc[:2], window_size=25)
    assert len(builds) == 1


@pytest.mark.parametrize("column", ["start", "end"])
def test_annotations_need_start_and_end(kind, small_ts, column):
    with pytest.raises(ValueError, match=r"need the columns"):
        make(kind, small_ts, annotations=GENES.drop(columns=column))


def test_a_feature_that_ends_before_it_starts_is_refused(kind, small_ts):
    with pytest.raises(ValueError, match=r"ends before it starts"):
        make(kind, small_ts, annotations=GENES.assign(end=[5, 5, 5]))


def test_missing_positions_are_refused(kind, small_ts):
    broken = GENES.assign(start=pd.array([10, pd.NA, 60], dtype="Int64"))
    with pytest.raises(ValueError, match=r"have missing values"):
        make(kind, small_ts, annotations=broken)


def test_a_refused_table_keeps_the_previous_annotations(annotated):
    with pytest.raises(ValueError, match=r"need the columns"):
        annotated.annotations = GENES.drop(columns="end")
    assert annotated.annotations is GENES
    annotated.window_size = 25
    assert isinstance(annotated.__panel__()[0], pn.Column)


def test_annotations_are_not_a_control(annotated):
    names = [
        getattr(w, "name", "")
        for w in annotated.controls.select(pn.widgets.Widget)
    ]
    assert "Annotations" not in names


def test_the_spacer_counts_only_the_boxes_that_are_drawn():
    data = pd.DataFrame(
        {"a": [1.0, 2.0], "b": [float("nan")] * 2, "c": [2.0, 1.0]},
        index=[0, 50],
    )
    colors = {"a": "red", "b": "green", "c": "blue"}
    drawn = curves_and_boxplots(
        data, colors, "y", annotations=GENES, length=100
    )
    # `b` has no finite value, so the boxplot has two boxes.
    assert drawn[0][2].width == boxplot_width(2) + 30
    boxes = hv.render(drawn[1][1].object)
    assert boxes.width == boxplot_width(2)


@pytest.mark.parametrize("column", ["start", "end"])
def test_missing_positions_in_an_object_column_are_refused(
    kind, small_ts, column
):
    broken = pd.DataFrame(
        {"start": [10, 30], "end": [20, 40]}, dtype=object
    ).assign(**{column: [pd.NA, 5]})
    with pytest.raises(ValueError, match=r"have missing values"):
        make(kind, small_ts, annotations=broken)
