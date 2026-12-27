"""Tests for the edge segments widget."""

import holoviews as hv
import pandas as pd
import pytest
from bokeh.models import LogScale, Range1d

from tseda.widgets import EdgeSegments

EDGES = pd.DataFrame(
    {
        "left": [0.0, 50.0, 20.0],
        "right": [50.0, 100.0, 80.0],
        "time": [1.0, 10.0, 100.0],
    }
)
HISTOGRAM = pd.DataFrame(
    {"start": [1.0, 10.0], "end": [10.0, 100.0], "span": [60.0, 40.0]}
)


def figures_of(widget):
    """Render what the widget shows: the segments, then any histogram."""
    return [hv.render(pane.object) for pane in widget.__panel__()]


def test_each_edge_is_a_segment_at_its_time():
    figure = hv.render(EdgeSegments(data=EDGES).segments())
    data = figure.renderers[0].data_source.data
    assert data["left"].tolist() == [0, 50, 20]
    assert data["right"].tolist() == [50, 100, 80]
    assert data["time"].tolist() == [1, 10, 100]
    glyph = figure.renderers[0].glyph
    assert (glyph.x0, glyph.x1, glyph.y0, glyph.y1) == (
        "left",
        "right",
        "time",
        "time",
    )


def test_the_options_reach_the_figure():
    widget = EdgeSegments(
        data=EDGES, line_width=3, title="Edges", height=250, ylabel="Age"
    )
    figure = hv.render(widget.segments())
    assert figure.renderers[0].glyph.line_width == 3
    assert figure.title.text == "Edges"
    assert figure.height == 250
    assert figure.yaxis[0].axis_label == "Age"


def test_the_time_axis_is_logarithmic_and_starts_at_the_youngest_edge():
    figure = hv.render(EdgeSegments(data=EDGES).segments())
    assert isinstance(figure.y_scale, LogScale)
    # Not at 0.01, the default of a log axis, which would leave most of
    # the plot empty.
    assert 0.5 < figure.y_range.start <= 1
    assert 100 <= figure.y_range.end < 200


def test_a_linear_time_axis_takes_times_of_zero():
    edges = EDGES.assign(time=[0.0, 5.0, 10.0])
    figure = hv.render(EdgeSegments(data=edges, logy=False).segments())
    assert not isinstance(figure.y_scale, LogScale)


def test_times_that_are_not_positive_are_refused_on_a_log_axis():
    edges = EDGES.assign(time=[0.0, 5.0, 10.0])
    widget = EdgeSegments(data=edges, logy=False)
    with pytest.raises(ValueError, match="positive"):
        widget.logy = True


def test_a_table_without_the_columns_is_refused():
    with pytest.raises(ValueError, match="right"):
        EdgeSegments(data=EDGES.drop(columns="right"))


def test_without_edges_only_the_axes_are_drawn():
    for widget in (
        EdgeSegments(),
        EdgeSegments(data=EDGES.iloc[:0]),
    ):
        figure = hv.render(widget.segments())
        assert len(figure.renderers[0].data_source.data["left"]) == 0


def test_the_histogram_shares_the_time_axis_with_the_segments():
    figures = figures_of(EdgeSegments(data=EDGES, histogram=HISTOGRAM))
    assert len(figures) == 2
    assert figures[0].y_range is figures[1].y_range
    assert all(isinstance(figure.y_scale, LogScale) for figure in figures)


def test_the_bars_stand_on_the_time_bins_and_grow_with_the_span():
    figures = figures_of(EdgeSegments(data=EDGES, histogram=HISTOGRAM))
    bars = next(
        figure.renderers[0]
        for figure in figures
        if type(figure.renderers[0].glyph).__name__ == "Quad"
    )
    glyph = bars.glyph
    data = bars.data_source.data
    # The axes are swapped: HoloViews calls the span `top` and maps it to
    # the right edge, and the bin starts (`left`) to the bottom.
    assert (glyph.left, glyph.right) == (0, "top")
    assert (glyph.bottom, glyph.top) == ("left", "right")
    assert list(data["top"]) == [60, 40]
    assert list(data["left"]) == [1, 10]
    assert list(data["right"]) == [10, 100]


def test_there_is_no_histogram_unless_one_is_given():
    widget = EdgeSegments(data=EDGES)
    assert widget.bars() is None
    assert len(figures_of(widget)) == 1


def test_a_histogram_needs_its_columns_and_positive_bins():
    with pytest.raises(ValueError, match="span"):
        EdgeSegments(data=EDGES, histogram=HISTOGRAM.drop(columns="span"))
    bad = HISTOGRAM.assign(start=[0.0, 10.0])
    with pytest.raises(ValueError, match="positive"):
        EdgeSegments(data=EDGES, histogram=bad)


def test_an_empty_histogram_is_drawn_as_axes():
    widget = EdgeSegments(data=EDGES, histogram=HISTOGRAM.iloc[:0])
    assert len(figures_of(widget)) == 2


def test_assigning_new_data_redraws_the_pane():
    widget = EdgeSegments(data=EDGES)
    before = widget.__panel__()[0].object
    widget.data = EDGES.iloc[:1]
    after = widget.__panel__()[0].object
    assert after is not before
    figure = hv.render(after)
    assert len(figure.renderers[0].data_source.data["left"]) == 1


def test_a_histogram_can_be_added_and_taken_away():
    widget = EdgeSegments(data=EDGES)
    assert len(widget.__panel__()) == 1
    widget.histogram = HISTOGRAM
    assert len(widget.__panel__()) == 2
    widget.histogram = None
    assert len(widget.__panel__()) == 1


def test_a_linear_time_axis_has_a_margin():
    edges = EDGES.assign(time=[0.0, 5.0, 10.0])
    figure = hv.render(EdgeSegments(data=edges, logy=False).segments())
    assert figure.y_range.start < 0
    assert figure.y_range.end > 10


def test_a_histogram_without_a_column_is_refused_with_a_value_error():
    for column in ("start", "end", "span"):
        bad = HISTOGRAM.drop(columns=column)
        with pytest.raises(ValueError, match=column):
            EdgeSegments(data=EDGES, histogram=bad)
        widget = EdgeSegments(data=EDGES, histogram=HISTOGRAM)
        with pytest.raises(ValueError, match=column):
            widget.histogram = bad


def test_edges_without_the_time_are_refused_with_a_value_error():
    with pytest.raises(ValueError, match="time"):
        EdgeSegments(data=EDGES.drop(columns="time"))


def test_a_histogram_with_a_gap_between_its_bins_is_refused():
    gap = HISTOGRAM.assign(start=[1.0, 20.0], end=[10.0, 100.0])
    with pytest.raises(ValueError, match="start where the one before ends"):
        EdgeSegments(data=EDGES, histogram=gap)


def test_bins_that_meet_up_to_rounding_are_accepted():
    touching = HISTOGRAM.assign(start=[1.0, 10.0 * (1 + 1e-12)])
    EdgeSegments(data=EDGES, histogram=touching)


def test_a_given_x_range_is_shared_by_the_segments():
    shared = Range1d(start=0, end=100)
    widget = EdgeSegments(data=EDGES, x_range=shared)
    assert figures_of(widget)[0].x_range is shared


def test_the_x_range_is_kept_beside_a_histogram():
    shared = Range1d(start=0, end=100)
    widget = EdgeSegments(data=EDGES, histogram=HISTOGRAM, x_range=shared)
    segments, bars = figures_of(widget)
    assert segments.x_range is shared
    assert bars.x_range is not shared
    assert segments.y_range is bars.y_range  # the time axes stay linked


def test_a_new_x_range_redraws_the_segments():
    widget = EdgeSegments(data=EDGES)
    shared = Range1d(start=0, end=100)
    widget.x_range = shared
    assert figures_of(widget)[0].x_range is shared


def test_the_borders_reach_the_segments():
    widget = EdgeSegments(data=EDGES, border_left=100, border_right=20)
    figure = figures_of(widget)[0]
    assert (figure.min_border_left, figure.min_border_right) == (100, 20)


def test_the_borders_and_the_shared_time_axis_go_together():
    widget = EdgeSegments(
        data=EDGES, histogram=HISTOGRAM, border_left=100, border_right=20
    )
    segments, bars = figures_of(widget)
    assert segments.min_border_left == 100
    assert segments.y_range is bars.y_range
