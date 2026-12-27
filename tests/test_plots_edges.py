"""Tests for the edge plot, which needs no datastore."""

import holoviews as hv
import numpy as np
import panel as pn
import pytest
import tskit
from bokeh.models import LogScale, Range1d

from tseda.compute import edge_table
from tseda.plots import EdgePlot
from tseda.plots.edges import NO_EDGES_TEXT, NO_PLOT_TEXT
from tseda.widgets import BinnedHeatmap, EdgeSegments


@pytest.fixture
def plot(two_tree_ts):
    return EdgePlot(ts=two_tree_ts)


def texts_of(plot):
    return [
        pane.object
        for pane in plot.__panel__()
        if isinstance(pane, pn.pane.Markdown)
    ]


def count_builds(plot):
    """Count the drawings of a plot from now on."""
    builds = []
    original = plot._build

    def counting():
        builds.append(1)
        return original()

    plot._build = counting
    return builds


def figure_of(plot):
    return hv.render(plot.segments.segments())


def test_the_edges_are_drawn_at_the_time_of_their_parent(plot):
    assert isinstance(plot.segments, EdgeSegments)
    assert plot.heatmap is None
    assert sorted(plot.segments.data["time"]) == [1] * 8 + [2] * 4
    assert plot.segments.logy
    assert isinstance(figure_of(plot).y_scale, LogScale)


def test_the_time_of_the_child_leaves_out_the_samples_on_a_log_axis(plot):
    plot.use_child_time = True
    assert sorted(plot.segments.data["time"]) == [1] * 4
    assert "8 edges" in texts_of(plot)[0]
    assert "child" in texts_of(plot)[0]
    assert "child" in plot.segments.ylabel


def test_a_linear_time_axis_keeps_the_edges_of_the_samples(plot):
    plot.param.update(use_child_time=True, log_time=False)
    assert sorted(plot.segments.data["time"]) == [0] * 8 + [1] * 4
    assert not isinstance(figure_of(plot).y_scale, LogScale)
    assert "edges whose time is 0" not in texts_of(plot)[0]


def test_the_options_reach_the_figure(two_tree_ts):
    plot = EdgePlot(ts=two_tree_ts, height=260, title="Edges", line_width=2.5)
    figure = figure_of(plot)
    assert figure.height == 260
    assert figure.title.text == "Edges"
    assert figure.renderers[0].glyph.line_width == 2.5
    assert figure.yaxis[0].axis_label == "Time of edge parent (generations)"


def test_the_label_has_no_units_when_there_are_none():
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    plot = EdgePlot(ts=ts)
    assert plot.segments.ylabel == "Time of edge parent"


def test_a_histogram_is_drawn_only_when_asked_for(plot):
    assert plot.segments.histogram is None
    plot.plot_hist = True
    histogram = plot.segments.histogram
    assert len(histogram) == 25
    assert histogram["span"].sum() == 12 * 50
    assert "bars" in texts_of(plot)[0]
    plot.num_bins = 4
    assert len(plot.segments.histogram) == 4


def test_the_histogram_follows_the_time_axis(plot):
    plot.param.update(
        plot_hist=True, use_child_time=True, log_time=False, num_bins=2
    )
    histogram = plot.segments.histogram
    assert histogram["span"].tolist() == [400, 200]
    assert histogram["start"].iloc[0] == 0


def test_each_option_redraws(plot):
    builds = count_builds(plot)
    for name, value in [
        ("use_child_time", True),
        ("log_time", False),
        ("plot_hist", True),
        ("num_bins", 5),
        ("line_width", 2.0),
        ("max_edges", 5),
        ("height", 300),
        ("title", "x"),
    ]:
        before = len(builds)
        setattr(plot, name, value)
        assert len(builds) == before + 1, name


def test_a_batched_update_redraws_once(plot):
    builds = count_builds(plot)
    plot.param.update(use_child_time=True, plot_hist=True, num_bins=3)
    assert len(builds) == 1


def test_more_edges_than_the_limit_are_drawn_as_a_grid(plot):
    plot.max_edges = 11
    assert plot.segments is None
    assert isinstance(plot.heatmap, BinnedHeatmap)
    assert "12 edges" in texts_of(plot)[0]
    assert "11" in texts_of(plot)[0]
    plot.max_edges = 12
    assert plot.heatmap is None
    assert plot.segments is not None


def test_the_grid_counts_the_edges(plot):
    plot.param.update(max_edges=1, log_time=False)
    counts = plot.heatmap.data
    assert counts.shape == (100, 200)
    # Each tree has six edges that span half of the genome.
    assert counts.to_numpy().sum() == 12 * 100
    assert counts.iloc[:, :100].to_numpy().sum() == 6 * 100
    figure = hv.render(plot.heatmap.heatmap())
    assert not isinstance(figure.y_scale, LogScale)


def test_the_grid_has_a_log_time_axis_by_default(plot):
    plot.max_edges = 1
    assert plot.heatmap.logy
    assert plot.heatmap.data.index[0] == 1
    assert plot.heatmap.yend == 2
    assert plot.heatmap.xend == 100
    assert plot.heatmap.ylabel == "Time of edge parent (generations)"


def test_the_grid_leaves_out_the_histogram(plot):
    plot.param.update(plot_hist=True, max_edges=1)
    assert plot.heatmap is not None
    assert "bars" not in texts_of(plot)[0]


def test_the_edges_of_the_samples_are_counted_as_left_out(two_tree_ts):
    plot = EdgePlot(ts=two_tree_ts, use_child_time=True, max_edges=1)
    assert "8 edges whose time is 0" in texts_of(plot)[0]


def test_without_a_tree_sequence_there_is_a_message():
    plot = EdgePlot()
    assert texts_of(plot) == [NO_PLOT_TEXT]
    assert plot.segments is None
    assert plot.heatmap is None


def test_without_edges_to_show_there_is_a_message(two_tree_ts):
    tables = tskit.TableCollection(sequence_length=10)
    tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    plot = EdgePlot(ts=tables.tree_sequence())
    assert texts_of(plot) == [NO_EDGES_TEXT]
    plot.ts = two_tree_ts
    assert plot.segments is not None
    plot.ts = None
    assert plot.segments is None


def test_a_new_tree_sequence_redraws(plot):
    other = tskit.Tree.generate_balanced(16, span=10).tree_sequence
    plot.ts = other
    assert len(plot.segments.data) == other.num_edges
    assert plot.segments.data["right"].max() == 10


def test_the_widgets_of_the_controls_drive_the_plot(plot):
    widgets = list(plot.controls.select(pn.widgets.Widget))
    by_name = {widget.name: widget for widget in widgets}
    assert set(by_name) == {
        "Use child time",
        "Log time",
        "Plot hist",
        "Histogram bins",
        "Line width",
        "Max edges",
    }
    by_name["Use child time"].value = True
    assert plot.use_child_time
    assert sorted(plot.segments.data["time"]) == [1] * 4
    by_name["Plot hist"].value = True
    assert plot.segments.histogram is not None
    by_name["Histogram bins"].value = 7
    assert len(plot.segments.histogram) == 7
    by_name["Max edges"].value = 3
    assert plot.segments is None
    assert plot.heatmap is not None
    by_name["Max edges"].value = 100
    assert plot.heatmap is None


def test_the_edges_drawn_are_the_edges_of_the_tree_sequence(two_tree_ts):
    plot = EdgePlot(ts=two_tree_ts)
    table = edge_table(two_tree_ts)
    drawn = plot.segments.data
    assert np.array_equal(drawn["left"], table["left"])
    assert np.array_equal(drawn["right"], table["right"])


def test_a_given_x_range_reaches_the_segments(plot):
    shared = Range1d(start=0, end=100)
    plot.x_range = shared
    assert plot.segments.x_range is shared
    assert figure_of(plot).x_range is shared


def test_a_given_x_range_reaches_the_grid(plot):
    shared = Range1d(start=0, end=100)
    plot.param.update(max_edges=5, x_range=shared)
    assert plot.segments is None
    assert hv.render(plot.heatmap.heatmap()).x_range is shared


def test_a_new_x_range_redraws_once(plot):
    builds = count_builds(plot)
    plot.x_range = Range1d(start=0, end=100)
    assert len(builds) == 1
