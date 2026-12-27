"""Tests for the topology weights plot, which needs no datastore."""

import itertools

import numpy as np
import panel as pn
import pytest
import tskit
from bokeh.models import Range1d

from tseda.compute import topology_weights
from tseda.plots import TopologyWeightsPlot
from tseda.plots.topologies import (
    NO_PLOT_TEXT,
    TOPOLOGIES_TEXT,
    WRONG_NUMBER_TEXT,
)
from tseda.widgets import StackedArea

SETS = {"a": [0], "b": [1], "c": [2], "d": [3]}
NAMES = {"a": "A", "b": "B", "c": "C", "d": "D"}
AB, AC, AD = "((A,B),C,D)", "((A,C),B,D)", "(A,(B,C),D)"


@pytest.fixture
def plot(three_tree_ts):
    return TopologyWeightsPlot(
        ts=three_tree_ts, sample_sets=SETS, names=NAMES, window_size=50
    )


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


def test_the_table_is_the_weights_of_the_compute_layer(three_tree_ts, plot):
    expected = topology_weights(
        three_tree_ts,
        {"A": [0], "B": [1], "C": [2], "D": [3]},
        windows=[0, 50, 100, 150],
        trees_per_window=plot.trees_per_window,
    )
    data = plot.data()
    assert data.columns.tolist() == [AB, AC, AD]
    assert data.equals(expected)
    assert data.to_numpy().tolist() == [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]


def test_the_areas_have_a_window_start_and_end_for_each_row(plot):
    areas = plot.areas
    assert isinstance(areas, StackedArea)
    assert areas.data.index.tolist() == [(0, 50), (50, 100), (100, 150)]
    assert areas.data.columns.tolist() == [AB, AC, AD]


def test_the_names_of_the_sets_label_the_topologies(three_tree_ts):
    plot = TopologyWeightsPlot(
        ts=three_tree_ts,
        sample_sets=SETS,
        names={"a": "CEU", "b": "CHB", "c": "YRI", "d": "chimp"},
        window_size=50,
    )
    assert "((CEU,CHB),YRI,chimp)" in plot.data().columns


def test_the_citation_is_shown_under_the_plot(plot):
    assert texts_of(plot) == [TOPOLOGIES_TEXT]
    assert "10.1534/genetics.116.194720" in TOPOLOGIES_TEXT


def test_the_options_reach_the_figure(plot):
    plot.param.update(height=250, title="Weights", legend_position="bottom")
    areas = plot.areas
    assert areas.height == 250
    assert areas.title == "Weights"
    assert areas.legend_position == "bottom"
    assert areas.ylabel == "Weight"


@pytest.mark.parametrize(
    "change",
    [
        {"window_size": 75},
        {"trees_per_window": 2},
        {"height": 200},
        {"title": "New"},
        {"legend_position": "bottom"},
        {"names": {"a": "X", "b": "B", "c": "C", "d": "D"}},
    ],
)
def test_a_change_of_an_option_redraws(plot, change):
    builds = count_builds(plot)
    plot.param.update(**change)
    assert len(builds) == 1


def test_update_redraws_once(plot):
    builds = count_builds(plot)
    plot.param.update(window_size=75, trees_per_window=2)
    assert len(builds) == 1


def test_the_window_size_sets_the_number_of_rows(plot):
    plot.window_size = 75
    assert plot.data().index.tolist() == [0.0, 75.0]


def test_the_trees_per_window_limit_is_used(three_tree_ts, plot):
    plot.param.update(window_size=150, trees_per_window=1)
    # One position, in the middle of tree 2.
    assert plot.data().iloc[0].tolist() == [0.0, 1.0, 0.0]


def test_the_widgets_of_controls_drive_the_plot(plot):
    widgets = {
        w.name: w for w in plot.controls.select(pn.widgets.Widget) if w.name
    }
    widgets["Trees per window"].value = 3
    assert plot.trees_per_window == 3
    widgets["Window size"].value = 75
    assert plot.window_size == 75
    assert len(plot.areas.data) == 2


def test_no_input_shows_a_message(three_tree_ts):
    plot = TopologyWeightsPlot(ts=three_tree_ts)
    assert texts_of(plot) == [NO_PLOT_TEXT]
    assert plot.areas is None
    with pytest.raises(ValueError, match="Give a tree sequence"):
        plot.data()


@pytest.mark.parametrize("count", [1, 3, 6])
def test_the_wrong_number_of_sets_shows_a_message(three_tree_ts, count):
    sets = {f"s{i}": [i] for i in range(count)}
    ts = tskit.Tree.generate_balanced(8).tree_sequence
    plot = TopologyWeightsPlot(ts=ts, sample_sets=sets)
    assert texts_of(plot) == [WRONG_NUMBER_TEXT]
    assert plot.areas is None


def test_a_set_without_nodes_is_left_out(three_tree_ts):
    plot = TopologyWeightsPlot(
        ts=three_tree_ts, sample_sets={**SETS, "e": []}, window_size=50
    )
    assert plot.areas is not None


def test_duplicate_names_are_refused(three_tree_ts):
    with pytest.raises(ValueError, match="same name"):
        TopologyWeightsPlot(
            ts=three_tree_ts,
            sample_sets=SETS,
            names={"a": "X", "b": "X"},
        )


def test_overlapping_sets_are_refused(three_tree_ts):
    with pytest.raises(ValueError, match="both sample sets"):
        TopologyWeightsPlot(ts=three_tree_ts, sample_sets={**SETS, "d": [0]})


def test_the_plot_works_without_calibrated_times(three_tree_ts):
    # Topologies do not depend on time.
    assert three_tree_ts.time_units != "generations"
    plot = TopologyWeightsPlot(ts=three_tree_ts, sample_sets=SETS)
    assert plot.areas is not None


def test_a_given_x_range_reaches_the_areas(plot):
    shared = Range1d(start=0, end=150)
    plot.x_range = shared
    assert plot.areas.x_range is shared
    assert plot.areas.figure().x_range is shared


def test_a_new_x_range_redraws_once(plot):
    builds = count_builds(plot)
    plot.x_range = Range1d(start=0, end=150)
    assert len(builds) == 1


def windows_drawn(plot):
    """Return the (start, end) of each window of the areas."""
    return [(float(a), float(b)) for a, b in plot.areas.data.index]


def pairs_of(breakpoints):
    return list(itertools.pairwise(breakpoints))


def test_without_a_window_size_the_sequence_has_forty_windows(three_tree_ts):
    plot = TopologyWeightsPlot(ts=three_tree_ts, sample_sets=SETS)
    assert plot.window_size is None
    expected = pairs_of(np.linspace(0, 150, 41).tolist())
    assert plot.data().index.tolist() == [start for start, _ in expected]
    assert np.allclose(windows_drawn(plot), expected)


def test_a_window_size_is_used_when_it_is_given(three_tree_ts):
    plot = TopologyWeightsPlot(
        ts=three_tree_ts, sample_sets=SETS, window_size=30
    )
    expected = pairs_of([0.0, 30.0, 60.0, 90.0, 120.0, 150.0])
    assert plot.data().index.tolist() == [start for start, _ in expected]
    assert windows_drawn(plot) == expected


def test_the_window_size_can_go_back_to_the_default(plot):
    assert windows_drawn(plot) == pairs_of([0.0, 50.0, 100.0, 150.0])
    plot.window_size = None
    expected = pairs_of(np.linspace(0, 150, 41).tolist())
    assert np.allclose(windows_drawn(plot), expected)


def test_the_window_size_widget_is_blank_by_default(three_tree_ts):
    plot = TopologyWeightsPlot(ts=three_tree_ts, sample_sets=SETS)
    widgets = {
        w.name: w for w in plot.controls.select(pn.widgets.Widget) if w.name
    }
    assert widgets["Window size"].value is None
    widgets["Window size"].value = 50
    assert plot.window_size == 50
    widgets["Window size"].value = None
    assert plot.window_size is None
