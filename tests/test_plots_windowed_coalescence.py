"""Tests for the windowed coalescence plot, which needs no datastore."""

import math

import holoviews as hv
import numpy as np
import panel as pn
import pytest
import tskit
from bokeh.models import Range1d

from tseda.compute import pair_coalescence_rate
from tseda.plots import WindowedCoalescencePlot
from tseda.plots._coalescence import (
    DIFFERENT_AGES_TEXT,
    NO_PLOT_TEXT,
    UNCALIBRATED_TEXT,
)
from tseda.plots.windowed_coalescence import TOO_FEW_BINS_TEXT
from tseda.widgets import BinnedHeatmap

SETS = {"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]}
NAMES = {"a": "Alpha", "b": "Beta"}


@pytest.fixture
def calibrated_ts():
    """Balanced tree of 8 samples: nodes at 1 (pairs), 2 (fours), 3 (root)."""
    ts = tskit.Tree.generate_balanced(8, span=100).tree_sequence
    tables = ts.dump_tables()
    tables.time_units = "generations"
    return tables.tree_sequence()


@pytest.fixture
def plot(calibrated_ts):
    return WindowedCoalescencePlot(
        ts=calibrated_ts,
        sample_sets=SETS,
        names=NAMES,
        window_size=50,
        num_bins=2,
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


def test_the_table_has_a_row_per_bin_and_a_column_per_window(plot):
    data = plot.data()
    # breaks 0, 1, 3, inf: the bin from 0 and the open bin are left out
    assert data.index.tolist() == [1.0]
    assert data.columns.tolist() == [0.0, 50.0]


def test_values_match_the_rates_of_the_compute_layer(calibrated_ts, plot):
    plot.pair_select.value = ("a", "b")
    breaks = [0.0, 1.0, 3.0, math.inf]
    expected = pair_coalescence_rate(
        calibrated_ts, SETS, [("a", "b")], breaks, windows=[0, 50, 100]
    )[("a", "b")].unstack(0)
    data = plot.data()
    assert data.shape == (1, 2)
    value = expected.loc[1.0].to_numpy()
    shown = data.loc[1.0].to_numpy()
    # a rate of zero is blank
    assert np.array_equal(
        np.where(value > 0, value, np.nan), shown, equal_nan=True
    )


def test_the_rate_within_a_set_is_the_default(plot):
    assert plot._pair == ("a", "a")
    assert plot.pair_select.value == ("a", "a")
    assert list(plot.pair_select.options) == ["Alpha", "Beta", "Alpha & Beta"]


def test_population_size_is_the_inverse_of_the_rate(plot):
    rate = plot.data()
    plot.statistic = "population size"
    assert plot.data().to_numpy() == pytest.approx(1 / rate.to_numpy())


def test_the_options_reach_the_figure(plot):
    plot.param.update(height=250, title="Rates", log_colour=False)
    heatmap = plot.heatmap
    assert isinstance(heatmap, BinnedHeatmap)
    assert heatmap.height == 250
    assert heatmap.title == "Rates"
    assert heatmap.logy is True
    assert heatmap.logz is False
    assert heatmap.xend == 100.0
    assert heatmap.clabel == "Alpha: rate"
    assert heatmap.ylabel == "Time (generations)"


def test_the_last_bin_ends_at_the_oldest_node(plot):
    assert plot.heatmap.yend == 3.0


@pytest.mark.parametrize(
    "change",
    [
        {"statistic": "population size"},
        {"num_bins": 3},
        {"window_size": 25},
        {"log_colour": False},
        {"height": 200},
        {"title": "New"},
    ],
)
def test_a_change_of_an_option_redraws(plot, change):
    builds = count_builds(plot)
    plot.param.update(**change)
    assert len(builds) == 1


def test_a_change_of_the_pair_redraws_once(plot):
    builds = count_builds(plot)
    plot.pair_select.value = ("a", "b")
    assert len(builds) == 1
    assert plot.heatmap.clabel == "Alpha & Beta: rate"


def test_update_redraws_once(plot):
    builds = count_builds(plot)
    plot.param.update(num_bins=3, window_size=25)
    assert len(builds) == 1


def test_a_pair_of_a_removed_set_goes_back_to_the_first_set(plot):
    plot.pair_select.value = ("a", "b")
    plot.sample_sets = {"a": SETS["a"], "c": [4, 5]}
    assert plot.pair_select.value == ("a", "a")
    assert plot._pair == ("a", "a")


def test_the_pair_is_kept_when_other_things_change(plot):
    plot.pair_select.value = ("a", "b")
    plot.num_bins = 3
    assert plot.pair_select.value == ("a", "b")


def test_the_widgets_of_controls_drive_the_plot(plot):
    controls = plot.controls
    selects = [
        w for w in controls.select(pn.widgets.Select) if w.name == "Pair"
    ]
    assert len(selects) == 1
    selects[0].value = ("b", "b")
    assert plot.heatmap.clabel == "Beta: rate"
    sliders = {w.name: w for w in controls.select(pn.widgets.Widget) if w.name}
    sliders["Time bins"].value = 3
    assert plot.num_bins == 3


def test_no_input_shows_a_message(calibrated_ts):
    plot = WindowedCoalescencePlot()
    assert plot.heatmap is None
    assert texts_of(plot) == [NO_PLOT_TEXT]
    with pytest.raises(ValueError, match="Give a tree sequence"):
        plot.data()


def test_uncalibrated_times_show_a_message(calibrated_ts):
    tables = calibrated_ts.dump_tables()
    tables.time_units = tskit.TIME_UNITS_UNCALIBRATED
    plot = WindowedCoalescencePlot(ts=tables.tree_sequence(), sample_sets=SETS)
    assert plot.heatmap is None
    assert texts_of(plot) == [UNCALIBRATED_TEXT]


def test_samples_of_different_ages_show_a_message(calibrated_ts):
    tables = calibrated_ts.dump_tables()
    times = tables.nodes.time
    times[:4] = 0.5
    tables.nodes.time = times
    tables.sort()
    plot = WindowedCoalescencePlot(ts=tables.tree_sequence(), sample_sets=SETS)
    assert texts_of(plot) == [DIFFERENT_AGES_TEXT]


def test_one_bin_from_zero_leaves_nothing_to_draw(calibrated_ts):
    plot = WindowedCoalescencePlot(
        ts=calibrated_ts, sample_sets=SETS, num_bins=1
    )
    assert plot.heatmap is None
    assert texts_of(plot) == [TOO_FEW_BINS_TEXT]


def test_duplicate_names_are_refused(calibrated_ts):
    with pytest.raises(ValueError, match="different names"):
        WindowedCoalescencePlot(
            ts=calibrated_ts, sample_sets=SETS, names={"a": "X", "b": "X"}
        )


def test_overlapping_sets_are_refused(calibrated_ts):
    with pytest.raises(ValueError, match="Sample 1"):
        WindowedCoalescencePlot(
            ts=calibrated_ts, sample_sets={"a": [0, 1], "b": [1, 2]}
        )


def test_a_set_named_like_a_pair_is_told_apart(calibrated_ts):
    plot = WindowedCoalescencePlot(
        ts=calibrated_ts,
        sample_sets={0: [0, 1], 1: [2, 3], 2: [4, 5]},
        names={0: "A", 1: "B", 2: "A & B"},
        window_size=50,
    )
    assert list(plot.pair_select.options) == [
        "A",
        "B",
        "A & B (2)",
        "A & B (0, 1)",
        "A & A & B",
        "B & A & B",
    ]


def test_the_windows_are_in_the_right_order(two_tree_ts):
    plot = WindowedCoalescencePlot(
        ts=two_tree_ts,
        sample_sets={"a": [0, 1], "b": [2, 3]},
        window_size=50,
        num_bins=2,
    )
    plot.pair_select.value = ("a", "b")
    data = plot.data()
    # breaks 0, 1, 2, inf: only the bin [1, 2) is kept. No pair coalesces
    # in it in the first window, half of them do in the second.
    assert data.index.tolist() == [1.0]
    assert np.isnan(data.loc[1.0, 0.0])
    assert data.loc[1.0, 50.0] == pytest.approx(math.log(2))
    # within a the only pair joins at 1, an infinite rate that is blank
    plot.pair_select.value = ("a", "a")
    assert np.isnan(plot.data().loc[1.0, 0.0])


def test_a_given_x_range_reaches_the_heatmap(plot):
    shared = Range1d(start=0, end=100)
    plot.x_range = shared
    assert plot.heatmap.x_range is shared
    assert hv.render(plot.heatmap.heatmap()).x_range is shared


def test_a_new_x_range_redraws_once(plot):
    builds = count_builds(plot)
    plot.x_range = Range1d(start=0, end=100)
    assert len(builds) == 1
