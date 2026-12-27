"""Tests for the coalescence rate plot, which needs no datastore."""

import math

import numpy as np
import panel as pn
import pytest
import tskit

from tseda.compute import pair_coalescence_rate
from tseda.plots import CoalescenceRatePlot
from tseda.plots._coalescence import (
    DIFFERENT_AGES_TEXT,
    NO_BINS_TEXT,
    NO_PLOT_TEXT,
    UNCALIBRATED_TEXT,
)
from tseda.plots.coalescence import NO_PAIRS_TEXT
from tseda.widgets import WindowedCurves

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
    return CoalescenceRatePlot(
        ts=calibrated_ts, sample_sets=SETS, names=NAMES, num_bins=2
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


def test_the_data_are_a_rate_per_set_and_bin(plot):
    data = plot.data()
    assert data.columns.tolist() == ["Alpha", "Beta"]
    # Bins: [0, 1), [1, 3) and [3, inf); the first has no place on a log axis.
    assert data.index.tolist() == [1.0, 3.0]
    assert data["Alpha"].iloc[0] > 0
    assert np.isnan(data["Alpha"].iloc[1])  # all pairs coalesce at 3: inf


def test_the_bins_before_the_first_value_are_dropped():
    tables = tskit.Tree.generate_balanced(
        8, span=100
    ).tree_sequence.dump_tables()
    tables.time_units = "generations"
    tables.nodes.time = np.where(
        tables.nodes.flags & tskit.NODE_IS_SAMPLE, 0.0, tables.nodes.time + 10
    )
    plot = CoalescenceRatePlot(
        ts=tables.tree_sequence(), sample_sets=SETS, num_bins=3
    )
    data = plot.data()
    # Bins [0, 1) and [1, 3.6) hold no coalescence; the nodes are at 11 to 13.
    assert data.index[0] == pytest.approx(3.6, abs=0.1)
    assert data.iloc[0].notna().all()


def test_the_first_bin_stays_when_the_samples_are_older_than_zero(
    calibrated_ts,
):
    tables = calibrated_ts.dump_tables()
    tables.nodes.time = tables.nodes.time + 10
    plot = CoalescenceRatePlot(
        ts=tables.tree_sequence(), sample_sets=SETS, num_bins=1
    )
    data = plot.data()
    assert data.index[0] == 10.0
    assert (data.iloc[0] > 0).all()


def test_samples_of_different_ages_show_a_message(calibrated_ts):
    tables = calibrated_ts.dump_tables()
    times = tables.nodes.time
    times[:4] = 0.5
    tables.nodes.time = times
    tables.sort()
    plot = CoalescenceRatePlot(ts=tables.tree_sequence(), sample_sets=SETS)
    assert plot.curves is None
    assert texts_of(plot) == [DIFFERENT_AGES_TEXT]
    with pytest.raises(ValueError, match="contemporaneous"):
        plot.data()


def test_samples_of_one_age_are_drawn_when_others_differ(calibrated_ts):
    tables = calibrated_ts.dump_tables()
    times = tables.nodes.time
    times[:4] = 10.0
    times[8:] += 20.0
    tables.nodes.time = times
    tables.sort()
    plot = CoalescenceRatePlot(
        ts=tables.tree_sequence(), sample_sets={"a": [0, 1, 2, 3]}
    )
    assert plot.curves is not None
    assert plot.data().index[0] >= 10.0


def test_curves_with_the_same_label_get_the_keys_added(calibrated_ts):
    sets = {0: [0, 1], 1: [2, 3], 2: [4, 5], 3: [6, 7]}
    names = {0: "a & b", 1: "c", 2: "a", 3: "b & c"}
    plot = CoalescenceRatePlot(
        ts=calibrated_ts,
        sample_sets=sets,
        names=names,
        num_bins=3,
        statistic="relative cross",
    )
    plot.comparisons.value = [(0, 1), (2, 3)]
    labels = plot.data().columns.tolist()
    assert labels == ["a & b & c (0, 1)", "a & b & c (2, 3)"]
    plot.statistic = "rate"
    labels = plot.data().columns.tolist()
    assert len(set(labels)) == len(labels) == 6


def test_a_set_named_like_a_pair_is_told_apart(calibrated_ts):
    sets = {0: [0, 1], 1: [2, 3], 2: [4, 5]}
    names = {0: "A", 1: "B", 2: "A & B"}
    plot = CoalescenceRatePlot(
        ts=calibrated_ts, sample_sets=sets, names=names, num_bins=3
    )
    plot.comparisons.value = [(0, 1)]
    assert plot.data().columns.tolist() == [
        "A",
        "B",
        "A & B (2)",
        "A & B (0, 1)",
    ]


def test_a_set_keeps_its_colour_when_its_label_gets_the_keys(calibrated_ts):
    sets = {0: [0, 1], 1: [2, 3], 2: [4, 5]}
    names = {0: "A", 1: "B", 2: "A & B"}
    plot = CoalescenceRatePlot(
        ts=calibrated_ts,
        sample_sets=sets,
        names=names,
        colors={"A": "#ff0000", "B": "#00ff00", "A & B": "#0000ff"},
        num_bins=3,
    )
    assert plot.curves.colors["A & B (2)"] == "#0000ff"
    assert plot.curves.colors["A"] == "#ff0000"


def test_the_chooser_labels_are_the_curve_labels(calibrated_ts):
    sets = {0: [0, 1], 1: [2, 3], 2: [4, 5]}
    names = {0: "A", 1: "B", 2: "A & B"}
    plot = CoalescenceRatePlot(
        ts=calibrated_ts, sample_sets=sets, names=names, num_bins=3
    )
    assert "A & B (0, 1)" in plot.comparisons.options
    plot.comparisons.value = [(0, 1)]
    assert plot.data().columns[-1] in plot.comparisons.options


def test_overlapping_sets_raise_even_when_the_ages_differ(calibrated_ts):
    tables = calibrated_ts.dump_tables()
    times = tables.nodes.time
    times[0] = 0.5
    tables.nodes.time = times
    tables.sort()
    ts = tables.tree_sequence()
    for sets in ({"a": [0, 1], "b": [1, 2]}, {"a": [0, 0, 1]}):
        with pytest.raises(ValueError, match="Sample"):
            CoalescenceRatePlot(ts=ts, sample_sets=sets)


def test_an_ampersand_in_a_name_is_fine_when_the_labels_differ(calibrated_ts):
    plot = CoalescenceRatePlot(
        ts=calibrated_ts, sample_sets=SETS, names={"a": "A & B", "b": "C"}
    )
    plot.comparisons.value = [("a", "b")]
    assert plot.data().columns.tolist() == ["A & B", "C", "A & B & C"]


def test_duplicate_names_are_refused_without_a_pair_too(calibrated_ts):
    with pytest.raises(ValueError, match="different names"):
        CoalescenceRatePlot(
            ts=calibrated_ts,
            sample_sets=SETS,
            names={"a": "X", "b": "X"},
            statistic="relative cross",
        )


def test_a_chosen_pair_adds_the_rate_between_the_sets(plot):
    plot.comparisons.value = [("a", "b")]
    data = plot.data()
    assert data.columns.tolist() == ["Alpha", "Beta", "Alpha & Beta"]
    # Pairs between the sets only coalesce at the root: no rate before it.
    assert np.isnan(data["Alpha & Beta"].iloc[0])


def test_the_options_of_the_pairs_are_named_by_the_sets(plot):
    assert list(plot.comparisons.options) == ["Alpha & Beta"]
    plot.names = {"a": "Gamma", "b": "Beta"}
    assert list(plot.comparisons.options) == ["Gamma & Beta"]


def test_the_curves_are_steps_on_log_time(plot):
    assert isinstance(plot.curves, WindowedCurves)
    assert plot.curves.steps is True
    assert plot.curves.logx is True
    assert plot.curves.logy is True
    assert plot.curves.xlabel == "Time (generations)"


def test_population_size_is_the_inverse_of_the_rate(plot):
    rates = plot.data()
    plot.statistic = "population size"
    size = plot.data()
    assert size["Alpha"].iloc[0] == pytest.approx(1 / rates["Alpha"].iloc[0])
    assert plot.curves.ylabel == "Population size (1 / rate)"
    assert plot.curves.data.equals(size)


def test_the_relative_cross_rate_is_zero_before_the_sets_meet(plot):
    plot.comparisons.value = [("a", "b")]
    plot.statistic = "relative cross"
    data = plot.data()
    assert data.columns.tolist() == ["Alpha & Beta"]
    assert data["Alpha & Beta"].iloc[0] == 0.0
    assert plot.curves.logy is False
    assert plot.curves.ylabel == "Relative cross-coalescence rate"


def test_the_relative_cross_rate_needs_a_pair(plot):
    plot.statistic = "relative cross"
    assert plot.curves is None
    assert texts_of(plot) == [NO_PAIRS_TEXT]
    plot.comparisons.value = [("a", "b")]
    assert plot.curves is not None


def test_the_data_follow_the_function_of_the_compute_layer(
    calibrated_ts, plot
):
    expected = pair_coalescence_rate(
        calibrated_ts, SETS, breaks=[0, 1, 3, math.inf]
    )
    data = plot.data()
    for column, pair in zip(data.columns, expected.columns, strict=True):
        values = expected[pair][expected.index > 0]
        finite = values.where(np.isfinite(values) & (values > 0))
        assert data[column].tolist() == pytest.approx(
            finite.tolist(), nan_ok=True
        )


def test_an_uncalibrated_tree_sequence_shows_a_message():
    tables = tskit.Tree.generate_balanced(8).tree_sequence.dump_tables()
    tables.time_units = tskit.TIME_UNITS_UNCALIBRATED
    plot = CoalescenceRatePlot(ts=tables.tree_sequence(), sample_sets=SETS)
    assert plot.curves is None
    assert texts_of(plot) == [UNCALIBRATED_TEXT]
    with pytest.raises(ValueError, match="calibrated"):
        plot.data()


def test_without_input_the_plot_shows_a_message(calibrated_ts):
    assert texts_of(CoalescenceRatePlot()) == [NO_PLOT_TEXT]
    plot = CoalescenceRatePlot(ts=calibrated_ts)
    assert texts_of(plot) == [NO_PLOT_TEXT]
    plot.sample_sets = {"a": []}
    assert texts_of(plot) == [NO_PLOT_TEXT]
    with pytest.raises(ValueError, match="Give a tree sequence"):
        plot.data()


def test_a_tree_sequence_that_is_too_young_shows_a_message():
    tables = tskit.Tree.generate_balanced(2).tree_sequence.dump_tables()
    tables.time_units = "generations"
    plot = CoalescenceRatePlot(
        ts=tables.tree_sequence(), sample_sets={"a": [0], "b": [1]}
    )
    assert plot.curves is None
    assert texts_of(plot) == [NO_BINS_TEXT]


def test_two_sample_sets_with_the_same_name_are_refused(calibrated_ts):
    with pytest.raises(ValueError, match="different names"):
        CoalescenceRatePlot(
            ts=calibrated_ts, sample_sets=SETS, names={"a": "X", "b": "X"}
        )


def test_overlapping_sample_sets_are_refused(calibrated_ts):
    with pytest.raises(ValueError, match="must not overlap"):
        CoalescenceRatePlot(
            ts=calibrated_ts, sample_sets={"a": [0, 1], "b": [1, 2]}
        )


def test_the_options_reach_the_curves(plot):
    plot.param.update(
        height=250,
        title="Rates",
        legend_position="top",
        colors={"Beta": "red"},
    )
    assert plot.curves.height == 250
    assert plot.curves.title == "Rates"
    assert plot.curves.legend_position == "top"
    assert plot.curves.colors["Beta"] == "red"


def test_the_number_of_bins_changes_the_rows(plot):
    before = plot.curves.data
    plot.num_bins = 4
    assert len(plot.curves.data) == len(plot.data())
    assert not plot.curves.data.index.equals(before.index)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("statistic", "population size"),
        ("num_bins", 3),
        ("height", 250),
        ("title", "Rates"),
        ("legend_position", "left"),
    ],
)
def test_a_change_of_an_option_redraws_once(plot, name, value):
    builds = count_builds(plot)
    setattr(plot, name, value)
    assert len(builds) == 1


def test_param_update_redraws_once(plot):
    builds = count_builds(plot)
    plot.param.update(statistic="population size", num_bins=5, height=250)
    assert len(builds) == 1


def test_a_change_of_the_pairs_redraws_once(plot):
    builds = count_builds(plot)
    plot.comparisons.value = [("a", "b")]
    assert len(builds) == 1


def test_a_pair_of_a_set_that_is_taken_away_is_dropped(plot):
    plot.comparisons.value = [("a", "b")]
    plot.sample_sets = {"a": SETS["a"]}
    assert plot.comparisons.value == []
    assert plot.data().columns.tolist() == ["Alpha"]
    plot.sample_sets = SETS
    assert plot.comparisons.value == []


def test_a_pair_set_in_code_in_the_other_order_is_found(plot):
    plot.comparisons.value = [("b", "a")]
    assert plot.data().columns.tolist() == ["Alpha", "Beta", "Alpha & Beta"]


def test_the_widgets_of_the_controls_drive_the_plot(plot):
    controls = plot.controls
    widgets = {w.name: w for w in controls.select(pn.widgets.Widget)}
    assert set(widgets) >= {"Statistic", "Time bins", "Comparisons"}
    before = plot.curves.data
    widgets["Time bins"].value = 4
    assert plot.num_bins == 4
    assert not plot.curves.data.index.equals(before.index)
    widgets["Statistic"].value = "population size"
    assert plot.statistic == "population size"
    widgets["Comparisons"].value = [("a", "b")]
    assert plot.curves.data.columns.tolist()[-1] == "Alpha & Beta"


NEW_COLORS = {"Alpha": "#00ff00", "Beta": "#ffff00"}


def colors_of_sets(plot):
    """Return the colours of the curves of the sample sets."""
    return {name: plot.curves.colors[name] for name in NEW_COLORS}


def test_new_colours_restyle_the_curves_without_computing(plot, monkeypatch):
    old_curves, old_data = plot.curves, plot.curves.data
    builds = count_builds(plot)
    computed = []
    original = plot._rates
    monkeypatch.setattr(
        plot, "_rates", lambda: computed.append(1) or original()
    )
    plot.colors = NEW_COLORS
    assert builds == []
    assert computed == []
    assert plot.curves is old_curves
    assert plot.curves.data is old_data
    assert colors_of_sets(plot) == NEW_COLORS


def test_the_colour_of_a_pair_is_not_taken_from_colors(plot):
    plot.colors = {**NEW_COLORS, "Alpha & Beta": "#123456"}
    assert colors_of_sets(plot) == NEW_COLORS
    assert plot.curves.colors["Alpha & Beta"] != "#123456"


def test_every_curve_has_its_own_colour(calibrated_ts):
    sets = {i: [2 * i, 2 * i + 1] for i in range(4)}
    plot = CoalescenceRatePlot(
        ts=calibrated_ts,
        sample_sets=sets,
        names={i: f"s{i}" for i in sets},
        num_bins=3,
    )
    plot.comparisons.value = list(plot.comparisons.options.values())
    colors = [plot.curves.colors[name] for name in plot.curves.data.columns]
    assert len(colors) == 4 + 6
    assert len(set(colors)) == len(colors)


def test_many_pairs_have_different_colours(calibrated_ts):
    sets = {i: [i] for i in range(8)}  # 28 pairs, more than ten colours
    plot = CoalescenceRatePlot(
        ts=calibrated_ts,
        sample_sets=sets,
        names={i: f"s{i}" for i in sets},
        num_bins=3,
    )
    pairs = (
        [c for c in plot.curves.colors if " & " in c] if plot.curves else []
    )
    plot.comparisons.value = list(plot.comparisons.options.values())
    pairs = [c for c in plot.curves.colors if " & " in c]
    assert len(pairs) == 28
    assert len({plot.curves.colors[c] for c in pairs}) == 28


def test_a_pair_keeps_its_colour_when_other_pairs_are_chosen(calibrated_ts):
    sets = {i: [2 * i, 2 * i + 1] for i in range(3)}
    plot = CoalescenceRatePlot(
        ts=calibrated_ts,
        sample_sets=sets,
        names={i: f"s{i}" for i in sets},
        num_bins=3,
    )
    plot.comparisons.value = [(1, 2)]
    before = plot.curves.colors["s1 & s2"]
    plot.comparisons.value = [(0, 1), (1, 2)]
    assert plot.curves.colors["s1 & s2"] == before


def test_a_clashing_label_gets_the_colour_of_its_set(calibrated_ts):
    plot = CoalescenceRatePlot(
        ts=calibrated_ts,
        sample_sets={0: [0, 1], 1: [2, 3], 2: [4, 5]},
        names={0: "A", 1: "B", 2: "A & B"},
        num_bins=3,
    )
    plot.comparisons.value = [(0, 1)]
    plot.colors = {"A": "#111111", "B": "#222222", "A & B": "#333333"}
    assert plot.curves.colors["A & B (2)"] == "#333333"
    assert plot.curves.colors["A"] == "#111111"


def test_colours_and_another_change_redraw_once(plot):
    builds = count_builds(plot)
    plot.param.update(colors=NEW_COLORS, num_bins=3)
    assert len(builds) == 1
    assert colors_of_sets(plot) == NEW_COLORS


def test_colours_given_while_a_message_is_shown_are_used_later(calibrated_ts):
    plot = CoalescenceRatePlot(sample_sets=SETS, names=NAMES, num_bins=2)
    assert plot.curves is None
    plot.colors = NEW_COLORS  # nothing is drawn: nothing to restyle
    assert plot.curves is None
    plot.ts = calibrated_ts
    assert colors_of_sets(plot) == NEW_COLORS


def test_new_colours_with_two_sets_of_one_name_are_refused(plot):
    with pytest.raises(ValueError, match="Same"):
        plot.names = {"a": "Same", "b": "Same"}
    # The old drawing is still there, but it is not given the colours.
    with pytest.raises(ValueError, match="Same"):
        plot.colors = NEW_COLORS
