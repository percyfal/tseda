"""A sample set without nodes is left out of the statistics plots."""

import pytest

import tseda.plots.balance as balance_module
from tseda.plots import (
    BalancePlot,
    DensityPlot,
    MultiwayStatsPlot,
    OnewayStatsPlot,
)
from tseda.widgets.boxplot import DEFAULT_COLORS

A, B, C = [0, 1, 2, 3], [4, 5, 6, 7], [2, 3]
WITH_EMPTY = {"a": A, "empty": [], "b": B}
WITHOUT = {"a": A, "b": B}
ONEWAY = pytest.mark.parametrize("kind", [OnewayStatsPlot, BalancePlot])


def make(kind, ts, sample_sets, **options):
    if kind is DensityPlot:
        options["window_sizes"] = [50]
    else:
        options["window_size"] = 50
    return kind(ts=ts, sample_sets=sample_sets, **options)


def curve_names(plot):
    return [layer.label for layer in plot.curves.curves() if layer.label]


@ONEWAY
def test_a_set_without_nodes_is_left_out(kind, small_ts):
    plot = make(kind, small_ts, WITH_EMPTY)
    assert plot.data().columns.tolist() == ["a", "b"]
    assert plot.data().equals(make(kind, small_ts, WITHOUT).data())
    assert curve_names(plot) == ["a", "b"]


@ONEWAY
def test_only_sets_without_nodes_show_the_message(kind, small_ts):
    plot = make(kind, small_ts, {"empty": []})
    assert plot.curves is None
    assert "Give a sample set" in plot.__panel__()[0].object
    with pytest.raises(ValueError, match="sample set are needed"):
        plot.data()


@ONEWAY
def test_a_set_that_gets_nodes_is_drawn(kind, small_ts):
    plot = make(kind, small_ts, WITH_EMPTY)
    plot.sample_sets = {"a": A, "empty": C, "b": B}
    assert curve_names(plot) == ["a", "empty", "b"]


@ONEWAY
def test_a_set_keeps_its_colour_when_another_has_no_nodes(kind, small_ts):
    everyone = make(kind, small_ts, {"a": A, "b": B, "c": C})
    plot = make(kind, small_ts, {"a": A, "b": [], "c": C})
    want = everyone._label_colors()
    assert plot._label_colors() == {"a": want["a"], "c": want["c"]}
    assert want["c"] == DEFAULT_COLORS[2]
    # The widgets are given the colours of the sets that are drawn.
    assert plot.curves.colors == plot._label_colors()
    plot.colors = {"a": "#00ff00"}
    assert plot.curves.colors == {"a": "#00ff00", "c": want["c"]}
    assert plot.boxes.colors == plot.curves.colors


@ONEWAY
def test_a_set_without_nodes_does_not_take_the_name_of_another(kind, small_ts):
    plot = make(kind, small_ts, {"a": A, "b": []}, names={"a": "X", "b": "X"})
    assert plot.data().columns.tolist() == ["X"]
    with pytest.raises(ValueError, match="X"):
        make(kind, small_ts, WITHOUT, names={"a": "X", "b": "X"})


@ONEWAY
def test_a_set_without_nodes_can_be_excluded_or_not(kind, small_ts):
    plot = make(kind, small_ts, WITH_EMPTY, excluded=["empty", "b"])
    assert curve_names(plot) == ["a"]
    plot.excluded = ["a", "b"]
    assert "excluded" in plot.__panel__()[0].object


EXCLUDING = pytest.mark.parametrize(
    "kind", [OnewayStatsPlot, BalancePlot, DensityPlot]
)


@EXCLUDING
def test_the_chooser_offers_only_sets_with_nodes(kind, small_ts):
    plot = make(kind, small_ts, WITH_EMPTY)
    assert dict(plot.exclude.options) == {"a": "a", "b": "b"}


@EXCLUDING
def test_a_set_can_be_excluded_when_an_empty_set_has_its_name(kind, small_ts):
    plot = make(kind, small_ts, {"a": A, "b": []}, names={"a": "X", "b": "X"})
    assert dict(plot.exclude.options) == {"X": "a"}
    plot.exclude.value = ["a"]
    assert plot.excluded == ["a"]


@EXCLUDING
def test_an_excluded_empty_set_stays_excluded(kind, small_ts):
    plot = make(kind, small_ts, {"a": A, "b": B, "c": []}, excluded=["c"])
    assert plot.exclude.value == []  # "c" is not offered
    plot.exclude.value = ["a"]
    assert sorted(plot.excluded) == ["a", "c"]
    plot.exclude.value = []
    assert plot.excluded == ["c"]
    # The set gets nodes: it is offered, and it is still excluded.
    plot.sample_sets = {"a": A, "b": B, "c": C}
    assert plot.exclude.value == ["c"]
    assert "c" not in plot.shown_sample_sets()


def test_the_trees_are_computed_for_the_sets_with_nodes(small_ts, monkeypatch):
    seen = []
    original = balance_module.balance_tables

    def recording(ts, sample_sets):
        seen.append(list(sample_sets))
        return original(ts, sample_sets)

    monkeypatch.setattr(balance_module, "balance_tables", recording)
    make(BalancePlot, small_ts, WITH_EMPTY)
    assert seen == [["a", "b"]]


# The multiway plot.


def multiway(ts, sample_sets, **options):
    return MultiwayStatsPlot(
        ts=ts, sample_sets=sample_sets, window_size=50, **options
    )


def test_the_pairs_of_a_set_without_nodes_are_not_offered(small_ts):
    plot = multiway(small_ts, WITH_EMPTY)
    assert list(plot.comparisons.options) == ["a & b"]


def test_a_chosen_pair_with_a_set_without_nodes_is_not_drawn(small_ts):
    plot = multiway(small_ts, {"a": A, "b": B, "c": C})
    plot.comparisons.value = [("a", "b"), ("a", "c")]
    plot.sample_sets = {"a": A, "b": B, "c": []}
    assert plot.pairs() == [("a", "b")]
    assert plot.data().columns.tolist() == ["a-b"]


def test_a_chosen_pair_comes_back_when_its_set_gets_nodes(small_ts):
    plot = multiway(small_ts, {"a": A, "b": B, "c": C})
    plot.comparisons.value = [("a", "b"), ("a", "c")]
    plot.sample_sets = {"a": A, "b": B, "c": []}
    plot.sample_sets = {"a": A, "b": B, "c": C}
    assert plot.data().columns.tolist() == ["a-b", "a-c"]


def test_a_chosen_pair_of_empty_sets_only_shows_the_message(small_ts):
    plot = multiway(small_ts, {"a": A, "b": B})
    plot.comparisons.value = [("a", "b")]
    plot.sample_sets = {"a": A, "b": []}
    assert "at least two" in plot.__panel__()[0].object


def test_one_set_with_nodes_is_too_few_for_the_multiway_plot(small_ts):
    plot = multiway(small_ts, {"a": A, "b": [], "c": []})
    assert "at least two" in plot.__panel__()[0].object
