"""Tests that every plot keeps the contract of the base class."""

import inspect

import param
import pytest

import tseda.plots as plots
from tseda.plots._base import BasePlot, SampleSetsPlot, TreeSequencePlot
from tseda.widgets import HasHeight, HasLegendPosition, HasTitle

BASES = [BasePlot, TreeSequencePlot, SampleSetsPlot]
PLOTS = [
    getattr(plots, name)
    for name in plots.__all__
    if getattr(plots, name) not in BASES
]


def test_the_base_classes_are_exported_for_plots_of_your_own():
    for kind in BASES:
        assert getattr(plots, kind.__name__) is kind
        assert kind.__name__ in plots.__all__


@pytest.mark.parametrize("kind", PLOTS, ids=lambda kind: kind.__name__)
def test_a_plot_is_a_base_plot_with_controls_and_a_view(kind):
    assert issubclass(kind, BasePlot)
    assert isinstance(inspect.getattr_static(kind, "controls"), property)
    assert "__panel__" in dir(kind)


def test_a_plot_without_options_has_empty_controls(small_ts):
    plot = plots.FstPlot(ts=small_ts, sample_sets={"a": [0, 1], "b": [2, 3]})
    assert len(plot.controls) == 0


@pytest.mark.parametrize("kind", PLOTS, ids=lambda kind: kind.__name__)
def test_what_a_plot_watches_are_its_parameters(kind):
    assert len(set(kind._watched)) == len(kind._watched)
    assert set(kind._watched) <= set(kind.param)


# The matrix plots change the heatmap in place instead of redrawing.
_WATCHED_BY_OTHER_MEANS = {
    "GNNClusterPlot": {"height", "title"},
    "FstPlot": {"height", "title"},
}


@pytest.mark.parametrize("kind", PLOTS, ids=lambda kind: kind.__name__)
def test_a_plot_watches_the_options_it_has(kind):
    options = {
        HasHeight: "height",
        HasTitle: "title",
        HasLegendPosition: "legend_position",
    }
    mine = {name for mixin, name in options.items() if issubclass(kind, mixin)}
    mine -= _WATCHED_BY_OTHER_MEANS.get(kind.__name__, set())
    assert mine <= set(kind._watched)


def test_a_plot_watches_what_its_base_classes_watch():
    assert set(TreeSequencePlot._watched) == {"ts"}
    assert set(SampleSetsPlot._watched) == {"ts", "sample_sets", "names"}
    for kind in (plots.PCAPlot, plots.GNNBarPlot, plots.OnewayStatsPlot):
        assert {"ts", "sample_sets", "names"} <= set(kind._watched)
    assert "excluded" in plots.OnewayStatsPlot._watched
    assert "excluded" in plots.DensityPlot._watched
    assert "ts" in plots.TreePlot._watched


def test_the_map_has_no_tree_sequence():
    assert issubclass(plots.MapPlot, BasePlot)
    assert not issubclass(plots.MapPlot, TreeSequencePlot)
    assert "ts" not in plots.MapPlot._watched


def test_a_subclass_adds_to_what_it_inherits():
    class Mine(SampleSetsPlot):
        _watched = ("size",)
        size = param.Integer(default=1)

        def _build(self):
            return []

    assert Mine._watched == ("ts", "sample_sets", "names", "size")
    assert SampleSetsPlot._watched == ("ts", "sample_sets", "names")


def test_a_subclass_redraws_when_an_inherited_name_changes():
    class Mine(SampleSetsPlot):
        _watched = ("size",)
        size = param.Integer(default=1)
        drawn = 0

        def _build(self):
            Mine.drawn += 1
            return []

    plot = Mine()
    first = Mine.drawn
    plot.size = 2
    plot.sample_sets = {"a": [0]}
    assert Mine.drawn == first + 2


def test_the_base_class_asks_a_subclass_for_what_it_must_provide():
    class Bare(BasePlot):
        pass

    with pytest.raises(NotImplementedError):
        Bare()
