"""Tests that every plot keeps the contract of the base class."""

import inspect

import param
import pytest

import tseda.plots as plots
from tseda.plots._base import (
    BasePlot,
    RecolorsInPlace,
    SampleSetsPlot,
    TreeSequencePlot,
)
from tseda.widgets import (
    HasBorders,
    HasColorbarPosition,
    HasHeight,
    HasLegendPosition,
    HasTitle,
    HasXRange,
)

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
    class Bare(SampleSetsPlot):
        def _build(self):
            return []

    plot = Bare(ts=small_ts, sample_sets={"a": [0, 1], "b": [2, 3]})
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
        HasXRange: "x_range",
        HasBorders: "border_left",
        HasColorbarPosition: "colorbar_position",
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


class Dots(RecolorsInPlace, SampleSetsPlot):
    """A plot that keeps the colours it was given, and counts drawings."""

    _watched = ("colors", "size")
    colors = param.Dict(default={})
    size = param.Integer(default=1)
    drawn = 0
    given = None
    refuse = False

    def _build(self):
        if self.refuse:
            raise ValueError("refused")
        self.drawn += 1
        self.given = self.colors
        return []

    def _recolor(self):
        if self.given is None:
            return False
        self.given = self.colors
        return True


def test_new_colours_alone_are_given_to_the_drawing_not_drawn():
    plot = Dots()
    plot.colors = {"a": "red"}
    assert plot.drawn == 1  # the first drawing only
    assert plot.given == {"a": "red"}


def test_colours_with_another_change_redraw_once():
    plot = Dots()
    plot.param.update(colors={"a": "red"}, size=2)
    assert plot.drawn == 2
    plot.size = 3
    assert plot.drawn == 3


def test_a_plot_with_nothing_to_restyle_redraws_for_new_colours():
    plot = Dots()
    plot.given = None  # a message is shown, say
    plot.colors = {"a": "red"}
    assert plot.drawn == 2


def test_new_colours_are_not_given_to_a_drawing_that_failed():
    plot = Dots()
    plot.refuse = True
    with pytest.raises(ValueError, match="refused"):
        plot.size = 2
    with pytest.raises(ValueError, match="refused"):
        plot.colors = {"a": "red"}  # retried, not restyled
    plot.refuse = False
    plot.size = 3
    plot.colors = {"a": "blue"}  # a drawing is current: restyled
    assert plot.drawn == 2
    assert plot.given == {"a": "blue"}


def test_a_plot_must_say_how_it_is_given_new_colours():
    class Bare(RecolorsInPlace, SampleSetsPlot):
        _watched = ("colors",)
        colors = param.Dict(default={})

        def _build(self):
            return []

    plot = Bare()
    with pytest.raises(NotImplementedError):
        plot.colors = {"a": "red"}
