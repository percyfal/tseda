"""Tests for the legend position and title options of the plots."""

import holoviews as hv
import pandas as pd
import pytest
from bokeh.models import Legend

from tseda.plots import (
    GNNBarPlot,
    GNNClusterPlot,
    GNNHaplotypePlot,
    MultiwayStatsPlot,
    OnewayStatsPlot,
    PCAPlot,
)
from tseda.plots.stats import curves_and_boxplots
from tseda.widgets import (
    LEGEND_POSITIONS,
    Heatmap,
    Scatter,
    StackedArea,
    StackedBar,
    WindowedCurves,
)

SETS = {"a": [0, 1, 2, 3], "b": [4, 5], "c": [6, 7]}
DATA = pd.DataFrame({"a": [1.0, 2.0], "b": [2.0, 1.0]}, index=[0, 50])
COLORS = {"a": "red", "b": "blue"}
WINDOWS = pd.MultiIndex.from_tuples([(0, 10), (10, 20)])
SHARES = pd.DataFrame({"x": [0.2, 0.9], "y": [0.8, 0.1]}, index=WINDOWS)
BARS = pd.DataFrame(
    {"x": [0.2, 0.9], "y": [0.8, 0.1]},
    index=pd.MultiIndex.from_tuples([("A", "s1"), ("B", "s2")]),
)


def side_of_legend(figure) -> str:
    """Return the side of a Bokeh figure that has the legend.

    "inside" is answered only for a legend in the plot area, at the top
    right. "none" is answered when the figure has no legend, or only hidden
    or empty ones (HoloViews leaves an empty legend when it hides it).
    """
    sides = ("left", "right", "above", "below")
    legends = {
        side: [m for m in getattr(figure, side) if isinstance(m, Legend)]
        for side in (*sides, "center")
    }
    shown = {
        side: [m for m in found if m.visible and m.items]
        for side, found in legends.items()
    }
    for side in sides:
        if shown[side]:
            return side
    if not shown["center"]:
        return "none"
    assert len(shown["center"]) == 1
    assert shown["center"][0].location == "top_right"
    return "inside"


def curves_figure(row):
    return hv.render(row[0].object)


def scatter_figure(scatter):
    return hv.render(scatter.scatter())


SIDES = {
    "right": "right",
    "left": "left",
    "top": "above",
    "bottom": "below",
    "inside": "inside",
    "none": "none",
}


@pytest.mark.parametrize("position", LEGEND_POSITIONS)
def test_the_stacked_widgets_place_the_legend(position):
    area = StackedArea(data=SHARES, legend_position=position)
    bars = StackedBar(data=BARS, legend_position=position)
    assert side_of_legend(area.figure()) == SIDES[position]
    assert side_of_legend(bars.figure()) == SIDES[position]


def test_the_legend_of_the_stacked_widgets_is_on_the_right_by_default():
    assert side_of_legend(StackedArea(data=SHARES).figure()) == "right"
    assert side_of_legend(StackedBar(data=BARS).figure()) == "right"


def test_the_stacked_widgets_redraw_when_the_legend_or_title_changes():
    for widget in (StackedArea(data=SHARES), StackedBar(data=BARS)):
        widget.legend_position = "bottom"
        widget.title = "Shares"
        figure = widget._pane.object
        assert side_of_legend(figure) == "below"
        assert figure.title.text == "Shares"


def test_the_stacked_widgets_have_no_title_by_default():
    assert StackedArea(data=SHARES).figure().title is None
    assert StackedBar(data=BARS).figure().title is None


@pytest.mark.parametrize("position", LEGEND_POSITIONS)
def test_the_scatter_places_the_legend(position):
    data = pd.DataFrame({"x": [0.0, 1.0], "y": [1.0, 0.0], "g": ["a", "b"]})
    scatter = Scatter(data=data, x="x", y="y", group="g")
    scatter.legend_position = position
    figure = hv.render(scatter._pane.object)
    assert side_of_legend(figure) == SIDES[position]


@pytest.mark.parametrize("position", LEGEND_POSITIONS)
def test_the_curves_place_the_legend(position):
    curves = WindowedCurves(data=DATA, legend_position=position)
    assert side_of_legend(hv.render(curves.curves())) == SIDES[position]


@pytest.mark.parametrize("position", LEGEND_POSITIONS)
def test_the_plots_that_pass_the_position_on_can_draw_it(position, small_ts):
    pca = PCAPlot(ts=small_ts, sample_sets=SETS, legend_position=position)
    assert (
        side_of_legend(hv.render(pca.scatter._pane.object)) == SIDES[position]
    )
    stats = OnewayStatsPlot(
        ts=small_ts, sample_sets=SETS, window_size=10, legend_position=position
    )
    figure = curves_figure(stats.__panel__()[0])
    assert side_of_legend(figure) == SIDES[position]


def test_the_heatmap_has_the_title_asked_for():
    heatmap = Heatmap(data=DATA, title="Fst")
    assert hv.render(heatmap.heatmap()).title.text == "Fst"
    heatmap.title = "GNN"
    assert hv.render(heatmap._pane.object).title.text == "GNN"


def test_the_curves_have_the_title_and_legend_position_asked_for():
    curves = WindowedCurves(data=DATA, title="Diversity")
    assert hv.render(curves.curves()).title.text == "Diversity"
    curves.legend_position = "top"
    assert side_of_legend(hv.render(curves._pane.object)) == "above"


def test_the_curves_of_the_statistics_are_below_the_plot_by_default():
    row = curves_and_boxplots(DATA, COLORS, "y")
    assert side_of_legend(curves_figure(row)) == "below"


def test_the_curves_and_boxplots_pass_the_legend_and_title_on():
    row = curves_and_boxplots(
        DATA, COLORS, "y", legend_position="right", title="Diversity"
    )
    figure = curves_figure(row)
    assert side_of_legend(figure) == "right"
    assert figure.title.text == "Diversity"


@pytest.mark.parametrize("kind", [OnewayStatsPlot, MultiwayStatsPlot])
def test_the_statistics_plots_have_the_legend_and_title_asked_for(
    kind, small_ts
):
    plot = kind(
        ts=small_ts,
        sample_sets=SETS,
        window_size=10,
        legend_position="top",
        title="My title",
    )
    if kind is MultiwayStatsPlot:
        plot.comparisons.value = [("a", "b"), ("a", "c")]
    figure = curves_figure(plot.__panel__()[0])
    assert side_of_legend(figure) == "above"
    assert figure.title.text == "My title"
    plot.legend_position = "left"
    plot.title = "Another"
    figure = curves_figure(plot.__panel__()[0])
    assert side_of_legend(figure) == "left"
    assert figure.title.text == "Another"


def test_the_pca_plot_passes_the_legend_and_title_on(small_ts):
    plot = PCAPlot(
        ts=small_ts,
        sample_sets=SETS,
        legend_position="bottom",
        title="PCA of a",
    )
    assert plot.scatter.legend_position == "bottom"
    assert plot.scatter.title == "PCA of a"
    plot.legend_position = "top"
    plot.title = "PCA"
    assert plot.scatter.legend_position == "top"
    assert plot.scatter.title == "PCA"


def test_the_bar_plot_passes_the_legend_and_title_on(small_ts):
    plot = GNNBarPlot(
        ts=small_ts,
        sample_sets=SETS,
        legend_position="bottom",
        title="Bars",
    )
    assert side_of_legend(plot.bars.figure()) == "below"
    assert plot.bars.figure().title.text == "Bars"
    plot.legend_position = "left"
    plot.title = "More bars"
    assert side_of_legend(plot.bars.figure()) == "left"
    assert plot.bars.figure().title.text == "More bars"


def test_the_haplotype_plots_place_the_legend(small_ts):
    plot = GNNHaplotypePlot(
        ts=small_ts,
        sample_sets=SETS,
        nodes=[0, 4],
        legend_position="bottom",
    )
    assert [a.legend_position for a in plot.areas] == ["bottom", "bottom"]
    plot.legend_position = "top"
    assert [a.legend_position for a in plot.areas] == ["top", "top"]


def test_the_defaults_of_the_plots_are_the_old_ones():
    assert PCAPlot.param.legend_position.default == "right"
    assert GNNBarPlot.param.legend_position.default == "right"
    assert GNNHaplotypePlot.param.legend_position.default == "right"
    assert OnewayStatsPlot.param.legend_position.default == "bottom"
    assert PCAPlot.param.title.default == ""


def test_the_heatmap_has_the_title_asked_for_in_the_matrix_plots(small_ts):
    plot = GNNClusterPlot(ts=small_ts, sample_sets=SETS, title="GNN")
    assert plot.heatmap.title == "GNN"


def test_a_new_title_does_not_compute_the_matrix_again(small_ts):
    plot = GNNClusterPlot(ts=small_ts, sample_sets=SETS)
    heatmap = plot.heatmap
    computed = []
    plot.data = lambda: computed.append(1)
    plot.title = "GNN"
    assert plot.heatmap is heatmap
    assert heatmap.title == "GNN"
    assert computed == []


def test_a_hidden_legend_is_not_drawn_beside_the_gene_track():
    row = curves_and_boxplots(DATA, COLORS, "y", legend_position="none")
    assert side_of_legend(curves_figure(row)) == "none"


def test_a_figure_without_a_legend_is_not_taken_for_a_placed_one():
    figure = hv.render(
        WindowedCurves(data=DATA, legend_position="none").curves()
    )
    assert side_of_legend(figure) == "none"
    assert (
        side_of_legend(hv.render(WindowedCurves(data=DATA).curves())) != "none"
    )
