"""Tests for the size options of the plots: height, widths, no panel."""

import holoviews as hv
import pandas as pd
import panel as pn
import pytest

from tseda.plots import (
    DensityPlot,
    GNNBarPlot,
    GNNClusterPlot,
    GNNHaplotypePlot,
    MapPlot,
    MultiwayStatsPlot,
    OnewayStatsPlot,
    PCAPlot,
)
from tseda.plots.stats import PANE_MARGIN, curves_and_boxplots

SETS = {"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]}
GENES = pd.DataFrame({"start": [10, 30], "end": [20, 40]})
DATA = pd.DataFrame({"a": [1.0, 2.0], "b": [2.0, 1.0]}, index=[0, 50])
COLORS = {"a": "red", "b": "blue"}


def curves_of(row):
    """Return the plotted values of each curve of the first pane of `row`."""
    figure = hv.render(row[0].object)
    return [list(r.data_source.data["statistic"]) for r in figure.renderers]


def locations():
    return pd.DataFrame(
        {"longitude": [10.0, 11.0], "latitude": [50.0, 51.0]}, index=[7, 8]
    )


def test_the_panel_beside_the_curves_has_the_width_asked_for():
    row = curves_and_boxplots(DATA, COLORS, "y", distribution_width=180)
    assert hv.render(row[1].object).width == 180


def test_the_curves_and_the_panel_have_the_height_asked_for():
    row = curves_and_boxplots(DATA, COLORS, "y", height=250)
    assert hv.render(row[1].object).height == 250
    assert hv.render(row[0].object).height == 250


def test_the_track_follows_the_width_of_the_panel():
    drawn = curves_and_boxplots(
        DATA,
        COLORS,
        "y",
        annotations=GENES,
        length=100,
        distribution_width=180,
    )
    assert drawn[0][2].width == 180 + 3 * PANE_MARGIN


def test_no_panel_leaves_the_curves_alone():
    row = curves_and_boxplots(DATA, COLORS, "y", distribution="none")
    assert isinstance(row, pn.Row)
    assert len(row) == 1
    assert curves_of(row) == [[1.0, 2.0], [2.0, 1.0]]


def test_no_panel_gives_the_track_the_width_of_the_curves():
    drawn = curves_and_boxplots(
        DATA, COLORS, "y", annotations=GENES, length=100, distribution="none"
    )
    assert len(drawn[1]) == 1
    assert curves_of(drawn[1]) == [[1.0, 2.0], [2.0, 1.0]]
    track = drawn[0][1].object
    assert list(track.renderers[0].data_source.data["start"]) == [10, 30]
    assert list(track.renderers[0].data_source.data["end"]) == [20, 40]
    curves = hv.render(drawn[1][0].object)
    assert curves.x_range is track.x_range
    assert drawn[0][0].width == PANE_MARGIN
    assert drawn[0][2].width == PANE_MARGIN
    # A Panel object is drawn once; one spacer on both sides shifts the track.
    assert drawn[0][0] is not drawn[0][2]


@pytest.mark.parametrize("kind", [OnewayStatsPlot, MultiwayStatsPlot])
def test_the_statistics_plots_pass_their_sizes_on(kind, small_ts):
    plot = kind(
        ts=small_ts,
        sample_sets=SETS,
        window_size=10,
        height=260,
        distribution_width=200,
    )
    if kind is MultiwayStatsPlot:
        plot.comparisons.value = [("a", "b")]
    row = plot.__panel__()[0]
    assert hv.render(row[0].object).height == 260
    assert hv.render(row[1].object).width == 200


@pytest.mark.parametrize("kind", [OnewayStatsPlot, MultiwayStatsPlot])
def test_the_statistics_plots_redraw_when_a_size_or_the_panel_changes(
    kind, small_ts
):
    plot = kind(ts=small_ts, sample_sets=SETS, window_size=10)
    if kind is MultiwayStatsPlot:
        plot.comparisons.value = [("a", "b")]
    plot.height = 220
    assert hv.render(plot.__panel__()[0][0].object).height == 220
    plot.distribution = "none"
    row = plot.__panel__()[0]
    assert len(row) == 1
    assert len(curves_of(row)) > 0
    plot.distribution = "box"
    plot.distribution_width = 150
    assert hv.render(plot.__panel__()[0][1].object).width == 150


def test_the_distribution_can_be_chosen_in_the_controls():
    assert "none" in OnewayStatsPlot.param.distribution.objects


def test_the_pca_plot_has_the_height_asked_for(small_ts):
    plot = PCAPlot(ts=small_ts, sample_sets=SETS, height=250)
    assert plot.scatter.height == 250
    plot.height = 300
    assert plot.scatter.height == 300


def test_the_bars_have_the_height_asked_for(small_ts):
    plot = GNNBarPlot(ts=small_ts, sample_sets=SETS, height=250)
    assert plot.bars.height == 250
    plot.height = 300
    assert plot.bars.height == 300


def test_the_haplotype_plots_have_the_height_asked_for(small_ts):
    plot = GNNHaplotypePlot(
        ts=small_ts, sample_sets=SETS, nodes=[0, 4], height=200
    )
    assert [area.height for area in plot.areas] == [200, 200]
    plot.height = 220
    assert [area.height for area in plot.areas] == [220, 220]


def test_the_map_has_the_height_asked_for():
    plot = MapPlot(locations=locations(), height=300)
    assert plot.view.height == 300
    plot.height = 350
    assert plot.view.height == 350


def test_the_heatmap_has_the_height_asked_for(small_ts):
    plot = GNNClusterPlot(ts=small_ts, sample_sets=SETS, height=200)
    assert plot.heatmap.height == 200
    plot.height = 240
    assert plot.heatmap.height == 240


def test_a_new_height_does_not_compute_the_matrix_again(small_ts):
    plot = GNNClusterPlot(ts=small_ts, sample_sets=SETS)
    heatmap = plot.heatmap
    computed = []
    plot.data = lambda: computed.append(1)
    plot.height = 240
    assert plot.heatmap is heatmap
    assert heatmap.height == 240
    assert computed == []


def test_a_new_height_is_kept_when_there_is_no_heatmap(small_ts):
    plot = GNNClusterPlot(ts=small_ts, sample_sets={"a": [0, 1]})
    assert plot.heatmap is None
    plot.height = 240
    plot.sample_sets = SETS
    assert plot.heatmap.height == 240


def test_the_panels_of_the_density_grid_have_the_size_asked_for(small_ts):
    plot = DensityPlot(
        ts=small_ts,
        sample_sets=SETS,
        window_sizes=[10],
        panel_width=250,
        panel_height=150,
    )
    assert (plot.grid.width, plot.grid.height) == (250, 150)
    plot.panel_height = 170
    assert plot.grid.height == 170
