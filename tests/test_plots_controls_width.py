"""Tests for the largest width of the controls of the plots."""

import pandas as pd
import panel as pn
import pytest

from tseda.plots import (
    DensityPlot,
    GNNBarPlot,
    GNNHaplotypePlot,
    MapPlot,
    MultiwayStatsPlot,
    OnewayStatsPlot,
    PCAPlot,
    TreePlot,
)

SETS = {"b": [4, 5, 6, 7], "a": [0, 1, 2, 3]}


def locations():
    return pd.DataFrame(
        {"longitude": [10.0, 11.0], "latitude": [50.0, 51.0]}, index=[7, 8]
    )


MAKERS = {
    "density": lambda ts: DensityPlot(ts=ts, sample_sets=SETS),
    "gnn_bar": lambda ts: GNNBarPlot(ts=ts, sample_sets=SETS),
    "gnn_haplotype": lambda ts: GNNHaplotypePlot(ts=ts, sample_sets=SETS),
    "map": lambda ts: MapPlot(locations=locations()),
    "multiway": lambda ts: MultiwayStatsPlot(ts=ts, sample_sets=SETS),
    "oneway": lambda ts: OnewayStatsPlot(ts=ts, sample_sets=SETS),
    "pca": lambda ts: PCAPlot(ts=ts, sample_sets=SETS),
    "trees": lambda ts: TreePlot(ts=ts),
}


@pytest.fixture(params=sorted(MAKERS))
def plot(request, small_ts):
    return MAKERS[request.param](small_ts)


def test_the_controls_have_a_largest_width_of_320_pixels(plot):
    assert plot.controls_max_width == 320
    assert plot.controls.max_width == 320


def test_the_largest_width_can_be_set_when_the_plot_is_made(small_ts):
    plot = DensityPlot(ts=small_ts, sample_sets=SETS, controls_max_width=240)
    assert plot.controls.max_width == 240


def test_the_largest_width_follows_a_change(plot):
    plot.controls_max_width = 200
    assert plot.controls.max_width == 200


def test_the_largest_width_can_be_removed(plot):
    plot.controls_max_width = None
    assert plot.controls.max_width is None


def test_a_width_too_small_for_the_widgets_is_refused(small_ts):
    with pytest.raises(ValueError, match="at least 100"):
        DensityPlot(ts=small_ts, sample_sets=SETS, controls_max_width=50)


def test_the_widgets_shrink_with_the_controls(plot):
    # A widget keeps a fixed width of 300 pixels unless it stretches, so
    # with a smaller cap it would stick out of the controls.
    if isinstance(plot, TreePlot):
        pytest.skip("the cards of the tree plot size their own widgets")
    widgets = list(plot.controls.select(pn.widgets.Widget))
    assert widgets
    for widget in widgets:
        assert widget.sizing_mode == "stretch_width", widget.name
        assert widget.width is None, widget.name
