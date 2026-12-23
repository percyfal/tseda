"""Tests for the horizontal layout of the controls of the plots."""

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


def flexboxes(controls):
    return list(controls.select(pn.FlexBox))


def test_the_controls_are_vertical_by_default(plot):
    assert plot.controls_layout == "vertical"
    assert plot.controls_widget_width == 220
    assert not flexboxes(plot.controls)


def test_horizontal_controls_wrap_in_a_row(plot):
    plot.controls_layout = "horizontal"
    boxes = flexboxes(plot.controls)
    assert boxes
    assert boxes[0].flex_wrap == "wrap"


def test_the_layout_can_be_set_when_the_plot_is_made(small_ts):
    plot = DensityPlot(
        ts=small_ts, sample_sets=SETS, controls_layout="horizontal"
    )
    assert flexboxes(plot.controls)


def test_an_unknown_layout_is_refused(small_ts):
    with pytest.raises(ValueError, match="vertical"):
        DensityPlot(ts=small_ts, sample_sets=SETS, controls_layout="diagonal")


def test_horizontal_controls_have_no_largest_width(plot):
    plot.controls_layout = "horizontal"
    assert plot.controls.max_width is None


def test_the_widgets_of_horizontal_controls_have_a_fixed_width(plot):
    if isinstance(plot, TreePlot):
        pytest.skip("the cards of the tree plot size their own widgets")
    plot.controls_layout = "horizontal"
    plot.controls_widget_width = 180
    chooser_widths = {
        id(getattr(plot, name))
        for name in ("exclude", "comparisons")
        if hasattr(plot, name)
    }
    widgets = [
        widget
        for widget in plot.controls.select(pn.widgets.Widget)
        if id(widget) not in chooser_widths
    ]
    assert widgets
    for widget in widgets:
        assert widget.width == 180
        assert widget.sizing_mode is None


def test_the_choosers_have_lines_of_their_own(small_ts):
    plot = OnewayStatsPlot(
        ts=small_ts, sample_sets=SETS, controls_layout="horizontal"
    )
    controls = plot.controls
    row = flexboxes(controls)[0]
    assert plot.exclude not in list(row.select(pn.widgets.Widget))
    assert plot.exclude in list(controls.select(pn.widgets.Widget))
    assert plot.exclude.sizing_mode == "stretch_width"


def test_the_choosers_of_the_multiway_plot_are_pulled_out_too(small_ts):
    plot = MultiwayStatsPlot(
        ts=small_ts, sample_sets=SETS, controls_layout="horizontal"
    )
    row = flexboxes(plot.controls)[0]
    assert plot.comparisons not in list(row.select(pn.widgets.Widget))


def test_the_layout_can_go_back_to_vertical(plot):
    plot.controls_layout = "horizontal"
    plot.controls_layout = "vertical"
    assert not flexboxes(plot.controls)
    assert plot.controls.max_width == plot.controls_max_width


def test_a_width_change_reaches_the_tree_controls_that_are_shown(small_ts):
    # The other plots build their controls when asked; the tree plot keeps
    # them, so a notebook layout or a sidebar holds them.
    plot = TreePlot(ts=small_ts)
    shown = plot.controls
    plot.controls_max_width = 200
    assert shown.max_width == 200
    assert plot.controls is shown


def test_the_widgets_are_made_to_stretch_again_when_vertical(small_ts):
    plot = OnewayStatsPlot(
        ts=small_ts, sample_sets=SETS, controls_layout="horizontal"
    )
    plot.exclude.param.update(sizing_mode=None, width=123)
    plot.controls_layout = "vertical"
    plot.controls  # noqa: B018  (the property builds the controls)
    assert plot.exclude.sizing_mode == "stretch_width"
    assert plot.exclude.width is None
