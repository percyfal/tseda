"""Tests for the panel beside the curves of the statistics plots."""

import holoviews as hv
import pandas as pd
import panel as pn
import pytest

from tseda.plots import MultiwayStatsPlot, OnewayStatsPlot
from tseda.plots.stats import curves_and_boxplots
from tseda.widgets.boxplot import PANEL_WIDTH

SETS = {"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]}


def make(kind, ts, **options):
    plot = kind(ts=ts, sample_sets=SETS, window_size=10, **options)
    if kind is MultiwayStatsPlot:
        plot.comparisons.value = [("a", "b")]
    return plot


def panel_figure(plot):
    """Return the Bokeh figure of the boxplot panel."""
    first = plot.__panel__()[0]
    row = first if isinstance(first, pn.Row) else first[1]
    return hv.render(row[1].object)


def glyphs(figure):
    return [(type(r.glyph).__name__, r.visible) for r in figure.renderers]


@pytest.fixture(params=[OnewayStatsPlot, MultiwayStatsPlot])
def kind(request):
    return request.param


def test_the_default_is_boxes_only(kind, small_ts):
    plot = make(kind, small_ts)
    assert plot.distribution == "box"
    kinds = [name for name, _ in glyphs(panel_figure(plot))]
    assert "Patches" not in kinds
    visible = [n for n, shown in glyphs(panel_figure(plot)) if shown]
    assert "VBar" in visible


def test_violins_alone_show_no_boxes(kind, small_ts):
    plot = make(kind, small_ts, distribution="violin")
    visible = [n for n, shown in glyphs(panel_figure(plot)) if shown]
    assert visible == ["Patches"]


def test_both_shows_violins_and_boxes(kind, small_ts):
    plot = make(kind, small_ts, distribution="both")
    visible = [n for n, shown in glyphs(panel_figure(plot)) if shown]
    assert visible[0] == "Patches"
    assert "VBar" in visible


def test_changing_the_option_redraws(kind, small_ts):
    plot = make(kind, small_ts)
    plot.distribution = "violin"
    visible = [n for n, shown in glyphs(panel_figure(plot)) if shown]
    assert visible == ["Patches"]


def test_an_unknown_choice_is_refused(kind, small_ts):
    plot = make(kind, small_ts)
    with pytest.raises(ValueError, match="distribution"):
        plot.distribution = "histogram"


def test_the_option_is_in_the_controls(kind, small_ts):
    plot = make(kind, small_ts)
    labels = [w.name for w in plot.controls.select(pn.widgets.Widget)]
    assert "Distribution" in labels


def test_the_panel_width_does_not_depend_on_the_number_of_curves():
    few = pd.DataFrame({"a": [1.0, 2.0]}, index=[0, 50])
    many = pd.DataFrame({c: [1.0, 2.0] for c in "abcdefghi"}, index=[0, 50])
    widths = []
    for data in (few, many):
        colors = dict.fromkeys(data.columns, "red")
        row = curves_and_boxplots(data, colors, "y")
        widths.append(hv.render(row[1].object).width)
    assert widths == [PANEL_WIDTH, PANEL_WIDTH]


def test_columns_with_numbers_for_names_get_violins():
    data = pd.DataFrame({7: [1.0, 2.0, 4.0], 8: [2.0, 3.0, 9.0]})
    row = curves_and_boxplots(
        data, {7: "red", 8: "blue"}, "y", distribution="violin"
    )
    figure = hv.render(row[1].object)
    patches = [
        r for r in figure.renderers if type(r.glyph).__name__ == "Patches"
    ]
    assert len(patches[0].data_source.data["xs"]) == 2


def test_violins_alone_hide_the_boxes_when_there_is_no_density():
    flat = pd.DataFrame({"a": [5.0, 5.0, 5.0]}, index=[0, 50, 100])
    row = curves_and_boxplots(flat, {"a": "red"}, "y", distribution="violin")
    figure = hv.render(row[1].object)
    assert not any(r.visible for r in figure.renderers)
