"""New colours restyle the statistics plots without computing again."""

import holoviews as hv
import pandas as pd
import pytest
import tskit

import tseda.compute.stats as compute_stats
import tseda.plots._accessible as accessible_module
import tseda.plots.balance as balance_module
import tseda.plots.stats as stats_module
from tseda.plots import BalancePlot, OnewayStatsPlot

SETS = {"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]}
NAMES = {"a": "Alpha", "b": "Beta"}
NEW_COLORS = {"Alpha": "#00ff00", "Beta": "#ffff00"}
MASK = pd.DataFrame({"start": [0, 60], "end": [40, 100]})

PLOTS = pytest.mark.parametrize("kind", [OnewayStatsPlot, BalancePlot])


def make(kind, ts, **options):
    options = {
        "sample_sets": SETS,
        "names": NAMES,
        "window_size": 50,
        **options,
    }
    return kind(ts=ts, **options)


def count_builds(plot):
    builds = []
    original = plot._build

    def counting():
        builds.append(1)
        return original()

    plot._build = counting
    return builds


@pytest.fixture
def computed(monkeypatch):
    """Count what the plots compute: statistics, trees and their means."""
    calls = []

    def counted(module, name):
        original = getattr(module, name)

        def wrapper(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapper)

    counted(stats_module, "windowed_stat")
    counted(balance_module, "balance_tables")
    counted(balance_module, "window_means")
    return calls


def drawn_curve_colors(plot):
    """Return the colour of each curve as Bokeh is told to draw it."""
    colors = {}
    for layer in plot.curves.curves():
        if layer.label:
            style = hv.Store.lookup_options("bokeh", layer, "style")
            colors[layer.label] = style.kwargs.get("color")
    return colors


def drawn_box_colors(plot):
    return plot.boxes.boxes().opts.get().kwargs["cmap"]


@PLOTS
def test_the_drawing_shows_the_given_colours(kind, small_ts):
    plot = make(kind, small_ts, colors=NEW_COLORS)
    assert drawn_curve_colors(plot) == NEW_COLORS
    assert drawn_box_colors(plot) == NEW_COLORS


@PLOTS
def test_new_colours_restyle_the_curves_and_the_boxes(
    kind, small_ts, computed
):
    plot = make(kind, small_ts)
    layout, curves, boxes = plot.__panel__(), plot.curves, plot.boxes
    data = curves.data
    builds = count_builds(plot)
    computed.clear()
    plot.colors = NEW_COLORS
    assert builds == []
    assert computed == []
    assert plot.__panel__() is layout
    assert plot.curves is curves
    assert plot.boxes is boxes
    assert curves.data is data
    assert drawn_curve_colors(plot) == NEW_COLORS
    assert drawn_box_colors(plot) == NEW_COLORS


@PLOTS
def test_new_colours_reach_the_panes_that_are_shown(kind, small_ts):
    plot = make(kind, small_ts)
    curve_pane, box_pane = plot.__panel__()[0][0], plot.__panel__()[0][1]
    plot.colors = NEW_COLORS
    shown = {}
    for layer in curve_pane.object:
        if layer.label:
            style = hv.Store.lookup_options("bokeh", layer, "style")
            shown[layer.label] = style.kwargs["color"]
    assert shown == NEW_COLORS
    assert box_pane.object.opts.get().kwargs["cmap"] == NEW_COLORS


@PLOTS
def test_a_set_without_a_colour_keeps_the_default_of_its_place(kind, small_ts):
    plot = make(kind, small_ts)
    default = drawn_curve_colors(plot)
    plot.colors = {"Beta": "#abcdef"}
    colors = drawn_curve_colors(plot)
    assert colors["Alpha"] == default["Alpha"]
    assert colors["Beta"] == "#abcdef"


@PLOTS
def test_the_colour_of_an_excluded_set_is_not_given_to_the_widgets(
    kind, small_ts
):
    plot = make(kind, small_ts, excluded=["b"])
    plot.colors = {**NEW_COLORS, "Beta": "#abcdef"}
    assert plot.curves.colors == {"Alpha": "#00ff00"}
    assert plot.boxes.colors == {"Alpha": "#00ff00"}


@PLOTS
def test_colours_and_another_change_redraw_once(kind, small_ts):
    plot = make(kind, small_ts)
    builds = count_builds(plot)
    plot.param.update(colors=NEW_COLORS, z_transform=True)
    assert len(builds) == 1
    assert drawn_curve_colors(plot) == NEW_COLORS


@PLOTS
def test_a_drawing_without_a_panel_beside_the_curves_is_restyled(
    kind, small_ts
):
    plot = make(kind, small_ts, distribution="none")
    assert plot.boxes is None
    builds = count_builds(plot)
    plot.colors = NEW_COLORS
    assert builds == []
    assert drawn_curve_colors(plot) == NEW_COLORS


def test_colours_given_while_a_message_is_shown_are_used_later(small_ts):
    plot = OnewayStatsPlot(names=NAMES)
    assert plot.curves is None
    plot.colors = NEW_COLORS  # nothing is drawn: nothing to restyle
    assert plot.curves is None
    plot.param.update(ts=small_ts, sample_sets=SETS, window_size=50)
    assert drawn_curve_colors(plot) == NEW_COLORS


def test_colours_given_while_the_index_is_not_defined_are_used_later():
    star = tskit.Tree.generate_star(4, span=10).tree_sequence
    plot = BalancePlot(
        ts=star,
        sample_sets={"a": [0, 1, 2, 3]},
        statistic="colless",
        window_size=5,
    )
    assert plot.curves is None
    plot.colors = {"a": "#00ff00"}
    assert plot.curves is None
    plot.statistic = "sackin"
    assert drawn_curve_colors(plot) == {"a": "#00ff00"}


@PLOTS
def test_new_colours_with_two_sets_of_one_name_are_refused(kind, small_ts):
    plot = make(kind, small_ts)
    with pytest.raises(ValueError, match="Same"):
        plot.names = {"a": "Same", "b": "Same"}
    # The old drawing is still there, but it is not given the colours.
    with pytest.raises(ValueError, match="Same"):
        plot.colors = NEW_COLORS


@PLOTS
def test_new_colours_with_a_mask_do_not_mask_again(
    kind, small_ts, monkeypatch
):
    calls = []
    original = accessible_module.mask_inaccessible

    def counting(ts, accessible):
        calls.append(1)
        return original(ts, accessible)

    monkeypatch.setattr(accessible_module, "mask_inaccessible", counting)
    monkeypatch.setattr(compute_stats, "mask_inaccessible", counting)
    plot = make(kind, small_ts, accessible=MASK)
    before = len(calls)
    plot.colors = NEW_COLORS
    assert len(calls) == before
    assert drawn_curve_colors(plot) == NEW_COLORS


@PLOTS
def test_nothing_is_restyled_after_the_drawing_is_replaced_by_a_message(
    kind, small_ts
):
    plot = make(kind, small_ts)
    assert plot.curves is not None
    plot.excluded = ["a", "b"]
    assert plot.curves is None
    assert plot.boxes is None
    plot.colors = NEW_COLORS
    plot.excluded = []
    assert drawn_curve_colors(plot) == NEW_COLORS


def test_the_drawing_is_forgotten_when_the_index_becomes_undefined():
    star = tskit.Tree.generate_star(4, span=10).tree_sequence
    plot = BalancePlot(ts=star, sample_sets={"a": [0, 1, 2, 3]}, window_size=5)
    assert plot.curves is not None
    plot.statistic = "colless"
    assert plot.curves is None
    assert plot.boxes is None
