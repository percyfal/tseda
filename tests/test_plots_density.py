"""Tests for the density plot, which needs no datastore."""

import pandas as pd
import panel as pn
import pytest

from tseda.compute import window_densities
from tseda.plots import DensityPlot
from tseda.plots import density as density_module
from tseda.plots.density import window_size_label
from tseda.widgets.boxplot import DEFAULT_COLORS

SETS = {"b": [4, 5, 6, 7], "a": [0, 1, 2, 3]}
NAMES = {"b": "Beta", "a": "Alpha"}


def make(ts, **params):
    params.setdefault("window_sizes", [10, 20])
    return DensityPlot(ts=ts, sample_sets=SETS, names=NAMES, **params)


def texts_of(plot):
    return [
        pane.object
        for pane in plot.__panel__()
        if isinstance(pane, pn.pane.Markdown)
    ]


def count_builds(plot):
    builds = []
    original = plot._build

    def counting():
        builds.append(1)
        return original()

    plot._build = counting
    return builds


def test_the_data_are_the_densities_named_by_set(small_ts):
    plot = make(small_ts)
    data = plot.data()
    assert set(data["set"]) == {"Alpha", "Beta"}
    expected = window_densities(
        small_ts,
        {"Beta": SETS["b"], "Alpha": SETS["a"]},
        window_sizes=[10, 20],
    )
    pd.testing.assert_frame_equal(data, expected)


def test_the_grid_has_a_panel_for_each_mode_and_window_size(varied_ts):
    plot = DensityPlot(
        ts=varied_ts,
        sample_sets={"a": [0, 1], "b": [2, 3]},
        modes=["site", "branch"],
        window_sizes=[50, 75],
    )
    titles = [panel.label for panel in plot.grid.panels()]
    assert titles == [
        "site, 50 bp",
        "site, 75 bp",
        "branch, 50 bp",
        "branch, 75 bp",
    ]


def test_options_change_the_plot(small_ts):
    plot = make(small_ts)
    plot.statistic = "Tajimas_D"
    assert plot.grid.xlabel == "Tajimas_D"
    plot.z_transform = True
    assert plot.grid.xlabel == "Tajimas_D (Z score)"
    assert "Z scores" in texts_of(plot)[0]
    plot.window_sizes = [10]
    assert set(plot.grid.data["window_size"]) == {10}


def test_a_batched_update_redraws_once(small_ts):
    plot = make(small_ts)
    builds = count_builds(plot)
    plot.param.update(statistic="Tajimas_D", z_transform=True, modes=["site"])
    assert len(builds) == 1


def test_branch_mode_is_only_offered_for_calibrated_trees(varied_ts):
    plot = DensityPlot(
        ts=varied_ts,
        sample_sets={"a": [0, 1], "b": [2, 3]},
        window_sizes=[50],
    )
    assert plot.param.modes.objects == ["site", "branch"]
    tables = varied_ts.dump_tables()
    tables.time_units = "uncalibrated"
    uncalibrated = tables.tree_sequence()
    plot.ts = uncalibrated
    assert plot.param.modes.objects == ["site"]
    plot.modes = ["branch"]
    assert "Branch mode" in texts_of(plot)[0]
    plot.modes = ["site", "branch"]
    assert set(plot.data()["mode"]) == {"site"}


def test_excluding_a_set_leaves_it_out_and_keeps_the_other_colours(small_ts):
    plot = make(small_ts)
    plot.excluded = ["b"]
    assert set(plot.data()["set"]) == {"Alpha"}
    assert plot.grid.colors == {"Alpha": DEFAULT_COLORS[1]}


def test_given_colours_reach_the_grid(small_ts):
    plot = make(small_ts, colors={"Alpha": "#123456"})
    assert plot.grid.colors["Alpha"] == "#123456"


def test_nothing_to_draw_gives_a_message(small_ts):
    plot = DensityPlot()
    assert "Give a sample set" in texts_of(plot)[0]
    plot = make(small_ts, window_sizes=[])
    assert "window size" in texts_of(plot)[0]
    assert plot.grid is None
    plot.window_sizes = [1000]  # one window: no density
    assert "No density" in texts_of(plot)[0]
    plot.excluded = ["a", "b"]
    assert "excluded" in texts_of(plot)[0]


def test_equal_names_are_refused(small_ts):
    with pytest.raises(ValueError, match="same name"):
        DensityPlot(
            ts=small_ts, sample_sets=SETS, names={"a": "same", "b": "same"}
        )


def test_data_needs_a_tree_sequence_and_a_set(small_ts):
    with pytest.raises(ValueError, match="needed"):
        DensityPlot().data()
    with pytest.raises(ValueError, match="needed"):
        DensityPlot(ts=small_ts).data()


def test_the_controls_show_the_options_and_the_exclusion(small_ts):
    controls = make(small_ts).controls
    labels = [
        getattr(widget, "name", "")
        for widget in controls.select(pn.widgets.Widget)
    ]
    for wanted in [
        "Statistic",
        "Modes",
        "Window sizes",
        "Z-transform",
        "Exclude sample sets",
    ]:
        assert wanted in labels


@pytest.mark.parametrize(
    ("size", "label"),
    [
        (1_500, "1,500 bp"),
        (1_000, "1 kb"),
        (250_000, "250 kb"),
        (1_000_000, "1 Mb"),
        (1_500_000, "1,500 kb"),
    ],
)
def test_window_size_label(size, label):
    assert window_size_label(size) == label


def test_a_set_without_nodes_does_not_change_the_colours(small_ts):
    sets = {"a": [0, 1], "b": []}
    names = {"a": "X", "b": "X"}
    plot = DensityPlot(
        ts=small_ts, sample_sets=sets, names=names, window_sizes=[10]
    )
    assert plot.grid.colors == {"X": DEFAULT_COLORS[0]}
    plot.excluded = ["b"]
    assert plot.grid.colors == {"X": DEFAULT_COLORS[0]}


def test_a_window_size_without_a_density_keeps_an_empty_panel(varied_ts):
    plot = DensityPlot(
        ts=varied_ts,
        sample_sets={"a": [0, 1], "b": [2, 3]},
        window_sizes=[50, 1000],
    )
    layout = plot.grid.panels()
    assert [panel.label for panel in layout] == [
        "site, 50 bp",
        "site, 1 kb",
    ]
    assert [len(next(iter(panel))) for panel in layout][1] == 0


NEW_COLORS = {"Alpha": "#00ff00", "Beta": "#ffff00"}


def test_new_colours_restyle_the_grid_without_computing(small_ts, monkeypatch):
    plot = make(small_ts)
    old_grid, old_data = plot.grid, plot.grid.data
    builds = count_builds(plot)
    computed = []
    original = density_module.window_densities
    monkeypatch.setattr(
        density_module,
        "window_densities",
        lambda *args, **kwargs: (
            computed.append(1) or original(*args, **kwargs)
        ),
    )
    plot.colors = NEW_COLORS
    assert builds == []
    assert computed == []
    assert plot.grid is old_grid
    assert plot.grid.data is old_data
    assert plot.grid.colors == NEW_COLORS


def test_the_colour_of_an_excluded_set_is_not_given_to_the_grid(small_ts):
    plot = make(small_ts, excluded=["b"])
    plot.colors = {**NEW_COLORS, "Beta": "#abcdef"}
    assert plot.grid.colors == {"Alpha": "#00ff00"}


def test_colours_and_another_change_redraw_once(small_ts):
    plot = make(small_ts)
    builds = count_builds(plot)
    plot.param.update(colors=NEW_COLORS, z_transform=True)
    assert len(builds) == 1
    assert plot.grid.colors == NEW_COLORS


def test_colours_given_while_a_message_is_shown_are_used_later(small_ts):
    plot = DensityPlot(names=NAMES, window_sizes=[10, 20])
    assert plot.grid is None
    plot.colors = NEW_COLORS  # nothing is drawn: nothing to restyle
    assert plot.grid is None
    plot.param.update(ts=small_ts, sample_sets=SETS)
    assert plot.grid.colors == NEW_COLORS


def test_new_colours_with_two_sets_of_one_name_are_refused(small_ts):
    plot = make(small_ts)
    with pytest.raises(ValueError, match="Same"):
        plot.names = {"a": "Same", "b": "Same"}
    # The old drawing is still there, but it is not given the colours.
    with pytest.raises(ValueError, match="Same"):
        plot.colors = NEW_COLORS
