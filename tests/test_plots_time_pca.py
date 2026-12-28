"""Tests for the PCA plot in slices of time, which needs no datastore."""

import math

import numpy as np
import pandas as pd
import panel as pn
import pytest
import tskit
from bokeh import plotting

import tseda.plots.time_pca as module
from tseda.compute import time_pca, time_slices
from tseda.plots import TimePCAPlot
from tseda.widgets import Scatter

# The balanced tree of `small_ts`: samples at time 0, the root at time 3.
SETS = {"b": [4, 5, 6, 7], "a": [0, 1, 2, 3]}
NAMES = {"b": "Beta", "a": "Alpha"}
NAMED = {"Beta": SETS["b"], "Alpha": SETS["a"]}
THREE = {"num_slices": 3}


def make(small_ts, **params):
    return TimePCAPlot(ts=small_ts, sample_sets=SETS, names=NAMES, **params)


def texts_of(plot):
    return [
        pane.object
        for pane in plot.__panel__()
        if isinstance(pane, pn.pane.Markdown)
    ]


def count_builds(plot):
    """Count the drawings of a plot from now on."""
    builds = []
    original = plot._build

    def counting():
        builds.append(1)
        return original()

    plot._build = counting
    return builds


def count_analyses(monkeypatch):
    """Count the computations of the PCA of the slices from now on."""
    calls = []
    original = module.time_pca

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "time_pca", counting)
    return calls


def grid_of(plot):
    (grid,) = [p for p in plot.__panel__() if isinstance(p, pn.GridBox)]
    return grid


def messages_in(plot):
    """Return the messages shown in place of a plot, with the slice."""
    found = []
    for panel in grid_of(plot):
        if isinstance(panel, pn.Column):
            title, message = (pane.object for pane in panel)
            found.append((title.strip("*"), message))
    return found


# What is computed and drawn.


def test_the_data_are_the_slices_of_the_pca_of_the_named_sets(small_ts):
    plot = make(small_ts, **THREE)
    result = plot.data()
    expected = time_pca(small_ts, NAMED, time_slices(small_ts, 3))
    pd.testing.assert_frame_equal(result.scores, expected.scores)
    pd.testing.assert_frame_equal(result.slices, expected.slices)
    assert result.scores["set"].unique().tolist() == ["Beta", "Alpha"]


def test_there_is_a_scatter_for_every_slice_titled_by_its_times(small_ts):
    plot = make(small_ts, **THREE)
    assert len(plot.scatters) == 3
    assert all(isinstance(scatter, Scatter) for scatter in plot.scatters)
    assert [scatter.title for scatter in plot.scatters] == [
        "0 - 1",
        "1 - 2",
        "2 - 3",
    ]
    assert len(grid_of(plot)) == 3


def test_the_titles_have_the_time_units_if_they_are_known(small_ts):
    tables = small_ts.dump_tables()
    tables.time_units = "generations"
    plot = TimePCAPlot(
        ts=tables.tree_sequence(), sample_sets=SETS, num_slices=1
    )
    assert plot.scatters[0].title == "0 - 3 generations"


def test_breakpoints_replace_the_number_of_slices(small_ts):
    plot = make(small_ts, num_slices=5, breakpoints=[0, 2, 3])
    assert [scatter.title for scatter in plot.scatters] == ["0 - 2", "2 - 3"]


def test_the_points_of_a_slice_are_its_samples_with_their_hover_data(
    small_ts,
):
    plot = make(small_ts, **THREE)
    scatter = plot.scatters[1]
    expected = plot.data().scores
    rows = expected[expected["slice"] == 1]
    assert scatter.data["node"].tolist() == rows.index.tolist()
    assert scatter.data["set"].tolist() == rows["set"].tolist()
    assert scatter.data["individual"].tolist() == [-1] * 8
    np.testing.assert_allclose(scatter.data[scatter.x], rows["PC1"])
    np.testing.assert_allclose(scatter.data[scatter.y], rows["PC2"])
    assert scatter.hover == ["node", "individual"]
    assert scatter.group == "set"


def test_the_components_on_the_axes_can_be_chosen(small_ts):
    plot = make(small_ts, **THREE)
    plot.param.update(x_component=3, y_component=1)
    expected = plot.data().scores
    rows = expected[expected["slice"] == 0]
    scatter = plot.scatters[0]
    np.testing.assert_allclose(scatter.data[scatter.x], rows["PC3"])
    np.testing.assert_allclose(scatter.data[scatter.y], rows["PC1"])


def test_options_that_only_draw_reach_every_scatter(small_ts):
    plot = make(
        small_ts,
        alpha=0.3,
        height=210,
        legend_position="bottom",
        colors={"Alpha": "#ff0000"},
        **THREE,
    )
    for scatter in plot.scatters:
        assert scatter.alpha == 0.3
        assert scatter.height == 210
        assert scatter.legend_position == "bottom"
        assert scatter.colors == {"Alpha": "#ff0000"}


def test_the_number_of_columns_is_that_of_the_grid(small_ts):
    plot = make(small_ts, columns=3, **THREE)
    assert grid_of(plot).ncols == 3
    plot.columns = 1
    assert grid_of(plot).ncols == 1


def test_a_title_is_shown_above_the_slices(small_ts):
    plot = make(small_ts, title="Structure in time", **THREE)
    first = plot.__panel__()[0]
    assert first.object == "**Structure in time**"
    assert isinstance(plot.__panel__()[1], pn.GridBox)
    assert not texts_of(make(small_ts))[0].startswith("**Structure")


# Axes.


def test_aligned_slices_share_axes_and_say_that_they_are_aligned(small_ts):
    plot = make(small_ts, **THREE)
    assert {scatter.x for scatter in plot.scatters} == {plot.scatters[0].x}
    assert {scatter.y for scatter in plot.scatters} == {plot.scatters[0].y}
    assert plot.scatters[0].xlabel == "Axis 1 (aligned)"
    assert plot.scatters[0].ylabel == "Axis 2 (aligned)"
    assert "%" not in plot.scatters[0].xlabel


def test_slices_that_are_not_aligned_have_axes_of_their_own(small_ts):
    plot = make(small_ts, align=False, breakpoints=[0, 0.5, 1, 2])
    assert len({scatter.x for scatter in plot.scatters}) == 3
    result = plot.data()
    for number, scatter in enumerate(plot.scatters):
        share = result.explained.loc[number]
        assert scatter.xlabel == f"PC1 ({100 * share['PC1']:.1f}%)"
        assert scatter.ylabel == f"PC2 ({100 * share['PC2']:.1f}%)"


def x_ranges_of(root):
    """Return the x ranges of the scatter plots of a rendered layout."""
    figures = root.select({"type": plotting.figure})
    return [f.x_range for f in figures if not getattr(f.x_range, "factors", 0)]


def test_aligned_slices_share_one_range_that_zooms_them_all(small_ts):
    ranges = x_ranges_of(make(small_ts, **THREE).__panel__().get_root())
    assert len(ranges) == 3
    assert len({id(r) for r in ranges}) == 1


def test_slices_that_are_not_aligned_do_not_share_a_range(small_ts):
    # The first two slices have leaf branches only: equal labels, "PC1
    # (14.3%)", which is what Panel links the axes by.
    plot = make(small_ts, align=False, breakpoints=[0, 0.5, 1, 2])
    labels = [scatter.xlabel for scatter in plot.scatters]
    assert labels[0] == labels[1]
    ranges = x_ranges_of(plot.__panel__().get_root())
    assert len(ranges) == 3
    assert len({id(r) for r in ranges}) == 3


def test_two_plots_that_are_not_aligned_zoom_alone(small_ts):
    first = make(small_ts, align=False, breakpoints=[0, 0.5, 1, 2])
    second = make(small_ts, align=False, breakpoints=[0, 0.5, 1, 2])
    ranges = x_ranges_of(pn.Row(first, second).get_root())
    assert len(ranges) == 6
    assert len({id(r) for r in ranges}) == 6


def test_the_caption_tells_about_the_alignment_and_the_variance(small_ts):
    plot = make(small_ts, **THREE)
    caption = texts_of(plot)[-1]
    assert "rotated and reflected" in caption
    assert "(before the alignment)" in caption
    assert "- 0 - 1: PC1 14.3%" in caption
    assert "- 2 - 3: PC1 100.0%, PC2 0.0%" in caption
    plot.align = False
    caption = texts_of(plot)[-1]
    assert "its own PCA" in caption
    assert "rotated and reflected" not in caption
    assert "(before the alignment)" not in caption


# What is computed again.


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("num_slices", 2),
        ("breakpoints", [0, 1, 3]),
        ("centre", False),
        ("num_components", 3),
        ("align", False),
        ("sample_sets", {"a": [0, 1, 2, 3]}),
        ("names", {"b": "B", "a": "A"}),
    ],
)
def test_the_options_of_the_analysis_compute_it_again(
    name, value, small_ts, monkeypatch
):
    plot = make(small_ts)
    calls = count_analyses(monkeypatch)
    builds = count_builds(plot)
    setattr(plot, name, value)
    assert len(builds) == 1
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("x_component", 3),
        ("y_component", 3),
        ("columns", 1),
        ("alpha", 0.2),
        ("height", 250),
        ("title", "A title"),
        ("legend_position", "bottom"),
    ],
)
def test_the_options_that_only_draw_do_not_compute_it_again(
    name, value, small_ts, monkeypatch
):
    plot = make(small_ts)
    calls = count_analyses(monkeypatch)
    builds = count_builds(plot)
    setattr(plot, name, value)
    assert len(builds) == 1
    assert calls == []


def test_several_parameters_are_applied_with_one_redraw(small_ts, monkeypatch):
    plot = make(small_ts)
    calls = count_analyses(monkeypatch)
    builds = count_builds(plot)
    plot.param.update(centre=False, num_slices=2, alpha=0.5)
    assert len(builds) == 1
    assert len(calls) == 1
    assert len(plot.scatters) == 2


def test_a_new_tree_sequence_computes_it_again(small_ts, monkeypatch):
    plot = make(small_ts)
    calls = count_analyses(monkeypatch)
    # The same tables are the same data: nothing to compute again.
    plot.ts = small_ts.dump_tables().tree_sequence()
    assert calls == []
    plot.ts = tskit.Tree.generate_balanced(8, span=200).tree_sequence
    assert len(calls) == 1


NEW_COLORS = {"Alpha": "#00ff00", "Beta": "#ffff00"}


def test_new_colours_restyle_the_scatters_without_drawing_or_computing(
    small_ts, monkeypatch
):
    plot = make(small_ts, **THREE)
    old = list(plot.scatters)
    old_data = [scatter.data for scatter in old]
    calls = count_analyses(monkeypatch)
    builds = count_builds(plot)
    plot.colors = NEW_COLORS
    assert builds == []
    assert calls == []
    assert plot.scatters == old
    assert [scatter.data for scatter in plot.scatters] == old_data
    assert all(scatter.colors == NEW_COLORS for scatter in plot.scatters)


def test_colours_and_another_change_redraw_once(small_ts):
    plot = make(small_ts)
    builds = count_builds(plot)
    plot.param.update(colors=NEW_COLORS, alpha=0.4)
    assert len(builds) == 1
    assert plot.scatters[0].colors == NEW_COLORS


# Messages and errors.


@pytest.mark.parametrize(
    "sets", [{}, {"a": []}, {"a": [0]}, {"a": [0], "b": [1]}]
)
def test_fewer_than_three_samples_give_a_text_and_no_scatter(small_ts, sets):
    plot = TimePCAPlot(ts=small_ts, sample_sets=sets)
    assert plot.scatters == []
    assert texts_of(plot) == [
        "**Give sample sets with at least three samples to see this plot.**"
    ]


def test_without_a_tree_sequence_there_is_a_text_and_no_scatter():
    plot = TimePCAPlot(sample_sets=SETS)
    assert plot.scatters == []
    assert len(texts_of(plot)) == 1
    with pytest.raises(ValueError, match="tree sequence"):
        plot.data()


def test_a_tree_sequence_without_branches_gives_a_text():
    tables = tskit.TableCollection(sequence_length=10)
    for _ in range(4):
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    plot = TimePCAPlot(
        ts=tables.tree_sequence(), sample_sets={"a": [0, 1], "b": [2, 3]}
    )
    assert plot.scatters == []
    assert "no branches" in texts_of(plot)[0]


def test_a_component_that_is_not_computed_gives_a_text(small_ts):
    plot = make(small_ts)
    plot.param.update(num_components=2, y_component=4)
    assert plot.scatters == []
    assert "Choose components up to 2" in texts_of(plot)[0]
    plot.y_component = 2
    assert len(plot.scatters) == 4


def test_a_slice_without_variance_shows_a_message_and_no_scatter(small_ts):
    plot = make(small_ts, breakpoints=[0, 1, 3, 4])
    assert [s is not None for s in plot.scatters] == [True, True, False]
    assert messages_in(plot) == [
        ("3 - 4", "**No variance between the samples in this slice.**")
    ]


def test_without_alignment_a_slice_with_too_few_components_says_so(small_ts):
    plot = make(small_ts, align=False, breakpoints=[0, 2, 3], y_component=2)
    assert [s is not None for s in plot.scatters] == [True, False]
    assert messages_in(plot) == [
        ("2 - 3", "**Only 1 component in this slice.**")
    ]
    plot.y_component = 1
    assert [s is not None for s in plot.scatters] == [True, True]


def test_with_alignment_that_slice_is_drawn(small_ts):
    plot = make(small_ts, breakpoints=[0, 2, 3], y_component=2)
    assert all(scatter is not None for scatter in plot.scatters)


def test_sets_that_overlap_are_refused(small_ts):
    with pytest.raises(ValueError, match="only one sample set"):
        TimePCAPlot(ts=small_ts, sample_sets={"a": [0, 1, 2], "b": [2, 3]})


def test_sets_with_the_same_name_are_refused(small_ts):
    with pytest.raises(ValueError, match="same name"):
        TimePCAPlot(ts=small_ts, sample_sets=SETS, names={"a": "X", "b": "X"})


@pytest.mark.parametrize("breakpoints", [[1], [0, 2, 1], [-1, 2]])
def test_breakpoints_that_are_not_increasing_from_0_are_refused(
    small_ts, breakpoints
):
    with pytest.raises(ValueError, match=r"[Bb]reakpoints"):
        make(small_ts, breakpoints=breakpoints)


def test_a_set_without_nodes_is_left_out(small_ts):
    plot = make(small_ts, **THREE)
    plot.sample_sets = {**SETS, "c": []}
    assert plot.data().scores["set"].unique().tolist() == ["Beta", "Alpha"]


# The controls.


def test_the_controls_edit_the_options(small_ts):
    plot = make(small_ts)
    widgets = {w.name: w for w in plot.controls.select(pn.widgets.Widget)}
    assert {
        "Slices",
        "Breakpoints",
        "Centre",
        "Components",
        "x component",
        "y component",
        "Align",
        "Columns",
        "Alpha",
    } <= set(widgets)
    widgets["Slices"].value = 2
    assert plot.num_slices == 2
    assert len(plot.scatters) == 2
    widgets["Align"].value = False
    assert plot.align is False
    assert plot.scatters[0].xlabel.startswith("PC1 (")
    widgets["Alpha"].value = 0.25
    assert plot.scatters[0].alpha == 0.25


# Titles and invalid input.


def test_titles_have_the_digits_that_tell_the_boundaries_apart(small_ts):
    plot = make(small_ts, breakpoints=[1, 1.00001, 1.00002, 2])
    assert [scatter.title for scatter in plot.scatters] == [
        "1 - 1.00001",
        "1.00001 - 1.00002",
        "1 - 2",
    ]


@pytest.mark.parametrize(
    ("start", "end", "title"),
    [
        (1000.1, 1000.2, "1,000.1 - 1,000.2"),
        (1000.1, 5000, "1,000 - 5,000"),
        (0, 13770.4, "0 - 13,770"),
        (0.2, 0.2000001, "0.2 - 0.2000001"),
    ],
)
def test_titles_have_decimals_only_where_the_ends_need_them(
    small_ts, start, end, title
):
    assert module._title_of(small_ts, start, end) == title


@pytest.mark.parametrize("start", [1.0, 0.1, 100.0, 12345.678])
def test_neighbouring_floats_get_titles_that_differ(small_ts, start):
    end = math.nextafter(start, math.inf)
    title = module._title_of(small_ts, start, end)
    first, last = title.split(" - ")
    assert first != last
    assert float(first) == start
    assert float(last) == end


def test_invalid_input_is_refused_also_with_too_few_samples(small_ts):
    with pytest.raises(ValueError, match="only one sample set"):
        TimePCAPlot(ts=small_ts, sample_sets={"a": [0], "b": [0]})
    with pytest.raises(ValueError, match=r"[Bb]reakpoints"):
        TimePCAPlot(
            ts=small_ts,
            sample_sets={"a": [0], "b": [1]},
            breakpoints=[0, 2, 1],
        )
    plot = TimePCAPlot(ts=small_ts, sample_sets={"a": [0], "b": [1]})
    assert "at least three samples" in texts_of(plot)[0]
