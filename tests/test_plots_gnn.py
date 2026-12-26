"""Tests for the GNN plots, which need no datastore."""

import numpy as np
import panel as pn
import pytest

import tseda.plots.gnn as gnn_module
from tseda.compute import gnn_haplotypes, gnn_samples, windows_from_size
from tseda.plots import GNNBarPlot, GNNHaplotypePlot
from tseda.plots.gnn import BAR_TEXT
from tseda.widgets import StackedBar

SETS = {"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]}
NAMES = {"a": "Alpha", "b": "Beta"}
COLORS = {"Alpha": "#ff0000", "Beta": "#0000ff"}


@pytest.fixture
def with_individuals(small_ts):
    """Return `small_ts` with its samples in four diploid individuals."""
    tables = small_ts.dump_tables()
    for _ in range(4):
        tables.individuals.add_row()
    owner = tables.nodes.individual
    owner[:8] = [0, 0, 1, 1, 2, 2, 3, 3]
    tables.nodes.individual = owner
    return tables.tree_sequence()


@pytest.fixture
def bars(small_ts):
    return GNNBarPlot(
        ts=small_ts, sample_sets=SETS, names=NAMES, colors=COLORS
    )


@pytest.fixture
def haplotypes(small_ts):
    return GNNHaplotypePlot(
        ts=small_ts,
        sample_sets=SETS,
        names=NAMES,
        colors=COLORS,
        nodes=[0, 4],
        window_size=50,
    )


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


# The bar plot


def test_there_is_a_bar_per_sample_grouped_by_set_name(bars):
    widget = bars.bars
    assert isinstance(widget, StackedBar)
    expected = [("Alpha", node) for node in SETS["a"]] + [
        ("Beta", node) for node in SETS["b"]
    ]
    assert widget.data.index.tolist() == expected
    assert widget.data.columns.tolist() == ["Alpha", "Beta"]
    assert widget.data.index.names == ["sample set", "sample"]
    assert widget.details.index.equals(widget.data.index)
    assert list(widget.details.columns) == ["individual", "name"]


def test_the_proportions_are_those_of_the_compute_function(bars, small_ts):
    expected = gnn_samples(small_ts, SETS)
    np.testing.assert_allclose(
        bars.bars.data.to_numpy(), expected.to_numpy(), equal_nan=True
    )
    assert not np.allclose(bars.bars.data.to_numpy(), 0)


def test_the_hover_details_belong_to_the_sample(with_individuals):
    plot = GNNBarPlot(
        ts=with_individuals,
        sample_sets=SETS,
        individual_names={0: "i0", 1: "i1", 2: "i2", 3: "i3"},
    )
    details = plot.bars.details
    for node, individual in [(0, 0), (1, 0), (3, 1), (6, 3)]:
        row = details.xs(node, level="sample").iloc[0]
        assert row["individual"] == individual
        assert row["name"] == f"i{individual}"
    # The numbers differ: a node is not its individual.
    assert details.xs(6, level="sample").iloc[0]["individual"] != 6


def test_a_node_without_an_individual_has_id_minus_one_and_no_name(bars):
    row = bars.bars.details.xs(0, level="sample").iloc[0]
    assert row["individual"] == -1
    assert row["name"] == ""


def test_an_individual_without_a_name_shows_no_name(with_individuals):
    plot = GNNBarPlot(
        ts=with_individuals, sample_sets=SETS, individual_names={0: "i0"}
    )
    names = plot.bars.details.xs(2, level="sample").iloc[0]
    assert names["individual"] == 1
    assert names["name"] == ""


def test_the_bars_have_the_colour_of_the_set_name(bars):
    assert bars.bars.colors == COLORS


def test_a_set_without_a_name_is_labelled_by_its_key(small_ts):
    plot = GNNBarPlot(ts=small_ts, sample_sets={"x": [0, 1], "y": [2, 3]})
    assert plot.bars.data.columns.tolist() == ["x", "y"]


def test_sets_with_the_same_name_are_refused(small_ts):
    with pytest.raises(ValueError, match="same name 'Same'"):
        GNNBarPlot(
            ts=small_ts,
            sample_sets={"a": [0, 1], "b": [2, 3], "c": [4, 5]},
            names={"a": "Same", "b": "Same", "c": "Other"},
        )


def test_a_name_that_makes_two_sets_equal_is_refused_when_set(bars):
    with pytest.raises(ValueError, match="'a' and 'b' have the same name"):
        bars.names = {"a": "Beta", "b": "Beta"}


def test_a_set_with_no_name_clashes_with_a_name_equal_to_its_key(small_ts):
    with pytest.raises(ValueError, match="same name 'b'"):
        GNNBarPlot(
            ts=small_ts,
            sample_sets=SETS,
            names={"a": "b"},  # "b" is unnamed
        )


def test_equal_names_are_refused_also_when_nothing_would_be_drawn():
    with pytest.raises(ValueError, match="same name"):
        GNNBarPlot(sample_sets=SETS, names={"a": "x", "b": "x"})


def test_a_set_without_nodes_may_have_the_name_of_another(small_ts):
    plot = GNNBarPlot(
        ts=small_ts,
        sample_sets={"a": [0, 1], "empty": []},
        names={"a": "Same", "empty": "Same"},
    )
    assert plot.bars.data.columns.tolist() == ["Same"]


def test_a_set_without_nodes_is_left_out(small_ts):
    plot = GNNBarPlot(
        ts=small_ts, sample_sets={**SETS, "empty": []}, names=NAMES
    )
    assert plot.bars.data.columns.tolist() == ["Alpha", "Beta"]
    assert plot.param.sorting.objects == ["", "Alpha", "Beta"]


def test_the_bar_plot_has_a_caption_below_the_bars(small_ts):
    plot = GNNBarPlot(ts=small_ts, sample_sets=SETS, names=NAMES)
    contents = list(plot.__panel__())
    assert isinstance(contents[0], pn.pane.Bokeh)  # the bars
    assert contents[-1].object == BAR_TEXT
    assert texts_of(plot) == [BAR_TEXT]
    assert "Lorem" not in BAR_TEXT
    assert BAR_TEXT.startswith("**GNN bar plot**")


def test_without_sets_with_nodes_there_is_a_text_and_no_bars(small_ts):
    plot = GNNBarPlot(ts=small_ts, sample_sets={"empty": []})
    assert plot.bars is None
    assert any("sample set" in text for text in texts_of(plot))
    assert not any(isinstance(w, pn.pane.Bokeh) for w in plot.__panel__())


def test_without_a_tree_sequence_there_is_a_text_and_no_bars():
    plot = GNNBarPlot(sample_sets=SETS)
    assert plot.bars is None
    assert len(texts_of(plot)) == 1


def test_the_data_needs_a_tree_sequence_and_a_set():
    with pytest.raises(ValueError, match="tree sequence and a sample set"):
        GNNBarPlot().data()


def test_the_bars_are_sorted_by_the_chosen_set(bars):
    bars.sorting = "Beta"
    bars.sort_order = "Descending"
    assert bars.bars.sort_by == "Beta"
    assert bars.bars.sort_order == "Descending"


def test_the_empty_choice_does_not_sort(bars):
    bars.sorting = "Beta"
    bars.sorting = ""
    assert bars.bars.sort_by is None


def test_the_sort_options_are_the_plotted_sets(bars):
    assert bars.param.sorting.objects == ["", "Alpha", "Beta"]
    bars.names = {"a": "Renamed", "b": "Beta"}
    assert bars.param.sorting.objects == ["", "Renamed", "Beta"]


def test_a_sort_choice_that_is_no_longer_plotted_is_cleared(bars):
    bars.sorting = "Beta"
    assert bars.bars.sort_by == "Beta"
    builds = count_builds(bars)
    bars.sample_sets = {"a": SETS["a"]}
    assert bars.sorting is None
    assert bars.bars.sort_by is None
    assert bars.bars.data.columns.tolist() == ["Alpha"]
    assert len(builds) == 1  # one drawing, not one per change


def test_a_set_and_a_sort_choice_can_be_changed_together(small_ts):
    plot = GNNBarPlot(ts=small_ts, sample_sets={"a": [0, 1]})
    plot.param.update(sample_sets=SETS, names=NAMES, sorting="Beta")
    assert plot.sorting == "Beta"
    assert plot.bars.sort_by == "Beta"


def test_a_sort_choice_that_is_not_a_set_cannot_start_the_plot(small_ts):
    with pytest.raises(ValueError, match="Cannot sort by 'nope'"):
        GNNBarPlot(ts=small_ts, sample_sets=SETS, sorting="nope")


def test_a_sort_choice_can_be_given_at_the_start(small_ts):
    plot = GNNBarPlot(ts=small_ts, sample_sets=SETS, sorting="b")
    assert plot.bars.sort_by == "b"


def test_every_redraw_makes_a_new_bar_widget_and_says_so(bars):
    seen = []
    bars.param.watch(lambda event: seen.append(event.new), "bars")
    old = bars.bars
    bars.sort_order = "Descending"
    assert len(seen) == 1
    assert seen[0] is bars.bars
    assert bars.bars is not old


def test_the_bar_widget_is_dropped_when_the_sets_go(bars):
    seen = []
    bars.param.watch(lambda event: seen.append(event.new), "bars")
    bars.sample_sets = {}
    assert bars.bars is None
    assert seen == [None]


def test_the_sort_direction_is_disabled_without_a_sort_column(bars):
    select = bars.controls[1]
    assert select.disabled
    bars.sorting = "Alpha"
    assert not select.disabled
    bars.sorting = ""
    assert select.disabled


def test_a_shown_sort_chooser_follows_the_plotted_sets(bars):
    controls = bars.controls
    controls.get_root()  # render, as the application does
    chooser = controls[0]
    assert list(chooser.options) == ["", "Alpha", "Beta"]
    bars.sorting = "Beta"
    assert chooser.value == "Beta"
    bars.sample_sets = {"a": SETS["a"]}
    assert list(chooser.options) == ["", "Alpha"]
    assert chooser.value in (None, "")


def test_the_chooser_sets_the_sorting_of_the_plot(bars):
    controls = bars.controls
    controls.get_root()
    controls[0].value = "Alpha"
    assert bars.sorting == "Alpha"
    assert bars.bars.sort_by == "Alpha"


# The haplotype plot


def areas_data(plot):
    return [area.data for area in plot.areas]


def test_there_is_an_area_plot_per_node(haplotypes, small_ts):
    assert len(haplotypes.areas) == 2
    windows = windows_from_size(small_ts, 50)
    expected = gnn_haplotypes(small_ts, [0, 4], SETS, windows)
    for node, area in zip([0, 4], haplotypes.areas, strict=True):
        frame = expected.xs(node, level="node")
        assert area.data.index.tolist() == frame.index.tolist()
        assert area.data.columns.tolist() == ["Alpha", "Beta"]
        np.testing.assert_allclose(
            area.data.to_numpy(), frame.to_numpy(), equal_nan=True
        )


def test_the_plots_of_different_nodes_differ(haplotypes):
    first, second = areas_data(haplotypes)
    assert not np.array_equal(
        first.to_numpy(), second.to_numpy(), equal_nan=True
    )


def test_the_areas_have_the_colour_of_the_set_name(haplotypes):
    for area in haplotypes.areas:
        assert area.colors == COLORS


def test_sets_with_the_same_name_are_refused_by_the_haplotype_plot(small_ts):
    with pytest.raises(ValueError, match="same name 'Same'"):
        GNNHaplotypePlot(
            ts=small_ts,
            sample_sets={"a": [0, 1], "b": [2, 3]},
            names={"a": "Same", "b": "Same"},
            nodes=[0],
        )


def test_the_haplotype_plot_refuses_equal_names_without_nodes(small_ts):
    with pytest.raises(ValueError, match="same name"):
        GNNHaplotypePlot(
            ts=small_ts,
            sample_sets={"a": [0, 1], "b": [2, 3]},
            names={"a": "Same", "b": "Same"},
        )


def test_the_headings_name_the_nodes(haplotypes):
    assert texts_of(haplotypes) == [
        "### Haplotype 0 (sample id 0)",
        "### Haplotype 1 (sample id 4)",
    ]


def test_each_pane_shows_the_data_of_its_own_node(haplotypes):
    panes = [w for w in haplotypes.__panel__() if isinstance(w, pn.pane.Bokeh)]
    assert len(panes) == 2
    first, second = (p.object.renderers[0].data_source.data for p in panes)
    for pane, area in zip(panes, haplotypes.areas, strict=True):
        shown = pane.object.renderers[0].data_source.data
        for position, name in enumerate(area.data.columns):
            np.testing.assert_allclose(
                shown[f"s{position}"],
                np.repeat(area.data[name].to_numpy(), 2),  # drawn as steps
            )
    assert not np.allclose(first["s0"], second["s0"])


def test_node_ids_of_numpy_integers_are_accepted(small_ts):
    plot = GNNHaplotypePlot(
        ts=small_ts,
        sample_sets=SETS,
        nodes=list(np.array([0, 4])),
        window_size=50,
    )
    assert len(plot.areas) == 2
    assert texts_of(plot)[1] == "### Haplotype 1 (sample id 4)"


def test_a_node_given_twice_is_refused(small_ts):
    with pytest.raises(ValueError, match="only once"):
        GNNHaplotypePlot(ts=small_ts, sample_sets=SETS, nodes=[0, 0])


def test_a_node_given_twice_is_refused_also_without_sets(small_ts):
    plot = GNNHaplotypePlot(ts=small_ts)
    with pytest.raises(ValueError, match="only once"):
        plot.nodes = [1, 1]


def test_without_nodes_or_sets_there_is_a_text_and_no_plot(small_ts):
    for params in [
        {"sample_sets": SETS},
        {"nodes": [0]},
        {"nodes": [0], "sample_sets": {"empty": []}},
    ]:
        plot = GNNHaplotypePlot(ts=small_ts, **params)
        assert plot.areas == []
        assert len(texts_of(plot)) == 1
        assert not any(isinstance(w, pn.pane.Bokeh) for w in plot.__panel__())


def test_the_data_needs_a_tree_sequence_a_node_and_a_set(small_ts):
    with pytest.raises(ValueError, match="a node and a sample set"):
        GNNHaplotypePlot(ts=small_ts, sample_sets=SETS).data()


def test_the_plots_share_their_x_axis_by_default(haplotypes):
    first, second = haplotypes.areas
    assert haplotypes.link_x_axes
    assert first.x_range is not None
    assert first.x_range is second.x_range
    assert first.figure().x_range is second.figure().x_range


def test_the_plots_keep_their_own_x_axes_when_not_linked(haplotypes):
    haplotypes.link_x_axes = False
    first, second = haplotypes.areas
    assert first.x_range is None
    assert first.figure().x_range is not second.figure().x_range


def test_the_link_is_made_again_when_the_plots_are_redrawn(haplotypes):
    before = {area.x_range for area in haplotypes.areas}
    haplotypes.window_size = 25
    after = {area.x_range for area in haplotypes.areas}
    assert len(before) == len(after) == 1
    assert before != after  # a new window size starts unzoomed


def test_a_new_window_size_changes_the_windows(haplotypes):
    assert len(haplotypes.areas[0].data) == 2
    haplotypes.window_size = 25
    assert len(haplotypes.areas[0].data) == 4


def test_new_nodes_change_the_plots(haplotypes):
    haplotypes.nodes = [1, 2, 5]
    assert len(haplotypes.areas) == 3
    assert texts_of(haplotypes)[2] == "### Haplotype 2 (sample id 5)"


# Both plots


@pytest.mark.parametrize(
    ("make", "name", "value"),
    [
        (GNNBarPlot, "names", {"a": "A"}),
        (GNNBarPlot, "sample_sets", {"a": [0, 1], "b": [2, 3]}),
        (GNNBarPlot, "sort_order", "Descending"),
        (GNNBarPlot, "sorting", "Alpha"),
        (GNNBarPlot, "individual_names", {0: "x"}),
        (GNNHaplotypePlot, "names", {"a": "A"}),
        (GNNHaplotypePlot, "sample_sets", {"a": [0, 1], "b": [2, 3]}),
        (GNNHaplotypePlot, "nodes", [1]),
        (GNNHaplotypePlot, "window_size", 25),
        (GNNHaplotypePlot, "link_x_axes", False),
    ],
)
def test_every_option_alone_redraws_the_plot_once(make, name, value, small_ts):
    plot = make(ts=small_ts, sample_sets=SETS, names=NAMES)
    if make is GNNHaplotypePlot:
        plot.nodes = [0, 4]
    builds = count_builds(plot)
    setattr(plot, name, value)
    assert len(builds) == 1


def test_a_new_tree_sequence_redraws_the_plot_once(bars, small_ts):
    builds = count_builds(bars)
    bars.ts = small_ts.simplify([0, 1, 2, 3, 4, 5, 6, 7])
    assert len(builds) == 1


def test_several_parameters_are_applied_with_one_redraw(haplotypes):
    builds = count_builds(haplotypes)
    haplotypes.param.update(
        nodes=[1], window_size=25, link_x_axes=False, names={"a": "A"}
    )
    assert len(builds) == 1


def test_several_bar_parameters_are_applied_with_one_redraw(bars):
    builds = count_builds(bars)
    bars.param.update(
        sort_order="Descending",
        sorting="Alpha",
        names={"a": "Alpha", "b": "B"},
        individual_names={0: "x"},
    )
    assert len(builds) == 1


def test_the_plots_have_their_own_state(small_ts):
    first = GNNBarPlot(ts=small_ts, sample_sets=SETS, names=NAMES)
    second = GNNBarPlot(ts=small_ts, sample_sets={"a": [0, 1]})
    first.sorting = "Beta"
    assert second.sorting is None
    assert first.param.sorting.objects == ["", "Alpha", "Beta"]
    assert second.param.sorting.objects == ["", "a"]


def test_the_controls_of_the_haplotype_plot_are_widgets_of_its_options(
    haplotypes,
):
    controls = haplotypes.controls
    names = [getattr(w, "name", None) for w in controls]
    assert "Window size" in names
    assert "Link x-axes" in names
    controls.get_root()
    window = next(w for w in controls if w.name == "Window size")
    window.value = 25
    assert haplotypes.window_size == 25
    assert len(haplotypes.areas[0].data) == 4


def test_the_bar_data_agrees_with_tskit(ts):
    sample_sets = {key: ts.samples(population=key).tolist() for key in (0, 1)}
    names = {0: "first", 1: "second"}
    data = GNNBarPlot(ts=ts, sample_sets=sample_sets, names=names).data()
    focal = [node for nodes in sample_sets.values() for node in nodes]
    expected = ts.genealogical_nearest_neighbours(
        focal, list(sample_sets.values())
    )
    # Values, row labels (set name, node) and column labels all agree.
    np.testing.assert_allclose(data.to_numpy(), expected)
    assert data.index.get_level_values(1).tolist() == focal
    assert data.columns.tolist() == ["first", "second"]


# New colours alone restyle the drawing


def count_gnn_computations(monkeypatch):
    """Count the calls of the GNN computations from now on."""
    calls = []
    for name in ("gnn_samples", "gnn_haplotypes"):
        original = getattr(gnn_module, name)

        def counting(*args, _original=original, **kwargs):
            calls.append(1)
            return _original(*args, **kwargs)

        monkeypatch.setattr(gnn_module, name, counting)
    return calls


NEW_COLORS = {"Alpha": "#00ff00", "Beta": "#ffff00"}


def test_new_bar_colours_restyle_without_computing(bars, monkeypatch):
    old_bars, old_data = bars.bars, bars.bars.data
    builds = count_builds(bars)
    calls = count_gnn_computations(monkeypatch)
    bars.colors = NEW_COLORS
    assert builds == []
    assert calls == []
    assert bars.bars is old_bars
    assert bars.bars.data is old_data
    assert bars.bars.colors == NEW_COLORS


def test_new_haplotype_colours_restyle_without_computing(
    haplotypes, monkeypatch
):
    old_areas = list(haplotypes.areas)
    builds = count_builds(haplotypes)
    calls = count_gnn_computations(monkeypatch)
    haplotypes.colors = NEW_COLORS
    assert builds == []
    assert calls == []
    assert haplotypes.areas == old_areas
    for area in haplotypes.areas:
        assert area.colors == NEW_COLORS


def fills_of(widget):
    """Return the fill colour of each series of the figure shown.

    Returns:
        The label of each series in the legend mapped to its colour.
    """
    figure = widget.__panel__().object
    return {
        item.label.value: item.renderers[0].glyph.fill_color
        for legend in figure.legend
        for item in legend.items
    }


def test_the_new_colours_reach_the_figures(bars, haplotypes):
    bars.colors = NEW_COLORS
    haplotypes.colors = NEW_COLORS
    assert fills_of(bars.bars) == NEW_COLORS
    for area in haplotypes.areas:
        assert fills_of(area) == NEW_COLORS


def test_restyled_bars_keep_their_sort_and_their_selection(bars):
    bars.sorting = "Beta"
    bars.bars.highlighted = [0, 5]
    old_bars = bars.bars
    bars.colors = NEW_COLORS
    assert bars.bars is old_bars
    assert bars.bars.sort_by == "Beta"
    assert bars.bars.highlighted == [0, 5]


@pytest.mark.parametrize("make", [GNNBarPlot, GNNHaplotypePlot])
def test_colours_and_another_change_redraw_once(make, small_ts):
    plot = make(ts=small_ts, sample_sets=SETS, names=NAMES, colors=COLORS)
    if make is GNNHaplotypePlot:
        plot.nodes = [0, 4]
    builds = count_builds(plot)
    # Set "a" is now called "A" and "b" (no name) is labelled by its key.
    colors = {"A": "#00ff00", "b": "#ffff00"}
    plot.param.update(colors=colors, names={"a": "A"})
    assert len(builds) == 1
    widgets = [plot.bars] if make is GNNBarPlot else plot.areas
    for widget in widgets:
        assert widget.colors == colors


@pytest.mark.parametrize("make", [GNNBarPlot, GNNHaplotypePlot])
def test_colours_of_sets_that_are_not_plotted_change_nothing(make, small_ts):
    plot = make(ts=small_ts, sample_sets=SETS, names=NAMES, colors=COLORS)
    if make is GNNHaplotypePlot:
        plot.nodes = [0, 4]
    builds = count_builds(plot)
    plot.colors = {**COLORS, "Gamma": "#abcdef"}
    assert builds == []
    widgets = [plot.bars] if make is GNNBarPlot else plot.areas
    for widget in widgets:
        assert widget.colors == COLORS


def test_colours_given_while_a_message_is_shown_are_used_later(small_ts):
    plot = GNNBarPlot(ts=small_ts, names=NAMES)
    assert plot.bars is None
    plot.colors = COLORS  # nothing is drawn: nothing to restyle
    assert plot.bars is None
    plot.sample_sets = SETS
    assert plot.bars.colors == COLORS


def test_the_haplotype_plot_without_nodes_takes_colours_later(small_ts):
    plot = GNNHaplotypePlot(ts=small_ts, sample_sets=SETS, names=NAMES)
    assert plot.areas == []
    plot.colors = COLORS
    assert plot.areas == []
    plot.nodes = [0]
    assert plot.areas[0].colors == COLORS


@pytest.mark.parametrize("make", [GNNBarPlot, GNNHaplotypePlot])
def test_new_colours_with_two_sets_of_one_name_are_refused(make, small_ts):
    plot = make(ts=small_ts, sample_sets=SETS, names=NAMES)
    if make is GNNHaplotypePlot:
        plot.nodes = [0, 4]
    with pytest.raises(ValueError, match="Same"):
        plot.names = {"a": "Same", "b": "Same"}
    # The drawing is still the old one, but the colours are not given to
    # it as if the names were valid.
    with pytest.raises(ValueError, match="Same"):
        plot.colors = NEW_COLORS


@pytest.mark.parametrize("make", [GNNBarPlot, GNNHaplotypePlot])
def test_colours_are_not_given_to_a_drawing_that_failed_to_update(
    make, small_ts
):
    plot = make(ts=small_ts, sample_sets=SETS, names=NAMES, colors=COLORS)
    if make is GNNHaplotypePlot:
        plot.nodes = [0, 4]
    with pytest.raises(ValueError, match="sets must not overlap"):
        plot.sample_sets = {"a": [0, 1], "b": [1, 2]}
    # The old drawing is still there, but the colours are for the new sets.
    with pytest.raises(ValueError, match="sets must not overlap"):
        plot.colors = NEW_COLORS
    plot.sample_sets = SETS  # a valid drawing again
    widgets = [plot.bars] if make is GNNBarPlot else plot.areas
    for widget in widgets:
        assert widget.colors == NEW_COLORS
    builds = count_builds(plot)
    plot.colors = COLORS
    assert builds == []  # restyled again
