"""Tests for the PCA plot, which needs no datastore."""

import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import pytest

from tseda.compute import sample_pca
from tseda.plots import PCAPlot
from tseda.widgets import Scatter

SETS = {"b": [4, 5, 6, 7], "a": [0, 1, 2, 3]}
NAMES = {"b": "Beta", "a": "Alpha"}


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


def test_the_data_are_the_scores_of_the_samples_named_by_set(small_ts):
    plot = PCAPlot(ts=small_ts, sample_sets=SETS, names=NAMES)
    data = plot.data()
    expected, _, _ = sample_pca(
        small_ts, {"Beta": SETS["b"], "Alpha": SETS["a"]}
    )
    assert data.index.tolist() == [4, 5, 6, 7, 0, 1, 2, 3]
    assert data["set"].tolist() == ["Beta"] * 4 + ["Alpha"] * 4
    pd.testing.assert_frame_equal(data[expected.columns], expected)
    assert data["node"].tolist() == data.index.tolist()


def test_individuals_are_minus_one_without_individuals(small_ts):
    assert (
        PCAPlot(ts=small_ts, sample_sets=SETS).data()["individual"].tolist()
        == [-1] * 8
    )


def test_the_individual_of_a_node_is_shown(small_ts):
    tables = small_ts.dump_tables()
    for _ in range(4):
        tables.individuals.add_row()
    nodes = tables.nodes.copy()
    tables.nodes.clear()
    for i, node in enumerate(nodes):
        owner = i // 2 if i < 8 else -1
        tables.nodes.append(node.replace(individual=owner))
    ts = tables.tree_sequence()
    data = PCAPlot(ts=ts, sample_sets=SETS).data()
    assert data["individual"].tolist() == [2, 2, 3, 3, 0, 0, 1, 1]


def test_the_scatter_shows_the_first_two_components_with_a_caption(small_ts):
    plot = PCAPlot(ts=small_ts, sample_sets=SETS, names=NAMES)
    assert isinstance(plot.scatter, Scatter)
    assert (plot.scatter.x, plot.scatter.y) == ("PC1", "PC2")
    assert plot.scatter.group == "set"
    pd.testing.assert_frame_equal(plot.scatter.data, plot.data())
    caption = texts_of(plot)
    assert len(caption) == 1
    assert caption[0].startswith("**PCA**")
    assert "Variance explained: PC1 (" in caption[0]
    assert "Eigenvalues" not in caption[0]
    assert "Lorem" not in caption[0]


def test_the_scatter_has_one_group_per_set_in_the_order_given(small_ts):
    plot = PCAPlot(ts=small_ts, sample_sets=SETS, names=NAMES)
    assert list(plot.scatter.scatter().keys()) == ["Beta", "Alpha"]


def test_colours_are_given_by_the_name_of_the_set(small_ts):
    plot = PCAPlot(
        ts=small_ts,
        sample_sets=SETS,
        names=NAMES,
        colors={"Alpha": "#ff0000"},
    )
    overlay = plot.scatter.scatter()
    assert overlay["Alpha"].opts.get().kwargs["color"] == "#ff0000"


def test_the_components_on_the_axes_can_be_chosen(small_ts):
    plot = PCAPlot(ts=small_ts, sample_sets=SETS)
    plot.param.update(x_component=3, y_component=1)
    assert (plot.scatter.x, plot.scatter.y) == ("PC3", "PC1")


def test_a_component_that_is_not_computed_gives_a_text(small_ts):
    plot = PCAPlot(ts=small_ts, sample_sets=SETS)
    plot.param.update(num_components=2, y_component=4)
    assert plot.scatter is None
    assert "Choose components up to 2" in texts_of(plot)[0]
    plot.y_component = 2
    assert plot.scatter is not None


def test_more_components_than_samples_are_reduced(small_ts):
    sets = {"a": [0, 1, 2]}
    plot = PCAPlot(ts=small_ts, sample_sets=sets, num_components=6)
    assert [c for c in plot.data().columns if c.startswith("PC")] == [
        "PC1",
        "PC2",
    ]


def test_centring_changes_the_scores(small_ts):
    centred = PCAPlot(ts=small_ts, sample_sets=SETS).data()
    plot = PCAPlot(ts=small_ts, sample_sets=SETS, centre=False)
    assert not np.allclose(centred["PC1"], plot.data()["PC1"])


def test_a_set_without_nodes_is_left_out(small_ts):
    plot = PCAPlot(ts=small_ts, sample_sets={**SETS, "c": []})
    assert plot.data()["set"].unique().tolist() == ["b", "a"]


@pytest.mark.parametrize(
    "sets", [{}, {"a": []}, {"a": [0]}, {"a": [0], "b": [1]}]
)
def test_fewer_than_three_samples_give_a_text_and_no_scatter(small_ts, sets):
    plot = PCAPlot(ts=small_ts, sample_sets=sets)
    assert plot.scatter is None
    assert texts_of(plot) == [
        "**Give sample sets with at least three samples to see this plot.**"
    ]


def test_without_a_tree_sequence_there_is_a_text_and_no_scatter():
    plot = PCAPlot(sample_sets=SETS)
    assert plot.scatter is None
    assert len(texts_of(plot)) == 1
    with pytest.raises(ValueError, match="tree sequence"):
        plot.data()


def test_sets_that_overlap_are_refused(small_ts):
    with pytest.raises(ValueError, match="only one sample set"):
        PCAPlot(ts=small_ts, sample_sets={"a": [0, 1, 2], "b": [2, 3]})


def test_sets_with_the_same_name_are_refused(small_ts):
    with pytest.raises(ValueError, match="same name"):
        PCAPlot(ts=small_ts, sample_sets=SETS, names={"a": "X", "b": "X"})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("centre", False),
        ("num_components", 3),
        ("x_component", 2),
        ("y_component", 3),
        ("names", NAMES),
        ("sample_sets", {"a": [0, 1, 2, 3]}),
    ],
)
def test_every_option_alone_redraws_the_plot_once(name, value, small_ts):
    plot = PCAPlot(ts=small_ts, sample_sets=SETS)
    builds = count_builds(plot)
    setattr(plot, name, value)
    assert len(builds) == 1


def test_several_parameters_are_applied_with_one_redraw(small_ts):
    plot = PCAPlot(ts=small_ts, sample_sets=SETS)
    builds = count_builds(plot)
    plot.param.update(centre=False, x_component=2, y_component=3)
    assert len(builds) == 1
    assert (plot.scatter.x, plot.scatter.y) == ("PC2", "PC3")


def test_the_controls_edit_the_options(small_ts):
    plot = PCAPlot(ts=small_ts, sample_sets=SETS)
    labels = {w.name: w for w in plot.controls}
    assert set(labels) == {
        "Centre",
        "Components",
        "x component",
        "y component",
    }
    labels["x component"].value = 3
    assert plot.x_component == 3
    assert plot.scatter.x == "PC3"


def test_the_axis_labels_give_the_variance_explained(small_ts):
    plot = PCAPlot(ts=small_ts, sample_sets=SETS)
    _, _, explained = sample_pca(small_ts, SETS)
    assert plot.scatter.xlabel == f"PC1 ({100 * explained[0]:.1f}%)"
    assert plot.scatter.ylabel == f"PC2 ({100 * explained[1]:.1f}%)"
    plot.param.update(x_component=3, y_component=1)
    assert plot.scatter.xlabel == f"PC3 ({100 * explained[2]:.1f}%)"
    assert plot.scatter.ylabel == f"PC1 ({100 * explained[0]:.1f}%)"


def test_the_caption_lists_the_variance_of_every_component(small_ts):
    plot = PCAPlot(ts=small_ts, sample_sets=SETS)
    _, _, explained = sample_pca(small_ts, SETS)
    expected = ", ".join(
        f"PC{i + 1} ({100 * value:.1f}%)" for i, value in enumerate(explained)
    )
    assert f"Variance explained: {expected}." in texts_of(plot)[0]


def test_the_figure_axis_titles_show_the_labels(small_ts):
    plot = PCAPlot(ts=small_ts, sample_sets=SETS)
    figure = hv.renderer("bokeh").get_plot(plot.scatter.scatter()).state
    assert figure.xaxis[0].axis_label == plot.scatter.xlabel
    assert figure.yaxis[0].axis_label == plot.scatter.ylabel


NEW_COLORS = {"Alpha": "#00ff00", "Beta": "#ffff00"}


def test_new_colours_restyle_the_scatter_without_computing(
    small_ts, monkeypatch
):
    plot = PCAPlot(ts=small_ts, sample_sets=SETS, names=NAMES)
    old_scatter, old_data = plot.scatter, plot.scatter.data
    builds = count_builds(plot)
    computed = []
    original = plot._pca
    monkeypatch.setattr(plot, "_pca", lambda: computed.append(1) or original())
    plot.colors = NEW_COLORS
    assert builds == []
    assert computed == []
    assert plot.scatter is old_scatter
    assert plot.scatter.data is old_data
    assert plot.scatter.colors == NEW_COLORS


def test_the_new_colours_reach_the_figure(small_ts):
    plot = PCAPlot(ts=small_ts, sample_sets=SETS, names=NAMES)
    plot.colors = NEW_COLORS
    overlay = plot.scatter.scatter()
    for name, color in NEW_COLORS.items():
        assert overlay[name].opts.get().kwargs["color"] == color


def test_colours_and_another_change_redraw_once(small_ts):
    plot = PCAPlot(ts=small_ts, sample_sets=SETS, names=NAMES)
    builds = count_builds(plot)
    plot.param.update(colors=NEW_COLORS, centre=False)
    assert len(builds) == 1
    assert plot.scatter.colors == NEW_COLORS


def test_colours_given_while_a_message_is_shown_are_used_later(small_ts):
    plot = PCAPlot(ts=small_ts, names=NAMES)
    assert plot.scatter is None
    plot.colors = NEW_COLORS  # nothing is drawn: nothing to restyle
    assert plot.scatter is None
    plot.sample_sets = SETS
    assert plot.scatter.colors == NEW_COLORS


def test_new_colours_with_two_sets_of_one_name_are_refused(small_ts):
    plot = PCAPlot(ts=small_ts, sample_sets=SETS, names=NAMES)
    with pytest.raises(ValueError, match="Same"):
        plot.names = {"a": "Same", "b": "Same"}
    # The old drawing is still there, but it is not given the colours.
    with pytest.raises(ValueError, match="Same"):
        plot.colors = NEW_COLORS
