"""Tests for the structure plots, which need no datastore."""

import numpy as np
import pandas as pd
import panel as pn
import pytest

from tseda.compute import fst_matrix, gnn_mean
from tseda.plots import FstPlot, GNNClusterPlot
from tseda.widgets import Heatmap

SETS = {"b": [0, 1, 2, 3], "a": [4, 5, 6, 7]}
NAMES = {"b": "Beta", "a": "Alpha"}
PLOTS = [GNNClusterPlot, FstPlot]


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


@pytest.mark.parametrize("make", PLOTS)
def test_the_heatmap_shows_the_data_and_a_caption(make, small_ts):
    plot = make(ts=small_ts, sample_sets=SETS, names=NAMES)
    assert isinstance(plot.heatmap, Heatmap)
    pd.testing.assert_frame_equal(plot.heatmap.data, plot.data())
    caption = texts_of(plot)
    assert len(caption) == 1
    assert caption[0].startswith("**")
    assert "Lorem" not in caption[0]


def test_the_gnn_matrix_is_the_mean_gnn_with_sorted_rows(small_ts):
    plot = GNNClusterPlot(ts=small_ts, sample_sets=SETS, names=NAMES)
    expected = gnn_mean(small_ts, SETS)
    data = plot.data()
    # Rows are ordered by name, columns by the sample sets.
    assert data.index.tolist() == ["Alpha", "Beta"]
    assert data.columns.tolist() == ["Beta", "Alpha"]
    np.testing.assert_allclose(
        data.loc["Beta"].to_numpy(), expected.loc["b"].to_numpy()
    )
    np.testing.assert_allclose(
        data.loc["Alpha"].to_numpy(), expected.loc["a"].to_numpy()
    )
    assert not np.allclose(data.to_numpy(), 0)


def test_the_gnn_matrix_agrees_with_tskit(ts):
    sample_sets = {key: ts.samples(population=key).tolist() for key in (0, 1)}
    names = {0: "first", 1: "second"}
    data = GNNClusterPlot(ts=ts, sample_sets=sample_sets, names=names).data()
    focal = [n for nodes in sample_sets.values() for n in nodes]
    gnn = ts.genealogical_nearest_neighbours(focal, list(sample_sets.values()))
    first = len(sample_sets[0])
    np.testing.assert_allclose(data.loc["first"], gnn[:first].mean(axis=0))
    np.testing.assert_allclose(data.loc["second"], gnn[first:].mean(axis=0))


def test_the_fst_matrix_is_fst_in_the_order_of_the_sets(small_ts):
    plot = FstPlot(ts=small_ts, sample_sets=SETS, names=NAMES)
    expected = fst_matrix(small_ts, SETS)
    data = plot.data()
    assert data.index.tolist() == ["Beta", "Alpha"]
    assert data.columns.tolist() == ["Beta", "Alpha"]
    np.testing.assert_allclose(data.to_numpy(), expected.to_numpy())
    assert data.loc["Beta", "Alpha"] > 0


@pytest.mark.parametrize("make", PLOTS)
def test_a_set_without_a_name_is_labelled_by_its_key(make, small_ts):
    plot = make(
        ts=small_ts, sample_sets={"x": [0, 1, 2, 3], "y": [4, 5, 6, 7]}
    )
    assert set(plot.data().columns) == {"x", "y"}


@pytest.mark.parametrize("make", PLOTS)
def test_a_set_without_nodes_is_left_out(make, small_ts):
    plot = make(ts=small_ts, sample_sets={**SETS, "empty": []}, names=NAMES)
    assert plot.data().shape == (2, 2)
    assert set(plot.data().columns) == {"Alpha", "Beta"}


@pytest.mark.parametrize("make", PLOTS)
def test_fewer_than_two_sets_with_nodes_give_a_text_and_no_heatmap(
    make, small_ts
):
    for sample_sets in ({}, {"b": SETS["b"]}, {"b": SETS["b"], "empty": []}):
        plot = make(ts=small_ts, sample_sets=sample_sets)
        assert plot.heatmap is None
        assert len(texts_of(plot)) == 1
        assert "two sample sets" in texts_of(plot)[0]


@pytest.mark.parametrize("make", PLOTS)
def test_without_a_tree_sequence_there_is_a_text_and_no_heatmap(make):
    plot = make(sample_sets=SETS)
    assert plot.heatmap is None
    assert len(texts_of(plot)) == 1


@pytest.mark.parametrize("make", PLOTS)
def test_the_data_needs_a_tree_sequence_and_two_sets(make, small_ts):
    with pytest.raises(ValueError, match="two sample sets"):
        make(ts=small_ts, sample_sets={"b": SETS["b"]}).data()


@pytest.mark.parametrize("make", PLOTS)
def test_sets_with_the_same_name_are_refused(make, small_ts):
    with pytest.raises(ValueError, match="same name 'Same'"):
        make(ts=small_ts, sample_sets=SETS, names={"b": "Same", "a": "Same"})


@pytest.mark.parametrize("make", PLOTS)
def test_a_name_that_makes_two_sets_equal_is_refused_when_set(make, small_ts):
    plot = make(ts=small_ts, sample_sets=SETS, names=NAMES)
    with pytest.raises(ValueError, match="'b' and 'a' have the same name"):
        plot.names = {"b": "Same", "a": "Same"}


@pytest.mark.parametrize("make", PLOTS)
def test_equal_names_are_refused_also_when_nothing_would_be_drawn(make):
    with pytest.raises(ValueError, match="same name"):
        make(sample_sets=SETS, names={"b": "x", "a": "x"})


@pytest.mark.parametrize("make", PLOTS)
def test_a_set_without_nodes_may_have_the_name_of_another(make, small_ts):
    plot = make(
        ts=small_ts,
        sample_sets={**SETS, "empty": []},
        names={"b": "Same", "a": "Other", "empty": "Same"},
    )
    assert set(plot.data().columns) == {"Same", "Other"}


def test_sets_that_overlap_are_refused_by_the_gnn_plot(small_ts):
    with pytest.raises(ValueError, match="must not overlap"):
        GNNClusterPlot(
            ts=small_ts, sample_sets={"b": [0, 1, 2], "a": [2, 3, 4]}
        )


@pytest.mark.parametrize("make", PLOTS)
def test_a_new_name_redraws_the_heatmap(make, small_ts):
    plot = make(ts=small_ts, sample_sets=SETS, names=NAMES)
    old = plot.heatmap
    plot.names = {"b": "Renamed", "a": "Alpha"}
    assert plot.heatmap is not old
    assert "Renamed" in plot.heatmap.data.columns


@pytest.mark.parametrize("make", PLOTS)
def test_new_sets_redraw_the_heatmap_and_dropping_them_removes_it(
    make, small_ts
):
    plot = make(ts=small_ts, sample_sets=SETS, names=NAMES)
    plot.sample_sets = {"b": [0, 1], "a": [2, 3], "c": [4, 5]}
    assert plot.heatmap.data.shape == (3, 3)
    plot.sample_sets = {"b": [0, 1]}
    assert plot.heatmap is None
    assert not any(isinstance(w, Heatmap) for w in plot.__panel__())


@pytest.mark.parametrize("make", PLOTS)
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("names", {"b": "B"}),
        ("sample_sets", {"b": [0, 1], "a": [2, 3]}),
    ],
)
def test_every_option_alone_redraws_the_plot_once(make, name, value, small_ts):
    plot = make(ts=small_ts, sample_sets=SETS, names=NAMES)
    builds = count_builds(plot)
    setattr(plot, name, value)
    assert len(builds) == 1


@pytest.mark.parametrize("make", PLOTS)
def test_a_new_tree_sequence_redraws_the_plot_once(make, small_ts):
    plot = make(ts=small_ts, sample_sets=SETS, names=NAMES)
    builds = count_builds(plot)
    plot.ts = small_ts.simplify(list(range(8)))
    assert len(builds) == 1


@pytest.mark.parametrize("make", PLOTS)
def test_several_parameters_are_applied_with_one_redraw(make, small_ts):
    plot = make(ts=small_ts, sample_sets=SETS, names=NAMES)
    builds = count_builds(plot)
    plot.param.update(
        sample_sets={"b": [0, 1], "a": [2, 3]}, names={"b": "B", "a": "A"}
    )
    assert len(builds) == 1
