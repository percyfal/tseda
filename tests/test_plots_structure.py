"""Tests for the structure plots, which need no datastore."""

import numpy as np
import pandas as pd
import panel as pn
import pytest

from tseda.compute import cluster_matrix, fst_matrix, gnn_mean, zscore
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
    plot = GNNClusterPlot(
        ts=small_ts, sample_sets=SETS, names=NAMES, cluster=False
    )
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
    data = GNNClusterPlot(
        ts=ts, sample_sets=sample_sets, names=names, cluster=False
    ).data()
    focal = [n for nodes in sample_sets.values() for n in nodes]
    gnn = ts.genealogical_nearest_neighbours(focal, list(sample_sets.values()))
    first = len(sample_sets[0])
    np.testing.assert_allclose(data.loc["first"], gnn[:first].mean(axis=0))
    np.testing.assert_allclose(data.loc["second"], gnn[first:].mean(axis=0))


def test_the_fst_matrix_is_fst_in_the_order_of_the_sets(small_ts):
    plot = FstPlot(ts=small_ts, sample_sets=SETS, names=NAMES, cluster=False)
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


# Four of the populations of the test file: the GNN rows differ.
FOUR = {0: "CEU", 1: "CHB", 2: "YRI", 3: "chimp"}


@pytest.fixture
def four_sets(ts):
    return {key: ts.samples(population=key).tolist() for key in FOUR}


def raw_gnn(ts, sample_sets):
    """The mean GNN in the order of the sets, labelled by their names."""
    table = gnn_mean(ts, sample_sets)
    table.index = table.columns = [FOUR[key] for key in sample_sets]
    return table


def test_the_gnn_sets_are_in_the_order_of_the_clustering(ts, four_sets):
    plot = GNNClusterPlot(ts=ts, sample_sets=four_sets, names=FOUR)
    raw = raw_gnn(ts, four_sets)
    result = cluster_matrix(raw)
    expected = raw.iloc[result.order, result.order]
    pd.testing.assert_frame_equal(plot.data(), expected)
    pd.testing.assert_frame_equal(plot.heatmap.dendrogram, result.segments)


def test_the_clusters_are_not_the_order_by_name(ts, four_sets):
    plot = GNNClusterPlot(ts=ts, sample_sets=four_sets, names=FOUR)
    unclustered = GNNClusterPlot(
        ts=ts, sample_sets=four_sets, names=FOUR, cluster=False
    )
    assert unclustered.data().index.tolist() == sorted(FOUR.values())
    assert plot.data().index.tolist() != unclustered.data().index.tolist()
    assert plot.data().index.tolist() == plot.data().columns.tolist()


def test_the_fst_sets_are_in_the_order_of_the_clustering(ts, four_sets):
    plot = FstPlot(ts=ts, sample_sets=four_sets, names=FOUR)
    raw = fst_matrix(ts, four_sets)
    raw.index = raw.columns = list(FOUR.values())
    result = cluster_matrix(raw, precomputed=True)
    pd.testing.assert_frame_equal(
        plot.data(), raw.iloc[result.order, result.order]
    )
    pd.testing.assert_frame_equal(plot.heatmap.dendrogram, result.segments)


@pytest.mark.parametrize("make", PLOTS)
def test_without_clustering_there_is_no_dendrogram(make, ts, four_sets):
    plot = make(ts=ts, sample_sets=four_sets, names=FOUR)
    assert plot.heatmap.dendrogram is not None
    plot.cluster = False
    assert plot.heatmap.dendrogram is None


@pytest.mark.parametrize("make", PLOTS)
def test_two_sets_can_be_clustered(make, small_ts):
    plot = make(ts=small_ts, sample_sets=SETS, names=NAMES)
    assert len(plot.heatmap.dendrogram) == 3
    assert sorted(plot.data().index) == ["Alpha", "Beta"]


def test_the_columns_are_z_scores_with_the_option(ts, four_sets):
    plot = GNNClusterPlot(
        ts=ts, sample_sets=four_sets, names=FOUR, zscore=True
    )
    data = plot.data()
    assert data.mean().abs().max() < 1e-9
    assert np.allclose(data.std(ddof=0), 1.0)
    assert plot.heatmap.clabel == "Z-score"


def test_the_z_scores_are_clustered_not_the_proportions(ts, four_sets):
    plot = GNNClusterPlot(
        ts=ts, sample_sets=four_sets, names=FOUR, zscore=True
    )
    scored = zscore(raw_gnn(ts, four_sets))
    result = cluster_matrix(scored)
    pd.testing.assert_frame_equal(
        plot.data(), scored.iloc[result.order, result.order]
    )


def test_the_proportions_have_no_colour_bar_title(ts, four_sets):
    plot = GNNClusterPlot(ts=ts, sample_sets=four_sets, names=FOUR)
    assert plot.heatmap.clabel == ""


@pytest.mark.parametrize(
    ("make", "change"),
    [
        (GNNClusterPlot, {"cluster": False}),
        (GNNClusterPlot, {"zscore": True}),
        (FstPlot, {"cluster": False}),
    ],
)
def test_a_new_option_redraws_the_plot_once(make, change, small_ts):
    plot = make(ts=small_ts, sample_sets=SETS, names=NAMES)
    builds = count_builds(plot)
    plot.param.update(**change)
    assert len(builds) == 1


def test_the_height_reaches_the_heatmap_with_a_dendrogram(small_ts):
    plot = GNNClusterPlot(ts=small_ts, sample_sets=SETS, names=NAMES)
    builds = count_builds(plot)
    plot.height = 220
    assert plot.heatmap.height == 220
    assert builds == []  # resized, not computed again


def test_the_caption_tells_about_the_options(small_ts):
    plot = GNNClusterPlot(ts=small_ts, sample_sets=SETS, names=NAMES)
    assert "dendrogram" in texts_of(plot)[0]
    assert "Kelleher" not in texts_of(plot)[0]
    plot.zscore = True
    assert "Kelleher et al. (2019)" in texts_of(plot)[0]
    plot.param.update(cluster=False, zscore=False)
    assert "dendrogram" not in texts_of(plot)[0]


def test_the_caption_claims_no_clustering_when_it_is_off(small_ts):
    plot = GNNClusterPlot(
        ts=small_ts, sample_sets=SETS, names=NAMES, zscore=True, cluster=False
    )
    text = texts_of(plot)[0]
    assert "Z-score of its own values" in text
    assert "clustered" not in text
    assert "dendrogram" not in text
    plot.cluster = True
    assert "rows are clustered on the Z-scores" in texts_of(plot)[0]


def test_the_fst_caption_tells_about_the_clustering(small_ts):
    plot = FstPlot(ts=small_ts, sample_sets=SETS, names=NAMES)
    assert "dendrogram" in texts_of(plot)[0]
    plot.cluster = False
    assert "dendrogram" not in texts_of(plot)[0]


def widgets_of(plot):
    return {
        w.name: w for w in plot.controls.select(pn.widgets.Widget) if w.name
    }


def test_the_controls_of_the_gnn_plot_drive_the_options(small_ts):
    plot = GNNClusterPlot(ts=small_ts, sample_sets=SETS, names=NAMES)
    widgets = widgets_of(plot)
    assert set(widgets) == {"Cluster", "Zscore"}
    widgets["Zscore"].value = True
    assert plot.zscore is True
    widgets["Cluster"].value = False
    assert plot.cluster is False


def test_the_controls_of_the_fst_plot_hold_the_clustering_only(small_ts):
    plot = FstPlot(ts=small_ts, sample_sets=SETS, names=NAMES)
    widgets = widgets_of(plot)
    assert set(widgets) == {"Cluster"}
    widgets["Cluster"].value = False
    assert plot.cluster is False


def test_the_fst_plot_draws_negative_estimates_and_keeps_their_values(
    small_ts, monkeypatch
):
    labels = ["b", "a", "c"]
    table = pd.DataFrame(
        [[0.0, -0.2, -0.2], [-0.2, 0.0, -0.2], [-0.2, -0.2, 0.0]],
        index=labels,
        columns=labels,
    )
    monkeypatch.setattr(
        "tseda.plots.structure.fst_matrix",
        lambda ts, sample_sets: table.copy(),
    )
    sets = {"b": [0, 1], "a": [2, 3], "c": [4, 5]}
    plot = FstPlot(ts=small_ts, sample_sets=sets)
    assert plot.heatmap.dendrogram is not None
    assert plot.data().to_numpy().min() == -0.2
