"""Tests for tseda.compute.structure."""

import numpy as np
import pytest
import tskit

from tseda.compute import (
    fst_matrix,
    gnn_haplotypes,
    gnn_mean,
    gnn_samples,
)


@pytest.fixture
def disjoint_sets():
    """Three non-overlapping sets covering all 8 samples of `small_ts`."""
    return {"x": [0, 1, 2, 3], "y": [4, 5], "z": [6, 7]}


def test_gnn_mean_of_clades_is_the_identity(small_ts, disjoint_sets):
    # Each set is a clade of the balanced tree, so the nearest neighbours
    # of every sample are in its own set.
    df = gnn_mean(small_ts, disjoint_sets)
    np.testing.assert_allclose(df.to_numpy(), np.eye(3))
    assert df.index.tolist() == ["x", "y", "z"]
    assert df.columns.tolist() == ["x", "y", "z"]


def test_gnn_mean_rows_are_focal_sets_columns_are_reference_sets():
    # Siblings (0, 1) and (2, 3) are split between the two sets, so every
    # sample's nearest neighbour is in the other set.
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    df = gnn_mean(ts, {"a": [0, 2], "b": [1, 3]})
    assert df.to_numpy().tolist() == [[0.0, 1.0], [1.0, 0.0]]


def test_gnn_mean_matches_tskit_for_mixed_sets(small_ts):
    sets = {"x": [0, 2, 4], "y": [1, 6], "z": [3, 5, 7]}
    df = gnn_mean(small_ts, sets)
    focal = [node for nodes in sets.values() for node in nodes]
    gnn = small_ts.genealogical_nearest_neighbours(focal, list(sets.values()))
    expected = np.vstack([gnn[0:3].mean(0), gnn[3:5].mean(0), gnn[5:].mean(0)])
    np.testing.assert_allclose(df.to_numpy(), expected)
    np.testing.assert_allclose(df.sum(axis=1), 1.0)


def test_gnn_mean_single_sample_has_no_neighbour():
    # With one sample in total, tskit cannot assign a nearest neighbour,
    # so the row sums to 0 instead of 1.
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    df = gnn_mean(ts, {"a": [0]})
    assert df.to_numpy().tolist() == [[0.0]]


def test_gnn_mean_keeps_the_order_and_type_of_the_keys(small_ts):
    sets = {2: [0, 1], (1, "b"): [2, 3], "last": [4, 5, 6, 7]}
    df = gnn_mean(small_ts, sets)
    assert df.index.tolist() == [2, (1, "b"), "last"]
    assert df.columns.tolist() == [2, (1, "b"), "last"]


@pytest.mark.parametrize("mode", ["site", "branch"])
def test_fst_matrix_matches_tskit(small_ts, disjoint_sets, mode):
    df = fst_matrix(small_ts, disjoint_sets, mode=mode)
    sets = list(disjoint_sets.values())
    for i, a in enumerate(disjoint_sets):
        for j, b in enumerate(disjoint_sets):
            expected = small_ts.Fst(sets, indexes=[(i, j)], mode=mode)
            np.testing.assert_allclose(df.loc[a, b], expected[0])
    assert df.index.tolist() == df.columns.tolist() == ["x", "y", "z"]


def test_fst_matrix_is_symmetric(small_ts, disjoint_sets):
    values = fst_matrix(small_ts, disjoint_sets).to_numpy()
    np.testing.assert_allclose(values, values.T)
    assert np.any(values[~np.eye(3, dtype=bool)] > 0)


def test_fst_matrix_diagonal_is_zero_or_missing(small_ts, disjoint_sets):
    # A set compared with itself has Fst 0, or NaN (0 / 0) when it has
    # no variation of its own: here "y" and "z" carry no mutations.
    diagonal = np.diag(fst_matrix(small_ts, disjoint_sets).to_numpy())
    assert diagonal[0] == 0
    assert np.isnan(diagonal[1:]).all()


def test_fst_matrix_mode_is_forwarded(small_ts, disjoint_sets):
    site = fst_matrix(small_ts, disjoint_sets, mode="site")
    branch = fst_matrix(small_ts, disjoint_sets, mode="branch")
    assert not np.allclose(site.to_numpy(), branch.to_numpy())


@pytest.mark.parametrize(
    ("sets", "message"),
    [
        ({"a": [0, 1, 2], "b": [2, 3]}, "both sample sets 'a' and 'b'"),
        ({"a": [0, 1, 1], "b": [2, 3]}, "more than once in sample set 'a'"),
    ],
)
def test_gnn_mean_rejects_overlapping_sets(small_ts, sets, message):
    with pytest.raises(ValueError, match=message):
        gnn_mean(small_ts, sets)


def test_fst_matrix_allows_overlapping_sets(small_ts):
    # tskit defines Fst for overlapping sets, so they are not rejected.
    sets = {"a": [0, 1, 2], "b": [2, 3]}
    df = fst_matrix(small_ts, sets, mode="branch")
    expected = small_ts.Fst(
        list(sets.values()), indexes=[(0, 1)], mode="branch"
    )
    np.testing.assert_allclose(df.loc["a", "b"], expected[0])


@pytest.mark.parametrize("function", [gnn_mean, fst_matrix])
@pytest.mark.parametrize(
    ("sets", "message"),
    [({}, "At least one sample set"), ({"a": []}, "is empty")],
)
def test_empty_input_raises(small_ts, function, sets, message):
    with pytest.raises(ValueError, match=message):
        function(small_ts, sets)


ODD_KEYS = [
    [None, 1],
    [9007199254740993, 0.5],
    [(1, 2), (3, 4)],
]


@pytest.mark.parametrize("keys", ODD_KEYS)
@pytest.mark.parametrize("function", [gnn_mean, fst_matrix])
def test_keys_are_kept_as_given(small_ts, function, keys):
    sets = dict(zip(keys, ([0, 1, 2, 3], [4, 5, 6, 7]), strict=True))
    df = function(small_ts, sets)
    assert df.index.tolist() == keys
    assert df.columns.tolist() == keys
    # Each key can be looked up (a tuple key is not read as a multi-index).
    assert df.index.get_loc(keys[1]) == 1
    assert df.columns.get_loc(keys[0]) == 0


def test_gnn_samples_matches_tskit(small_ts):
    sets = {"x": [0, 2, 4], "y": [1, 6], "z": [3, 5, 7]}
    df = gnn_samples(small_ts, sets)
    focal = [0, 2, 4, 1, 6, 3, 5, 7]
    expected = small_ts.genealogical_nearest_neighbours(
        focal, list(sets.values())
    )
    np.testing.assert_allclose(df.to_numpy(), expected)
    assert df.index.tolist() == focal
    assert df.index.name == "sample"
    assert df.columns.tolist() == ["x", "y", "z"]


def test_gnn_samples_averages_to_gnn_mean(small_ts):
    sets = {"x": [0, 2, 4], "y": [1, 6], "z": [3, 5, 7]}
    per_sample = gnn_samples(small_ts, sets)
    mean = gnn_mean(small_ts, sets)
    for key, nodes in sets.items():
        np.testing.assert_allclose(
            per_sample.loc[nodes].mean(axis=0), mean.loc[key]
        )


def test_gnn_samples_keeps_the_type_of_the_keys(small_ts):
    sets = {2: [0, 1], (1, "b"): [2, 3], "last": [4, 5, 6, 7]}
    df = gnn_samples(small_ts, sets)
    assert df.columns.tolist() == [2, (1, "b"), "last"]


@pytest.mark.parametrize(
    ("sets", "message"),
    [
        ({}, "At least one"),
        ({"a": []}, "empty"),
        ({"a": [0, 1], "b": [1, 2]}, "must not overlap"),
        ({"a": [0, 0]}, "more than once"),
    ],
)
def test_gnn_samples_rejects_bad_sample_sets(small_ts, sets, message):
    with pytest.raises(ValueError, match=message):
        gnn_samples(small_ts, sets)


@pytest.fixture
def two_trees():
    """Two different 4-leaf trees side by side, each spanning 50."""
    balanced = tskit.Tree.generate_balanced(4, span=50).tree_sequence
    comb = tskit.Tree.generate_comb(4, span=50).tree_sequence
    return balanced, comb, balanced.concatenate(comb)


def test_gnn_haplotypes_windows_match_tskit_per_tree(two_trees):
    balanced, comb, ts = two_trees
    sets = {"a": [0, 1], "b": [2, 3]}
    df = gnn_haplotypes(ts, [0, 2], sets, [0, 50, 100])
    for window, tree_ts in enumerate([balanced, comb]):
        expected = tree_ts.genealogical_nearest_neighbours(
            [0, 2], [[0, 1], [2, 3]]
        )
        rows = df.iloc[[window, 2 + window]]
        np.testing.assert_allclose(rows.to_numpy(), expected)


def test_gnn_haplotypes_index_and_columns(two_trees):
    ts = two_trees[2]
    df = gnn_haplotypes(ts, [3, 1], {"a": [0, 1], 7: [2, 3]}, [0, 50, 100])
    assert df.index.names == ["node", "start", "end"]
    assert df.index.tolist() == [
        (3, 0.0, 50.0),
        (3, 50.0, 100.0),
        (1, 0.0, 50.0),
        (1, 50.0, 100.0),
    ]
    assert df.columns.tolist() == ["a", 7]


def test_gnn_haplotypes_single_window_matches_tskit():
    ts = tskit.Tree.generate_balanced(8).tree_sequence
    sets = {"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]}
    df = gnn_haplotypes(ts, [0, 5], sets)
    expected = ts.genealogical_nearest_neighbours(
        [0, 5], [[0, 1, 2, 3], [4, 5, 6, 7]]
    )
    np.testing.assert_allclose(df.to_numpy(), expected)
    assert df.index.get_level_values("end").tolist() == [1.0, 1.0]


def test_gnn_haplotypes_focal_node_outside_the_sets():
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    df = gnn_haplotypes(ts, [3], {"a": [0, 1], "b": [2]})
    # Node 3 is not in a set; its closest relatives are in "b" (node 2).
    assert df.to_numpy().tolist() == [[0.0, 1.0]]


def test_gnn_haplotypes_isolated_node_is_nan():
    # Nodes 0-6 form the tree; node 7 is a sample with no edges.
    tables = tskit.Tree.generate_balanced(4).tree_sequence.dump_tables()
    tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    ts = tables.tree_sequence()
    df = gnn_haplotypes(ts, [7], {"a": [0, 1], "b": [2, 3]})
    assert df.isna().all(axis=None)


@pytest.mark.parametrize(
    ("nodes", "sets", "windows", "match"),
    [
        ([], {"a": [0], "b": [1]}, None, "focal node"),
        ([0], {}, None, "sample set"),
        ([0], {"a": [0, 1], "b": [1]}, None, "must not overlap"),
        ([0], {"a": [0], "b": [1]}, [0, 5], "Windows must be"),
    ],
)
def test_gnn_haplotypes_rejects_bad_input(nodes, sets, windows, match):
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    with pytest.raises(ValueError, match=match):
        gnn_haplotypes(ts, nodes, sets, windows)


def test_gnn_haplotypes_with_negative_node_times():
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    tables = ts.dump_tables()
    tables.nodes.time = tables.nodes.time - 10
    shifted = tables.tree_sequence()
    sets = {"a": [0, 1], "b": [2, 3]}
    df = gnn_haplotypes(shifted, [0], sets)
    expected = shifted.genealogical_nearest_neighbours([0], [[0, 1], [2, 3]])
    assert expected.tolist() == [[1.0, 0.0]]
    np.testing.assert_allclose(df.to_numpy(), expected)
