"""Tests for the topology weights."""

import numpy as np
import pytest
import tskit

from tseda.compute import topology_weights

SETS = {"A": [0], "B": [1], "C": [2], "D": [3]}
AB, AC, AD = "((A,B),C,D)", "((A,C),B,D)", "(A,(B,C),D)"


def five_sample_ts():
    """Five samples, one tree of length 1: ((0,1),(2,(3,4))), nodes 5 to 8."""
    tables = tskit.TableCollection(sequence_length=1)
    for _ in range(5):
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    for time in (1, 1, 2, 3):
        tables.nodes.add_row(time=time)
    for parent, child in [(5, 3), (5, 4), (6, 0), (6, 1), (7, 2), (7, 5)]:
        tables.edges.add_row(0, 1, parent, child)
    tables.edges.add_row(0, 1, 8, 6)
    tables.edges.add_row(0, 1, 8, 7)
    tables.sort()
    return tables.tree_sequence()


def test_each_tree_has_the_weight_of_its_topology(three_tree_ts):
    weights = topology_weights(three_tree_ts, SETS, windows=3)
    assert list(weights.columns) == [AB, AC, AD]
    assert weights.to_numpy().tolist() == [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]


def test_the_trees_of_a_window_are_weighted_by_the_length_they_cover(
    three_tree_ts,
):
    # Window [0, 75): tree 1 covers 50 and tree 2 covers 25.
    weights = topology_weights(three_tree_ts, SETS, windows=[0, 75, 150])
    assert weights.to_numpy().tolist() == [
        [pytest.approx(2 / 3), pytest.approx(1 / 3), 0.0],
        [0.0, pytest.approx(1 / 3), pytest.approx(2 / 3)],
    ]
    assert weights.index.tolist() == [0.0, 75.0]


def test_no_windows_gives_one_row_for_the_whole_sequence(three_tree_ts):
    weights = topology_weights(three_tree_ts, SETS)
    assert weights.iloc[0].tolist() == [pytest.approx(1 / 3)] * 3


def test_a_sample_set_with_two_samples_splits_the_weight():
    # Tree ((0,1),(2,(3,4))); A = {0, 3}, B = {2}, C = {1}, D = {4}.
    # Taking 0 gives ((A,C),B,D), taking 3 gives (A,(B,C),D).
    ts = five_sample_ts()
    sets = {"A": [0, 3], "B": [2], "C": [1], "D": [4]}
    weights = topology_weights(ts, sets)
    assert weights.iloc[0].to_dict() == {AB: 0.0, AC: 0.5, AD: 0.5}


def test_the_weights_of_a_window_sum_to_one(three_tree_ts):
    weights = topology_weights(three_tree_ts, SETS, windows=[0, 40, 150])
    assert np.allclose(weights.sum(axis=1), 1.0)


def test_five_sample_sets_have_fifteen_topologies():
    ts = tskit.Tree.generate_comb(5).tree_sequence
    sets = {name: [i] for i, name in enumerate("ABCDE")}
    weights = topology_weights(ts, sets)
    assert weights.shape == (1, 15)
    assert weights.iloc[0].max() == 1.0
    assert weights.columns[0] == "(((A,B),C),D,E)"


def test_a_rooted_comb_gives_the_unrooted_topology():
    # The comb (((A,B),C),D) is the unrooted topology AB|CD.
    ts = tskit.Tree.generate_comb(4).tree_sequence
    weights = topology_weights(ts, SETS)
    assert weights.iloc[0].to_dict() == {AB: 1.0, AC: 0.0, AD: 0.0}


def test_a_node_with_more_than_two_children_is_unresolved():
    ts = tskit.Tree.generate_star(4).tree_sequence
    weights = topology_weights(ts, SETS)
    assert weights.iloc[0].to_dict() == {
        AB: 0.0,
        AC: 0.0,
        AD: 0.0,
        "unresolved": 1.0,
    }


def test_the_unresolved_column_is_left_out_when_all_trees_resolve(
    three_tree_ts,
):
    assert "unresolved" not in topology_weights(three_tree_ts, SETS)


def test_the_columns_use_the_names_of_the_sets(three_tree_ts):
    sets = {"CEU": [0], "CHB": [1], "YRI": [2], "gorilla": [3]}
    weights = topology_weights(three_tree_ts, sets, windows=3)
    assert weights.columns[0] == "((CEU,CHB),YRI,gorilla)"


@pytest.fixture
def count_trees(monkeypatch):
    """Count the trees whose topologies are counted."""
    calls = []
    original = tskit.Tree.count_topologies

    def counting(self, sample_sets=None):
        calls.append(self.index)
        return original(self, sample_sets)

    monkeypatch.setattr(tskit.Tree, "count_topologies", counting)
    return calls


def test_a_window_counts_at_most_trees_per_window_trees(
    three_tree_ts, count_trees
):
    topology_weights(three_tree_ts, SETS, trees_per_window=2)
    assert len(count_trees) <= 2


def test_all_trees_of_a_window_are_counted_when_there_are_few(
    three_tree_ts, count_trees
):
    topology_weights(three_tree_ts, SETS, trees_per_window=3)
    assert sorted(count_trees) == [0, 1, 2]


def test_a_sampled_window_is_weighted_by_where_the_positions_fall(
    three_tree_ts,
):
    # Two positions, 37.5 and 112.5: the trees 0 and 2 get weight 1 each.
    weights = topology_weights(three_tree_ts, SETS, trees_per_window=2)
    assert weights.iloc[0].tolist() == [0.5, 0.0, 0.5]


def test_a_tree_that_serves_two_windows_is_counted_once(
    three_tree_ts, count_trees
):
    topology_weights(three_tree_ts, SETS, windows=[0, 60, 150])
    assert sorted(count_trees) == [0, 1, 2]


@pytest.mark.parametrize("count", [0, 1, 2, 3, 6])
def test_the_wrong_number_of_sample_sets_is_refused(three_tree_ts, count):
    sets = {f"s{i}": [i] for i in range(count)}
    with pytest.raises(ValueError, match="sample set"):
        topology_weights(three_tree_ts, sets)


def test_an_empty_sample_set_is_refused(three_tree_ts):
    with pytest.raises(ValueError, match="empty"):
        topology_weights(three_tree_ts, {**SETS, "D": []})


def test_overlapping_sample_sets_are_refused(three_tree_ts):
    with pytest.raises(ValueError, match="both sample sets"):
        topology_weights(three_tree_ts, {**SETS, "D": [0]})


def test_less_than_one_tree_per_window_is_refused(three_tree_ts):
    with pytest.raises(ValueError, match="tree per window"):
        topology_weights(three_tree_ts, SETS, trees_per_window=0)


def disconnected_ts():
    """Five samples; 0 to 3 are joined as ((0,1),2,3), sample 4 is alone."""
    tables = tskit.TableCollection(sequence_length=1)
    for _ in range(5):
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
    tables.nodes.add_row(time=1)
    tables.nodes.add_row(time=2)
    for parent, child in [(5, 0), (5, 1), (6, 5), (6, 2), (6, 3)]:
        tables.edges.add_row(0, 1, parent, child)
    tables.sort()
    return tables.tree_sequence()


def test_samples_below_other_roots_are_not_counted_and_the_rest_sum_to_one():
    # A = {0, 4}: only the combination with sample 0 is below one root,
    # and its topology is ((0,1),2,3), that is ((A,B),C,D).
    sets = {"A": [0, 4], "B": [1], "C": [2], "D": [3]}
    weights = topology_weights(disconnected_ts(), sets)
    assert weights.iloc[0].to_dict() == {AB: 1.0, AC: 0.0, AD: 0.0}


def first_tree_without_pairs(ts):
    """Remove the pair edges of the first tree: its samples are all roots."""
    tables = ts.dump_tables()
    edges = tables.edges
    keep = ~((edges.left == 0) & (edges.right == 50))
    edges.set_columns(
        left=edges.left[keep],
        right=edges.right[keep],
        parent=edges.parent[keep],
        child=edges.child[keep],
    )
    return tables.tree_sequence()


def test_a_window_with_no_counted_set_is_nan(three_tree_ts):
    ts = first_tree_without_pairs(three_tree_ts)
    weights = topology_weights(ts, SETS, windows=3)
    assert weights.iloc[0].isna().all()
    assert weights.iloc[1].tolist() == [0.0, 1.0, 0.0]
    assert weights.iloc[2].tolist() == [0.0, 0.0, 1.0]


def test_the_mean_of_a_window_leaves_out_a_tree_with_no_counted_set(
    three_tree_ts,
):
    # Window [0, 75): tree 1 (0 to 50) counts nothing, tree 2 covers 25.
    ts = first_tree_without_pairs(three_tree_ts)
    weights = topology_weights(ts, SETS, windows=[0, 75, 150])
    assert weights.iloc[0].tolist() == [0.0, 1.0, 0.0]


def test_a_name_with_a_newick_character_is_quoted(three_tree_ts):
    sets = {"A,B": [0], "C": [1], "D e": [2], "it's": [3]}
    weights = topology_weights(three_tree_ts, sets, windows=3)
    assert "(('A,B',C),'D e','it''s')" in weights.columns


def test_plain_names_are_not_quoted(three_tree_ts):
    sets = {"CEU": [0], "chimp_1": [1], "YRI-2": [2], "x.y": [3]}
    weights = topology_weights(three_tree_ts, sets, windows=3)
    assert "((CEU,chimp_1),YRI-2,x.y)" in weights.columns


def test_names_that_are_the_same_as_text_are_refused(three_tree_ts):
    sets = {1: [0], "1": [1], "C": [2], "D": [3]}
    with pytest.raises(ValueError, match="same name"):
        topology_weights(three_tree_ts, sets)


def test_one_cursor_serves_all_trees(three_tree_ts, monkeypatch):
    def refuse(self, index):
        raise AssertionError("a new tree was made for an index")

    monkeypatch.setattr(tskit.TreeSequence, "at_index", refuse)
    weights = topology_weights(three_tree_ts, SETS, windows=3)
    assert weights.shape == (3, 3)
