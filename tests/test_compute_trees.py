"""Tests for the tree helpers."""

import numpy as np
import pytest

from tseda.compute import (
    node_css,
    sample_nodes,
    tree_index_at,
    tree_indices,
)


def test_the_fixture_has_three_trees(three_tree_ts):
    assert three_tree_ts.num_trees == 3
    assert list(three_tree_ts.breakpoints()) == [0, 50, 100, 150]


@pytest.mark.parametrize(
    ("position", "index"),
    [(0, 0), (49.9, 0), (50, 1), (99, 1), (100, 2), (149, 2)],
)
def test_tree_index_at_a_position(three_tree_ts, position, index):
    assert tree_index_at(three_tree_ts, position) == index


def test_given_breakpoints_are_used_instead_of_the_tree_sequence(
    three_tree_ts,
):
    breakpoints = np.array([0, 10, 150])
    assert tree_index_at(three_tree_ts, 20, breakpoints) == 1
    assert tree_index_at(three_tree_ts, 20) == 0


@pytest.mark.parametrize("position", [-1, 150, 1000])
def test_a_position_outside_the_sequence_is_an_error(three_tree_ts, position):
    with pytest.raises(ValueError, match="outside the sequence"):
        tree_index_at(three_tree_ts, position)


def test_tree_indices_are_consecutive(three_tree_ts):
    assert tree_indices(three_tree_ts, 0) == [0]
    assert tree_indices(three_tree_ts, 1, 2) == [1, 2]
    assert tree_indices(three_tree_ts, 0, 3) == [0, 1, 2]


@pytest.mark.parametrize(("first", "count"), [(-1, 1), (2, 2), (3, 1), (0, 4)])
def test_trees_that_do_not_exist_are_an_error(three_tree_ts, first, count):
    with pytest.raises(ValueError, match="not all in the tree sequence"):
        tree_indices(three_tree_ts, first, count)


def test_the_number_of_trees_must_be_positive(three_tree_ts):
    with pytest.raises(ValueError, match="at least 1"):
        tree_indices(three_tree_ts, 0, 0)


def test_colours_fill_the_nodes():
    css = node_css({0: "#ff0000", 3: "#00ff00"})
    assert css == (
        ".node.n0 > .sym {fill: #ff0000;} .node.n3 > .sym {fill: #00ff00;}"
    )


def test_tracked_nodes_get_a_black_outline():
    css = node_css({0: "red", 1: "blue"}, tracked=[1])
    assert ".node.n0 > .sym {fill: red;}" in css
    assert (
        ".node.n1 > .sym {fill: blue; stroke: black; stroke-width: 2px;}"
        in css
    )


def test_highlighted_nodes_replace_the_tracked_outline():
    css = node_css({0: "red"}, tracked=[0], highlighted=[0])
    assert css == (
        ".node.n0 > .sym {fill: red; stroke: #ff00ff; stroke-width: 3px;}"
    )


def test_outlines_do_not_need_a_colour():
    assert node_css({}, tracked=[2]) == (
        ".node.n2 > .sym {stroke: black; stroke-width: 2px;}"
    )
    assert node_css({}, highlighted=[2]) == (
        ".node.n2 > .sym {stroke: #ff00ff; stroke-width: 3px;}"
    )


def test_no_nodes_give_no_css():
    assert node_css({}) == ""


def test_numpy_node_ids_are_accepted():
    css = node_css({np.int64(4): "red"}, tracked=np.array([4]))
    assert css.startswith(".node.n4 > .sym")


def test_sample_nodes_keeps_only_samples_sorted_and_once(three_tree_ts):
    # Nodes 0-3 are samples; 4, 5 and 6 are internal.
    assert sample_nodes(three_tree_ts, [6, 2, 0, 2, 4]) == [0, 2]


def test_sample_nodes_ignores_nodes_that_do_not_exist(three_tree_ts):
    assert sample_nodes(three_tree_ts, [-1, 3, 99]) == [3]
    assert sample_nodes(three_tree_ts, []) == []


def test_sample_nodes_accepts_numpy_ids(three_tree_ts):
    assert sample_nodes(three_tree_ts, np.array([1, 5])) == [1]


def test_sample_nodes_ignores_ids_too_large_for_a_machine_integer(
    three_tree_ts,
):
    assert sample_nodes(three_tree_ts, [2**70, -(2**70), 1]) == [1]
