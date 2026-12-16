"""Tests for tseda.compute.individuals."""

import numpy as np
import pytest
import tskit

from tseda.compute import individual_populations


def make_ts(populations, individuals):
    """Make a tree sequence of four samples with the given grouping.

    Args:
        populations: Population id of each of the four nodes, or -1.
        individuals: Individual id of each of the four nodes, or -1.
    """
    tables = tskit.Tree.generate_balanced(4).tree_sequence.dump_tables()
    for _ in range(max(populations) + 1):
        tables.populations.add_row()
    for _ in range(max(individuals) + 1):
        tables.individuals.add_row()
    for node, (population, individual) in enumerate(
        zip(populations, individuals, strict=True)
    ):
        tables.nodes[node] = tables.nodes[node].replace(
            population=population, individual=individual
        )
    return tables.tree_sequence()


def test_agreeing_nodes_give_their_population():
    ts = make_ts(populations=[0, 0, 1, 1], individuals=[0, 0, 1, 1])
    populations, mixed = individual_populations(ts)
    assert populations.tolist() == [0, 1]
    assert mixed.tolist() == []


def test_disagreeing_nodes_give_the_population_of_the_first_node():
    ts = make_ts(populations=[0, 1, 1, 1], individuals=[0, 0, 1, 1])
    populations, mixed = individual_populations(ts)
    assert populations.tolist() == [0, 1]
    assert mixed.tolist() == [0]
    with pytest.raises(ValueError, match="matched populations"):
        assert ts.individual(0).population is None


def test_the_first_node_is_the_one_with_the_lowest_id():
    ts = make_ts(populations=[1, 0, 0, 0], individuals=[0, 0, 1, 1])
    populations, mixed = individual_populations(ts)
    assert populations.tolist() == [1, 0]
    assert mixed.tolist() == [0]


def test_an_individual_without_nodes_has_no_population():
    tables = make_ts([0, 0, 0, 0], [0, 0, 0, 0]).dump_tables()
    tables.individuals.add_row()
    populations, mixed = individual_populations(tables.tree_sequence())
    assert populations.tolist() == [0, tskit.NULL]
    assert mixed.tolist() == []


def test_a_tree_sequence_without_individuals():
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    populations, mixed = individual_populations(ts)
    assert populations.shape == (0,)
    assert mixed.shape == (0,)
    assert populations.dtype == np.int32
