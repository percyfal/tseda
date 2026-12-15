import numpy as np
import tskit

from tseda import model
from tseda.compute import add_default_individuals_and_population
from tseda.compute.defaults import DEFAULT_POPULATION_NAME


def without_populations(ts):
    """Return a copy of `ts` with an empty population table."""
    tables = ts.dump_tables()
    tables.populations.clear()
    tables.nodes.population = np.full(ts.num_nodes, tskit.NULL, dtype=np.int32)
    return tables.tree_sequence()


def without_individuals(ts):
    """Return a copy of `ts` with an empty individual table."""
    tables = ts.dump_tables()
    tables.individuals.clear()
    tables.nodes.individual = np.full(ts.num_nodes, tskit.NULL, dtype=np.int32)
    return tables.tree_sequence()


def test_nothing_is_added_when_both_exist(ts):
    new_ts, messages = add_default_individuals_and_population(ts)
    assert new_ts is ts
    assert messages == []


def test_a_population_is_added_when_there_is_none(ts):
    stripped = without_populations(ts)
    new_ts, messages = add_default_individuals_and_population(stripped)
    assert len(messages) == 1
    assert "no populations" in messages[0]
    assert new_ts.num_populations == 1
    assert new_ts.num_individuals == ts.num_individuals
    population = new_ts.population(0)
    assert population.metadata["name"] == DEFAULT_POPULATION_NAME
    node_population = new_ts.tables.nodes.population
    assert np.all(node_population[new_ts.samples()] == 0)
    for individual in new_ts.individuals():
        assert individual.population == 0


def test_individuals_are_added_when_there_are_none(ts):
    stripped = without_individuals(ts)
    new_ts, messages = add_default_individuals_and_population(stripped)
    assert len(messages) == 1
    assert "no individuals" in messages[0]
    assert new_ts.num_populations == ts.num_populations
    assert new_ts.num_individuals == ts.num_samples
    for sample, individual in zip(
        new_ts.samples(), new_ts.individuals(), strict=True
    ):
        assert list(individual.nodes) == [sample]
        assert individual.metadata["name"] == f"sample-{sample}"
    np.testing.assert_array_equal(
        new_ts.tables.nodes.population, ts.tables.nodes.population
    )


def test_both_are_added_to_a_tree_sequence_with_neither():
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    assert (ts.num_individuals, ts.num_populations) == (0, 0)
    new_ts, messages = add_default_individuals_and_population(ts)
    assert len(messages) == 2
    assert (new_ts.num_individuals, new_ts.num_populations) == (4, 1)
    assert [individual.population for individual in new_ts.individuals()] == [
        0,
        0,
        0,
        0,
    ]


def test_only_sample_nodes_are_touched():
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    new_ts, _ = add_default_individuals_and_population(ts)
    internal = np.setdiff1d(np.arange(ts.num_nodes), ts.samples())
    assert np.all(new_ts.tables.nodes.individual[internal] == tskit.NULL)
    assert np.all(new_ts.tables.nodes.population[internal] == tskit.NULL)
    assert new_ts.tables.edges == ts.tables.edges
    np.testing.assert_array_equal(
        new_ts.tables.nodes.time, ts.tables.nodes.time
    )
    assert new_ts.first().parent_dict == ts.first().parent_dict


def test_the_input_is_not_changed():
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    before = ts.dump_tables()
    add_default_individuals_and_population(ts)
    assert ts.tables == before


def test_an_individual_with_a_non_sample_node_stays_in_one_population():
    ts = tskit.Tree.generate_balanced(4).tree_sequence
    tables = ts.dump_tables()
    tables.individuals.add_row()
    tables.individuals.add_row()
    node_individual = tables.nodes.individual.copy()
    node_individual[0] = 0  # a sample node
    node_individual[4] = 0  # a non-sample node of the same individual
    node_individual[5] = 1  # an individual with a non-sample node only
    tables.nodes.individual = node_individual
    new_ts, _ = add_default_individuals_and_population(tables.tree_sequence())
    # tskit raises ValueError when the nodes of an individual differ
    assert new_ts.individual(0).population == 0
    assert model.Individual(individual=new_ts.individual(0)).population == 0
    assert new_ts.individual(1).population == tskit.NULL
    assert list(new_ts.tables.nodes.population) == [0, 0, 0, 0, 0, -1, -1]
