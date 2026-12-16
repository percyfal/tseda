"""Properties of the individuals of a tree sequence."""

import numpy as np
import tskit


def individual_populations(
    ts: tskit.TreeSequence,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the population of every individual, also when nodes disagree.

    `tskit.Individual.population` raises an error if the nodes of an
    individual are in different populations. An individual belongs to one
    sample set in the app, so this takes the population of its first node
    (the one with the lowest id).

    Args:
        ts: Tree sequence to read.

    Returns:
        Two arrays. The first has one entry per individual, indexed by
        individual id: the population id, or `tskit.NULL` if the individual
        has no nodes. The second holds the ids of the individuals whose
        nodes are in different populations, in increasing order; it is
        empty when all agree.

    Examples:
        >>> tree = tskit.Tree.generate_balanced(4)
        >>> tables = tree.tree_sequence.dump_tables()
        >>> _ = tables.populations.add_row()
        >>> _ = tables.populations.add_row()
        >>> for pop, nodes in [(0, (0, 1)), (1, (2, 3))]:
        ...     ind = tables.individuals.add_row()
        ...     for node in nodes:
        ...         tables.nodes[node] = tables.nodes[node].replace(
        ...             individual=ind, population=pop
        ...         )
        >>> tables.nodes[3] = tables.nodes[3].replace(population=0)
        >>> populations, mixed = individual_populations(
        ...     tables.tree_sequence()
        ... )
        >>> populations.tolist(), mixed.tolist()
        ([0, 1], [1])
    """
    nodes_individual = ts.nodes_individual
    owned = np.flatnonzero(nodes_individual != tskit.NULL)
    owners = nodes_individual[owned]
    node_populations = ts.nodes_population[owned]
    populations = np.full(ts.num_individuals, tskit.NULL, dtype=np.int32)
    # Nodes are listed by increasing id, so the first one of an individual
    # is the first occurrence of its id.
    individuals, first = np.unique(owners, return_index=True)
    populations[individuals] = node_populations[first]
    disagree = node_populations != populations[owners]
    return populations, np.unique(owners[disagree])
