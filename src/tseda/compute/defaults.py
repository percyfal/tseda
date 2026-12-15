"""Default individuals and population for tree sequences that lack them.

Tree sequences made by some tools (for example SINGER) have no individuals
and no populations. The app groups everything by individual and sample set,
so it needs at least one of each.
"""

import numpy as np
import tskit

DEFAULT_POPULATION_NAME = "All samples"


def add_default_individuals_and_population(
    ts: tskit.TreeSequence,
) -> tuple[tskit.TreeSequence, list[str]]:
    """Add individuals and a population when the tree sequence has none.

    Only the sample nodes, and the other nodes of individuals that own a
    sample node, are touched, so node ids, edges and trees stay the same. A
    tree sequence that already has individuals and populations is returned
    as it is.

    - Without individuals, each sample node becomes one haploid individual
      named `sample-<node id>`.
    - Without populations, one population named "All samples" is added and
      all sample nodes are assigned to it. The other nodes of an individual
      that owns a sample node go into it too, because `tskit` refuses the
      population of an individual whose nodes are in different populations.

    Args:
        ts: Tree sequence to check.

    Returns:
        The tree sequence to use, and one message for each thing that was
        added (empty if nothing was missing). The input is never changed.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> new_ts, messages = add_default_individuals_and_population(ts)
        >>> new_ts.num_individuals, new_ts.num_populations
        (4, 1)
        >>> len(messages)
        2
    """
    messages: list[str] = []
    if ts.num_individuals > 0 and ts.num_populations > 0:
        return ts, messages
    tables = ts.dump_tables()
    samples = ts.samples()
    if ts.num_individuals == 0:
        _add_individuals(tables, samples)
        messages.append(
            f"The tree sequence has no individuals: added {len(samples)} "
            "individuals, one for each sample node"
        )
    if ts.num_populations == 0:
        _add_population(tables, samples)
        messages.append(
            "The tree sequence has no populations: added the population "
            f"'{DEFAULT_POPULATION_NAME}' with all samples in it"
        )
    return tables.tree_sequence(), messages


def _add_individuals(tables: tskit.TableCollection, samples: np.ndarray):
    """Give each sample node an individual of its own."""
    tables.individuals.metadata_schema = tskit.MetadataSchema.permissive_json()
    node_individual = tables.nodes.individual.copy()
    for node in samples:
        node_individual[node] = tables.individuals.add_row(
            metadata={"name": f"sample-{node}"}
        )
    tables.nodes.individual = node_individual


def _add_population(tables: tskit.TableCollection, samples: np.ndarray):
    """Add the default population and put the sample nodes in it.

    The other nodes of the individuals that own a sample node are put in it
    too, so that the nodes of each individual stay in one population.
    """
    tables.populations.metadata_schema = tskit.MetadataSchema.permissive_json()
    population_id = tables.populations.add_row(
        metadata={"name": DEFAULT_POPULATION_NAME}
    )
    node_population = tables.nodes.population.copy()
    nodes = _sample_nodes_and_their_individuals_nodes(
        tables.nodes.individual, samples
    )
    node_population[nodes] = population_id
    tables.nodes.population = node_population


def _sample_nodes_and_their_individuals_nodes(
    node_individual: np.ndarray, samples: np.ndarray
) -> np.ndarray:
    """Return the sample nodes and the other nodes of their individuals."""
    individuals = np.unique(node_individual[samples])
    individuals = individuals[individuals != tskit.NULL]
    chosen = np.isin(node_individual, individuals)
    chosen[samples] = True
    return np.flatnonzero(chosen)
