"""Principal component analysis of samples."""

from collections.abc import Hashable, Mapping, Sequence

import numpy as np
import pandas as pd
import tskit


def sample_pca(
    ts: tskit.TreeSequence,
    sample_sets: Mapping[Hashable, Sequence[int]],
    num_components: int = 4,
    centre: bool = True,
    random_seed: int = 0,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute the principal components of the samples in sample sets.

    Thin wrapper around `tskit.TreeSequence.pca`: the samples are the
    nodes of the sample sets, so no individuals are needed. The relatedness
    is that of the branches of the trees (`tskit` does not support the
    sites in this method, version 0.6.4). The algorithm is randomised; a
    fixed `random_seed` makes the result reproducible.

    Args:
        ts: Tree sequence to analyse.
        sample_sets: Mapping from sample set key to sample node ids. The
            sets must not overlap and their nodes must be samples.
        num_components: Number of components to compute. It is reduced to
            one less than the number of samples if that is smaller, which
            is the most that `tskit` computes.
        centre: Centre the relatedness matrix before the decomposition.
        random_seed: Seed of the randomised algorithm.

    Returns:
        Two values. The first is a data frame with one row per sample,
        indexed by node id, in the order of the sample sets and of the
        nodes within a set. Its columns `PC1`, `PC2`, ... hold the
        coordinates on each component and `set` the key of the sample set.
        The second is the array of eigenvalues, one per component.

    Raises:
        ValueError: If a node is in two sample sets or occurs twice in one,
            if a node is not a sample, if there are fewer than two samples,
            or if `num_components` is less than one.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> scores, eigenvalues = sample_pca(
        ...     ts, {"a": [0, 1], "b": [2, 3]}, num_components=2
        ... )
        >>> scores.columns.tolist()
        ['PC1', 'PC2', 'set']
        >>> scores.index.tolist(), scores["set"].tolist()
        ([0, 1, 2, 3], ['a', 'a', 'b', 'b'])
        >>> eigenvalues.shape
        (2,)
    """
    if num_components < 1:
        raise ValueError("num_components must be at least 1")
    nodes = [int(node) for nodes in sample_sets.values() for node in nodes]
    keys = [key for key, members in sample_sets.items() for _ in members]
    if len(set(nodes)) != len(nodes):
        raise ValueError("A node may be in only one sample set, once")
    if len(nodes) < 2:
        raise ValueError("At least two samples are needed for PCA")
    not_samples = [node for node in nodes if not ts.node(node).is_sample()]
    if not_samples:
        raise ValueError(f"Nodes that are not samples: {not_samples}")
    num_components = min(num_components, len(nodes) - 1)
    result = ts.pca(
        num_components,
        samples=np.array(nodes),
        mode="branch",
        centre=centre,
        random_seed=random_seed,
    )
    columns = [f"PC{i + 1}" for i in range(num_components)]
    scores = pd.DataFrame(result.factors, index=nodes, columns=columns)
    scores["set"] = keys
    return scores, np.asarray(result.eigenvalues)
